//! `rsna_cache_build` — decode the RSNA corpus **once** into a `medical::knee::SliceCache`.
//!
//! ## What this replaces, and why it is not a zip reader
//!
//! The 2026-08-14 run spent **4,103.8 s of 5,134.7 s** doing ranged GETs into a 246.8 GiB ZIP
//! object with an 819,640-entry central directory, and its 810.4 MiB output is now gone (verified
//! absent on both .10 and .12 on 2026-08-15). The obvious reading — "we must stream the zip
//! faster" — is wrong. Listing the store settles it:
//!
//! ```text
//! $ garage -c /etc/garage.toml bucket info rsna
//! Size:    836.5 GB (779.1 GiB)
//! Objects: 819759
//! ```
//!
//! **The corpus is already extracted**: 819,759 individual objects averaging 1.02 MB, which is
//! exactly one DICOM each, alongside an access key literally named `rsna-local-extract`. The zip
//! was the wrong path, not a hard floor. So there is no container to parse, no DEFLATE to
//! implement, and no central directory to seek — each slice is one small independent GET, which
//! is embarrassingly parallel.
//!
//! ## Everything here already existed
//!
//! | need | used |
//! |---|---|
//! | S3 client + SigV4 | `transport::sync::s3::S3` (the `syncfold` binary's own client) |
//! | DICOM decode | `modelfold::medical::dicom::parse_part10` |
//! | windowing | `Dataset::window_u8_from_metadata` |
//! | the store | `Table` / `Dense` — the four faces below |
//! | the output format | `medical::knee::SliceCache` |
//!
//! Nothing in this file re-implements a primitive; it is orchestration.
//!
//! ## The merges (`Substrate/Algebra/HashTrinity.lean`)
//!
//! Per that proof there is one structure and `insertWith`'s merge `f` is the only freedom, so the
//! only real design choice here is which merge each stage takes:
//!
//! | stage | face | merge | call |
//! |---|---|---|---|
//! | slice keys already taken | **NB (0)** | idempotent `∨` | `Table::mark` / `has` |
//! | study uid → its record | **B (1)** | replace | `Table::put` |
//! | scanner fingerprint → site id | **B (1)** | replace | `Table::put` |
//! | series → its slice keys | **the 4th (`/`)** | `++` on keys | `Table::push` |
//! | worker partial → corpus | **B/U (`/`)** | a monoid | `Dense::fuse` (in `knee`) |
//!
//! Workers are sharded by study and merged at the end; because every merge above is commutative
//! or key-disjoint, the merge is order-free and the output does not depend on thread scheduling.
//!
//! ## Run
//! ```text
//! # credentials are read from the environment at runtime and never logged;
//! # same names and gateway default as bedrock/examples/rsna_cd.rs
//! export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...
//! cargo run -p modelfold --release --example rsna_cache_build -- \
//!   --series=/data/rsna/raw/train_series.csv --out=/data/rsna/slices.knee \
//!   --hw=32 --per-series=9 --threads=8
//! ```

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use apeiron::map::hashtrinity::Table;
use modelfold::medical::dicom::{parse_part10, Metadata};
use modelfold::medical::knee::{CachedSlice, CachedStudy, SeriesMeta, SliceCache};
use transport::sync::s3::S3;

/// Read one required env var, or explain exactly which one is missing.
fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("missing env {name} (see the module header)"))
}

/// The client. Credentials come from the environment at call time; nothing here stores, logs or
/// echoes them.
///
/// Env names and defaults match `bedrock/examples/rsna_cd.rs`, which already established the
/// convention for this cluster (`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`, the gateway at
/// 10.0.63.12:3905, path-style, cert verification off for the internal leaf cert). Inventing a
/// second set of names would have been one more thing that already existed.
fn client() -> S3 {
    S3 {
        host: std::env::var("RSNA_S3_HOST").unwrap_or_else(|_| "10.0.63.12".into()),
        port: std::env::var("RSNA_S3_PORT")
            .ok()
            .and_then(|p| p.parse().ok())
            .unwrap_or(3905),
        region: std::env::var("RSNA_S3_REGION").unwrap_or_else(|_| "garage".into()),
        access_key: env("AWS_ACCESS_KEY_ID"),
        secret: env("AWS_SECRET_ACCESS_KEY"),
        path_style: true,
        verify: std::env::var("RSNA_S3_VERIFY").is_ok(),
        plain: std::env::var("RSNA_S3_PLAIN").is_ok(),
    }
}

// ── the scanner fingerprint ───────────────────────────────────────────────────────────────────

/// The acquisition-identity string a site id is derived from.
///
/// These are the tags a participant clustered to recover 265 distinct scanner fingerprints
/// (discussion 733517). `ImagingFrequency` is quantised to 3 decimals because it drifts in the
/// last digit between acquisitions on the *same* magnet — an unquantised value would split one
/// scanner into hundreds of "sites" and make grouped CV meaningless in the opposite direction.
fn fingerprint(m: &Metadata) -> String {
    let s = |o: &Option<String>| o.as_deref().unwrap_or("").trim().to_string();
    format!(
        "{}|{}|{}|{}|{}|{}|{:.3}|{:.1}",
        s(&m.institution_name),
        s(&m.station_name),
        s(&m.manufacturer),
        s(&m.manufacturer_model),
        s(&m.software_versions),
        s(&m.receive_coil),
        m.imaging_frequency.unwrap_or(0.0),
        m.field_strength.unwrap_or(0.0),
    )
}

// ── CSV (RFC-4180: the report column has commas and embedded newlines) ────────────────────────

fn parse_csv(src: &str) -> Vec<Vec<String>> {
    let (mut rows, mut row, mut cur, mut quoted) = (Vec::new(), Vec::new(), String::new(), false);
    let mut it = src.chars().peekable();
    while let Some(c) = it.next() {
        if quoted {
            if c == '"' {
                if it.peek() == Some(&'"') {
                    cur.push('"');
                    it.next();
                } else {
                    quoted = false;
                }
            } else {
                cur.push(c);
            }
        } else {
            match c {
                '"' => quoted = true,
                ',' => row.push(std::mem::take(&mut cur)),
                '\n' => {
                    if cur.ends_with('\r') {
                        cur.pop();
                    }
                    row.push(std::mem::take(&mut cur));
                    rows.push(std::mem::take(&mut row));
                }
                _ => cur.push(c),
            }
        }
    }
    if !cur.is_empty() || !row.is_empty() {
        row.push(cur);
        rows.push(row);
    }
    rows
}

/// Box-average `src` (`rows × cols`) down to `hw × hw`. The labels are bulk morphology
/// ("moderate or large"), so an area mean is the right reduction — it preserves how much bright
/// there is, which point sampling would destroy.
fn downsample(src: &[u8], rows: usize, cols: usize, hw: usize) -> Vec<u8> {
    let mut out = vec![0u8; hw * hw];
    if rows == 0 || cols == 0 {
        return out;
    }
    for oy in 0..hw {
        let (y0, y1) = (
            oy * rows / hw,
            (((oy + 1) * rows) / hw).max(oy * rows / hw + 1).min(rows),
        );
        for ox in 0..hw {
            let (x0, x1) = (
                ox * cols / hw,
                (((ox + 1) * cols) / hw).max(ox * cols / hw + 1).min(cols),
            );
            let (mut acc, mut n) = (0u32, 0u32);
            for y in y0..y1 {
                for x in x0..x1 {
                    acc += u32::from(src[y * cols + x]);
                    n += 1;
                }
            }
            out[oy * hw + ox] = if n == 0 { 0 } else { (acc / n) as u8 };
        }
    }
    out
}

/// One series to fetch: where it lives and what it is.
#[derive(Clone)]
struct SeriesJob {
    study: String,
    prefix: String,
    fluid: bool,
    fatsup: bool,
    plane: usize,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str, d: &str| -> String {
        args.iter()
            .find_map(|a| a.strip_prefix(k))
            .unwrap_or(d)
            .to_string()
    };
    let series_csv = arg("--series=", "train_series.csv");
    let out_path = arg("--out=", "slices.knee");
    let bucket = arg("--bucket=", "rsna");
    let key_root = arg("--root=", "train_series");
    let hw: usize = arg("--hw=", "32").parse().expect("--hw");
    let per_series: usize = arg("--per-series=", "9").parse().expect("--per-series");
    let threads: usize = arg("--threads=", "8").parse().expect("--threads");
    let limit: usize = arg("--limit=", "0").parse().unwrap_or(0);
    let probe: usize = arg("--probe=", "0").parse().unwrap_or(0);

    // `--probe=N` — print the first N keys under `--root=` and exit. The first real run listed
    // every series prefix and got EMPTY back, which the loop below counted as success: 0 objects,
    // 0 failures, "done" in 2.4s. A key layout is an assumption and has to be looked at, not
    // guessed from the Kaggle docs.
    if probe > 0 {
        let s3 = client();
        let pfx = if key_root == "/" {
            String::new()
        } else {
            key_root.clone()
        };
        match s3.list(&bucket, &pfx) {
            Ok(keys) => {
                println!("# probe: {} keys under prefix {:?}\n", keys.len(), pfx);
                for (k, sz) in keys.iter().take(probe) {
                    println!("  {sz:>10}  {k}");
                }
            }
            Err(e) => println!("probe list failed: {e}"),
        }
        return;
    }

    // ── the work list, from the four columns of train_series.csv ──
    let src =
        std::fs::read_to_string(&series_csv).unwrap_or_else(|e| panic!("read {series_csv}: {e}"));
    let rows = parse_csv(&src);
    let h = &rows[0];
    let col = |n: &str| {
        h.iter()
            .position(|x| x == n)
            .unwrap_or_else(|| panic!("column {n}"))
    };
    let (c_study, c_series, c_fl, c_fs, c_pl) = (
        col("StudyInstanceUID"),
        col("SeriesInstanceUID"),
        col("Fluid_Sensitive"),
        col("Fat_Suppression"),
        col("Anatomical_Plane"),
    );

    // study uid → its series jobs. The GRAPH face: `push` builds the adjacency in one pass, no
    // `entry().or_insert_with(Vec::new)` loop (`AGENTS.md`: reach for the collector first).
    let mut by_study: Table<String, Vec<SeriesJob>> = Table::with_capacity(4_500);
    for r in rows.iter().skip(1) {
        if r.len() <= c_pl {
            continue;
        }
        let job = SeriesJob {
            study: r[c_study].clone(),
            prefix: format!("{key_root}/{}/{}/", r[c_study], r[c_series]),
            fluid: r[c_fl] == "1",
            fatsup: r[c_fs] == "1",
            plane: match r[c_pl].as_str() {
                "Sagittal" => 0,
                "Coronal" => 1,
                _ => 2,
            },
        };
        by_study.push(r[c_study].clone(), job);
    }
    let mut studies: Vec<String> = by_study.keys().map(|k| k.to_string()).collect();
    studies.sort_unstable(); // determinism: the shard boundaries must not depend on table order
    if limit > 0 {
        studies.truncate(limit);
    }
    let n_series: usize = studies.iter().map(|s| by_study.neighbors(s).len()).sum();
    println!(
        "# rsna_cache_build\n\ncorpus: {} studies · {n_series} series · target {per_series} slices/series \
         · {hw}×{hw} px · {threads} threads",
        studies.len()
    );
    println!(
        "plan: ~{} object GETs (the zip path did 819,640 ranged GETs into one 246.8 GiB object)",
        n_series * per_series
    );

    // ── fan out over studies; every worker owns a disjoint slice of the list ──
    let t0 = Instant::now();
    let done = AtomicUsize::new(0);
    let fetched = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    // Prefixes that listed successfully but held nothing — the silent failure mode.
    let empty = AtomicUsize::new(0);
    let out: Mutex<Vec<(String, CachedStudy, Vec<String>)>> = Mutex::new(Vec::new());

    std::thread::scope(|scope| {
        for t in 0..threads {
            let (studies, by_study, out, done, fetched, failed, empty) =
                (&studies, &by_study, &out, &done, &fetched, &failed, &empty);
            let (bucket, key_root) = (bucket.clone(), key_root.clone());
            let _ = &key_root;
            scope.spawn(move || {
                let s3 = client();
                let mut local: Vec<(String, CachedStudy, Vec<String>)> = Vec::new();
                for (i, study) in studies.iter().enumerate() {
                    if i % threads != t {
                        continue;
                    }
                    let jobs = by_study.neighbors(study);
                    let mut slices: Vec<CachedSlice> = Vec::new();
                    let mut series_meta: Vec<SeriesMeta> = Vec::new();
                    let mut prints: Vec<String> = Vec::new();

                    for job in jobs {
                        // LIST the series prefix — the slice keys are not derivable, only the
                        // study/series pair is in the CSV.
                        let keys = match s3.list(&bucket, &job.prefix) {
                            Ok(k) => k,
                            Err(_) => {
                                failed.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                        };
                        if keys.is_empty() {
                            empty.fetch_add(1, Ordering::Relaxed);
                        }
                        let mut names: Vec<String> = keys.into_iter().map(|(k, _)| k).collect();
                        names.sort_unstable(); // SOP UID order ≈ acquisition order
                        series_meta.push(SeriesMeta {
                            fluid: job.fluid,
                            fatsup: job.fatsup,
                            plane: job.plane,
                            slices: names.len(),
                        });
                        if names.is_empty() {
                            continue;
                        }
                        // Evenly-spaced selection: the whole point is that we never need all ~30.
                        let take = per_series.min(names.len());
                        for s in 0..take {
                            let idx = if take == 1 {
                                names.len() / 2
                            } else {
                                s * (names.len() - 1) / (take - 1)
                            };
                            let key = &names[idx];
                            let bytes = match s3.get(&bucket, key) {
                                Ok((200, b)) => b,
                                _ => {
                                    failed.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                            };
                            fetched.fetch_add(1, Ordering::Relaxed);
                            let Ok(ds) = parse_part10(&bytes) else {
                                failed.fetch_add(1, Ordering::Relaxed);
                                continue;
                            };
                            let Ok(px) = ds.window_u8_from_metadata() else {
                                failed.fetch_add(1, Ordering::Relaxed);
                                continue;
                            };
                            prints.push(fingerprint(&ds.metadata));
                            let (r, c) = (ds.metadata.rows as usize, ds.metadata.columns as usize);
                            // z-bucket: position along the stack, the axis that separates medial
                            // from lateral on sagittal series.
                            let z = if take == 1 {
                                1
                            } else {
                                (s * 3 / take).min(2) as u8
                            };
                            slices.push(CachedSlice {
                                plane: job.plane as u8,
                                fluid: job.fluid,
                                fatsup: job.fatsup,
                                z,
                                px: downsample(&px, r, c, hw),
                            });
                        }
                    }
                    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if n % 100 == 0 {
                        let el = t0.elapsed().as_secs_f64();
                        println!(
                            "  {n}/{} studies · {} slices · {:.0} obj/s · eta {:.0}s",
                            studies.len(),
                            fetched.load(Ordering::Relaxed),
                            fetched.load(Ordering::Relaxed) as f64 / el,
                            el * (studies.len() as f64 / n as f64 - 1.0)
                        );
                    }
                    local.push((
                        study.clone(),
                        CachedStudy {
                            site: 0,
                            labels: [-1; 12],
                            series: series_meta,
                            slices,
                        },
                        prints,
                    ));
                }
                out.lock().unwrap().extend(local);
            });
        }
    });

    // ── merge the partials ──
    //
    // Site ids are assigned HERE, after every worker has reported, because a fingerprint→id map
    // built per-worker would number the same scanner differently in each shard. One pass over the
    // merged result, `put` at the map face, and the numbering is a pure function of the sorted
    // fingerprint set — identical on a re-run and independent of thread count.
    let mut merged = out.into_inner().unwrap();
    merged.sort_by(|a, b| a.0.cmp(&b.0));

    let mut all_prints: Vec<String> = merged
        .iter()
        .flat_map(|(_, _, p)| p.iter().cloned())
        .collect();
    all_prints.sort_unstable();
    all_prints.dedup();
    let mut site_of: Table<String, i64> = Table::with_capacity(all_prints.len());
    for (i, p) in all_prints.iter().enumerate() {
        site_of.put(p.clone(), i as i64);
    }

    let mut studies_out: Vec<CachedStudy> = Vec::with_capacity(merged.len());
    let mut uids: Vec<String> = Vec::with_capacity(merged.len());
    for (uid, mut st, prints) in merged {
        // A study's site is its modal fingerprint — a study is one visit to one scanner, so a
        // stray differing slice is a header quirk, not a second site. COUNT face.
        let mut tally: Table<String, i64> = Table::with_capacity(prints.len());
        for p in &prints {
            tally.add(p.clone(), 1);
        }
        let modal = prints
            .iter()
            .max_by_key(|p| tally.count(p))
            .and_then(|p| site_of.get(p).copied())
            .unwrap_or(-1);
        st.site = if modal < 0 { u32::MAX } else { modal as u32 };
        uids.push(uid);
        studies_out.push(st);
    }

    let cache = SliceCache {
        hw,
        studies: studies_out,
    };
    let blob = cache.encode();
    std::fs::write(&out_path, &blob).unwrap_or_else(|e| panic!("write {out_path}: {e}"));
    // The uid order is the cache's row order; the label join needs it.
    std::fs::write(format!("{out_path}.uids"), uids.join("\n"))
        .unwrap_or_else(|e| panic!("write uids: {e}"));

    let wall = t0.elapsed().as_secs_f64();
    println!("\n## Three columns (REG-1)\n");
    println!("| measure | this run | baseline |");
    println!("|---|---:|---|");
    println!(
        "| objects fetched | {} | 819,640 ranged GETs into the zip |",
        fetched.load(Ordering::Relaxed)
    );
    println!("| failures | {} | — |", failed.load(Ordering::Relaxed));
    let n_empty = empty.load(Ordering::Relaxed);
    println!("| series prefixes that listed EMPTY | {n_empty} | 0 expected |");
    if n_empty > 0 && fetched.load(Ordering::Relaxed) == 0 {
        println!(
            "\n**EVERY prefix was empty — the key layout is wrong, not the data.**\n\
             Run with `--probe=20 --root=/` to see the real keys before trusting any number here."
        );
    }
    println!(
        "| distinct scanner fingerprints | {} | 265 (discussion 733517) |",
        all_prints.len()
    );
    println!(
        "| cache size | {:.1} MiB | 810.4 MiB feature bank (lost) |",
        blob.len() as f64 / (1024.0 * 1024.0)
    );
    println!("| wall clock | {wall:.1}s | 4103.8s decode, every run |");
    println!("| slices | {} | — |", cache.slices());
    println!(
        "\ncache → {out_path} (+ .uids). Every later experiment reads this and never decodes again;\n\
         `rsna_ruler --cache={out_path}` is the next step."
    );
}
