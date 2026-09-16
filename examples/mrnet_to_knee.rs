//! `mrnet_to_knee` — MRNet parquet → `medical::knee::SliceCache`, so it folds like everything else.
//!
//! ## Why MRNet
//!
//! Our routed-moment lift splits cleanly by label type on the RSNA corpus (site-grouped, n=4,407):
//! strong on **bulk morphology** — Medial OA 0.798, Lateral OA 0.799, Synovitis 0.735 — and weak on
//! **fine structure** — ACL 0.661, MCL 0.637, Medial Meniscus 0.665, all BELOW their bands. Moments
//! over a 3×3 grid measure *how much bright is where*; they cannot represent a ligament's
//! discontinuity or a signal line touching a meniscal surface.
//!
//! MRNet is a labelled corpus for exactly that axis: ~1,250 Stanford knee exams with **ACL tear,
//! meniscal tear and abnormality** labels. It is also the corpus RadImageNet's own ACL/meniscus
//! benchmark uses.
//!
//! ## What this is NOT
//!
//! Not fine-tuning, and not a second model. MRNet is a **basis source**: fit the lift where the
//! fine-structure labels exist, then read RSNA through that basis. One closed-form fit, no
//! gradients (`SEED-2`), and the pretrained view enters as a *named second lift* — the boost face
//! `FACE-2` explicitly permits, never as the primary.
//!
//! The two corpora cannot be paired sample-wise, so CCA between them is not available; what
//! transfers is the **basis**, which is the claim worth testing. If the geometry of an ACL tear
//! has one shadow, it should not matter whose scanner measured it.
//!
//! ## Honest limits, stated before any number
//!
//! * MRNet is Stanford-only; RSNA is 16 sites on 5 continents. A basis that encodes Stanford's
//!   acquisition rather than the anatomy will not transfer, and that failure looks like "no gain".
//! * MRNet's labels are not RSNA's — the severity thresholds differ (RSNA grades ">50% of fibres
//!   disrupted"; MRNet grades a radiologist's tear call). **Only the basis transfers, never the
//!   labels**, and the readout is always refit on RSNA.
//! * The parquet stores `[32, 224, 224]` float16 per plane. Written at `--hw=224` this is the
//!   corpus's native resolution with no resampling on either side.
//!
//! ## Run
//! ```text
//! cargo run -p modelfold --release --features mrnet --example mrnet_to_knee -- \
//!   --dir=$HOME/mrnet-acl --out=$HOME/rsna-out/mrnet.knee --hw=224
//! ```

use std::time::Instant;

use arrow_array::array::*;
use modelfold::medical::knee::{CachedSlice, CachedStudy, LabelVocab, SeriesMeta, SliceCache};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

/// MRNet's published geometry: 32 slices of 224×224 per plane.
const SRC_HW: usize = 224;
const SRC_Z: usize = 32;
/// Column order in the parquet, and the plane index each maps to in the cache
/// (0 = sagittal, 1 = coronal, 2 = axial — the same convention `rsna_cache_build` uses).
const PLANES: [(&str, usize); 3] = [("sagittal", 0), ("coronal", 1), ("axial", 2)];

/// Box-average one `SRC_HW × SRC_HW` slice down to `hw × hw`.
///
/// An AREA mean, not point sampling: every downstream label is a statement about *how much* signal
/// is present ("moderate or large", ">50% of thickness"), and point sampling discards exactly that.
/// At `hw == SRC_HW` this is a pure copy — the native path costs nothing.
fn downsample(src: &[f32], hw: usize, out: &mut Vec<u8>, lo: f32, hi: f32) {
    out.clear();
    out.resize(hw * hw, 0);
    let span = if (hi - lo).abs() < f32::EPSILON {
        1.0
    } else {
        hi - lo
    };
    for oy in 0..hw {
        let (y0, y1) = (
            oy * SRC_HW / hw,
            ((oy + 1) * SRC_HW / hw).max(oy * SRC_HW / hw + 1),
        );
        for ox in 0..hw {
            let (x0, x1) = (
                ox * SRC_HW / hw,
                ((ox + 1) * SRC_HW / hw).max(ox * SRC_HW / hw + 1),
            );
            let (mut acc, mut n) = (0.0f32, 0u32);
            for y in y0..y1.min(SRC_HW) {
                for x in x0..x1.min(SRC_HW) {
                    acc += src[y * SRC_HW + x];
                    n += 1;
                }
            }
            let v = if n == 0 { lo } else { acc / n as f32 };
            out[oy * hw + ox] = (((v - lo) / span) * 255.0).clamp(0.0, 255.0) as u8;
        }
    }
}

/// Flatten one row's `list<list<list<half>>>` cell into `[SRC_Z][SRC_HW*SRC_HW]` f32.
///
/// The Arrow representation is three nested `ListArray`s over a `Float16Array`; the values buffer
/// is already contiguous in C order, so the only thing that matters is finding this row's slice of
/// it via the outermost offsets.
fn plane_values(col: &ArrayRef, row: usize) -> Option<Vec<f32>> {
    let l1 = col.as_any().downcast_ref::<ListArray>()?;
    let z = l1.value(row); // list<list<half>> for this row
    let l2 = z.as_any().downcast_ref::<ListArray>()?;
    let mut out = Vec::with_capacity(SRC_Z * SRC_HW * SRC_HW);
    for i in 0..l2.len() {
        let r = l2.value(i); // list<half>
        let l3 = r.as_any().downcast_ref::<ListArray>()?;
        for j in 0..l3.len() {
            let v = l3.value(j);
            let h = v.as_any().downcast_ref::<Float16Array>()?;
            out.extend(h.iter().map(|x| x.map_or(0.0, f32::from)));
        }
    }
    Some(out)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str, d: &str| -> String {
        args.iter()
            .find_map(|a| a.strip_prefix(k))
            .unwrap_or(d)
            .to_string()
    };
    let dir = arg("--dir=", "mrnet-acl");
    let out_path = arg("--out=", "mrnet.knee");
    let hw: usize = arg("--hw=", "224").parse().expect("--hw");
    let limit: usize = arg("--limit=", "0").parse().unwrap_or(0);
    assert!(
        SRC_HW % hw == 0,
        "--hw must divide {SRC_HW} so the box average tiles exactly"
    );

    let mut shards: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("read {dir}: {e}"))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "parquet"))
        .collect();
    shards.sort();
    assert!(!shards.is_empty(), "no parquet shards in {dir}");

    println!("# mrnet_to_knee\n");
    println!(
        "{} shards · native {SRC_Z}×{SRC_HW}×{SRC_HW} f16 → {hw}×{hw} u8",
        shards.len()
    );

    let t0 = Instant::now();
    let mut studies: Vec<CachedStudy> = Vec::new();
    let mut buf = Vec::new();
    let mut n_rows = 0usize;

    for shard in &shards {
        let f = std::fs::File::open(shard).unwrap_or_else(|e| panic!("open {shard:?}: {e}"));
        let reader = ParquetRecordBatchReaderBuilder::try_new(f)
            .unwrap_or_else(|e| panic!("parquet {shard:?}: {e}"))
            .build()
            .expect("reader");
        for batch in reader {
            let batch = batch.expect("batch");
            let schema = batch.schema();
            let col_of = |name: &str| -> Option<ArrayRef> {
                schema.index_of(name).ok().map(|i| batch.column(i).clone())
            };
            let label_col = col_of("label");
            for row in 0..batch.num_rows() {
                if limit > 0 && n_rows >= limit {
                    break;
                }
                n_rows += 1;
                let mut slices: Vec<CachedSlice> = Vec::new();
                let mut series: Vec<SeriesMeta> = Vec::new();

                for (name, plane) in PLANES {
                    let Some(col) = col_of(name) else { continue };
                    let Some(vals) = plane_values(&col, row) else {
                        continue;
                    };
                    if vals.len() < SRC_Z * SRC_HW * SRC_HW {
                        continue;
                    }
                    // Window over the WHOLE volume, not per slice: the labels are severity-graded,
                    // so relative intensity has to stay comparable across the stack.
                    let (lo, hi) = vals
                        .iter()
                        .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
                    for z in 0..SRC_Z {
                        let s = &vals[z * SRC_HW * SRC_HW..(z + 1) * SRC_HW * SRC_HW];
                        downsample(s, hw, &mut buf, lo, hi);
                        slices.push(CachedSlice {
                            plane: plane as u8,
                            // MRNet ships PD/T2 knee protocols; the parquet carries no per-series
                            // flags, so the contrast axis is left FALSE rather than invented.
                            // Routing here is by plane and z only — stated, not guessed.
                            fluid: false,
                            fatsup: false,
                            z: (z * 3 / SRC_Z).min(2) as u8,
                            px: buf.clone(),
                        });
                    }
                    series.push(SeriesMeta {
                        fluid: false,
                        fatsup: false,
                        plane,
                        slices: SRC_Z,
                    });
                }

                // MRNet's `label` is the ACL target of this HF export; the other two columns are
                // absent here, so they stay MASKED rather than being filled with a guess.
                let acl = label_col
                    .as_ref()
                    .and_then(|c| {
                        c.as_any()
                            .downcast_ref::<Int64Array>()
                            .map(|a| a.value(row))
                    })
                    .map_or(-1i8, |v| i8::from(v != 0));
                let labels = vec![-1i8, acl, -1i8]; // [Abnormal, ACL, Meniscus]

                studies.push(CachedStudy {
                    // One Stanford scanner corpus: a single site id keeps grouped CV honest by
                    // making it a no-op here rather than pretending there are sites to hold out.
                    site: 0,
                    labels,
                    series,
                    slices,
                });
            }
        }
        print!("\r  {} studies", studies.len());
    }
    println!();

    let cache = SliceCache {
        hw,
        vocab: LabelVocab::mrnet(),
        studies,
    };
    let blob = cache.encode();
    std::fs::write(&out_path, &blob).unwrap_or_else(|e| panic!("write {out_path}: {e}"));

    let pos = cache
        .studies
        .iter()
        .filter(|s| s.labels.get(1).copied().unwrap_or(-1) == 1)
        .count();
    let neg = cache
        .studies
        .iter()
        .filter(|s| s.labels.get(1).copied().unwrap_or(-1) == 0)
        .count();

    println!("\n## Three columns (REG-1)\n");
    println!("| measure | value |");
    println!("|---|---:|");
    println!("| studies | {} |", cache.studies.len());
    println!("| slices | {} |", cache.slices());
    println!("| ACL positive / negative | {pos} / {neg} |");
    println!("| cache | {:.1} MiB |", blob.len() as f64 / 1048576.0);
    println!("| wall | {:.1}s |", t0.elapsed().as_secs_f64());
    println!("\ncache → {out_path} (vocab: {:?})", cache.vocab.0);
    println!(
        "\nNext: fit the lift on THIS corpus (where fine-structure labels exist), then read the\n\
         RSNA cache through that basis. The bar it has to move, site-grouped on RSNA:\n\
         ACL 0.661 · MCL 0.637 · Medial Meniscus 0.665."
    );
}
