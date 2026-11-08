//! The persisted artifacts the suite builds, loads and fingerprints: one entry per on-disk format the trainers
//! write (`.nsd`, the `NSS1` trainer state, the CountLM / TokenCountLM `.seed`, the foldlm `.flm` and its
//! `FLL2` ledger, the `FLD2` packed checkpoint, a sharded safetensors directory). The injection check (7) and
//! the serving round trip (8) share these builders, so what is attacked is what is served.
//!
//! A fingerprint is a canonical FNV-1a of what a loader returned (sorted where the in-memory order is a hash
//! table's), so "the same model" is a bit statement and not an eyeball.

use super::harness::fnv64;
use super::nullseed::{self, tiny_cfg};
use modelfold::arch::foldlm::core::{FoldLmArt, Ledger, Read};
use modelfold::arch::nullseed::core::{Mode, NullSeed, Rng, Work};
use modelfold::checkpoint::{pack, unpack, Lineage, ParamSet};
use modelfold::data::safetensors::Checkpoint;
use modelfold::{CountLM, TokenCountLM};
use std::path::{Path, PathBuf};

/// Every persisted format the injection check attacks: the CURRENT version of each (trailer-checked), then the
/// `_v1`/`_v2` OLD versions (no trailer, derived from the current bytes by [`old_version`]), which the loaders
/// still accept and can only structure-check.
pub const FORMATS: [&str; 14] = [
    "nsd",
    "state",
    "countlm_seed",
    "token_seed",
    "flm",
    "ledger",
    "fold_blob",
    "sharded_safetensors",
    "nsd_v1",
    "countlm_seed_v1",
    "token_seed_v2",
    "flm_v2",
    "ledger_v1",
    "fold_blob_v1",
];

/// Deterministic structured bytes: a small alphabet with order-1 dependence, so contexts recur and counts exceed 1.
pub fn gen_text(n: usize, seed: u64) -> Vec<u8> {
    let mut g = Rng(seed | 1);
    let mut prev = 0usize;
    (0..n)
        .map(|_| {
            prev = (prev * 5 + g.below(4)) % 24;
            b'a' + prev as u8
        })
        .collect()
}

/// The tiny model after a few steps of training on a learnable pattern, so its weights (and trits) are real.
pub fn trained_tiny(mode: Mode, steps: usize) -> NullSeed {
    nullseed::set_env(None);
    let cfg = tiny_cfg();
    let mut m = NullSeed::new(cfg, mode, 99);
    let bs = 4;
    let mut w = Work::new(&cfg, bs);
    let mut g = Rng(0x7e57 | 1);
    for _ in 0..steps {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for _ in 0..bs {
            let mut t = g.below(cfg.vocab);
            let mut seq = vec![t];
            for _ in 0..cfg.block {
                t = (t + 3) % cfg.vocab;
                seq.push(t);
            }
            x.extend_from_slice(&seq[..cfg.block]);
            y.extend_from_slice(&seq[1..]);
        }
        m.step(&mut w, &x, &y, 1e-2);
    }
    m
}

/// A synthetic `FoldLmArt` (the shape the in-crate round-trip test uses), with random trits and scales.
pub fn synth_flm() -> FoldLmArt {
    let (v, k, de, dk, group) = (7usize, 2usize, 8usize, 12usize, 32usize);
    let gammas = vec![0.0f32, 0.9];
    let d = v + k * v + 2 * gammas.len() * v;
    let groups = d.div_ceil(group);
    let mut rng = Rng(5);
    FoldLmArt {
        v,
        k,
        de,
        dk,
        gammas,
        rho: 0.6,
        t_emb: 1.6,
        has_kn: true,
        group,
        seed: 0xabcd,
        read: Read {
            tau: 1.5,
            beta: 0.5,
            log: true,
        },
        chars: (0..v as u8).collect(),
        lnp: (0..v).map(|_| rng.normal() as f32).collect(),
        scales: (0..v * groups)
            .map(|_| rng.uniform() as f32 + 0.01)
            .collect(),
        codes: (0..v * d).map(|_| (rng.below(3) as i8) - 1).collect(),
    }
}

/// A foldlm ledger folded from small-integer features (exact in f32 and f64).
pub fn synth_ledger() -> (Ledger, usize, usize) {
    let (d, v, m) = (6usize, 5usize, 40usize);
    let mut rng = Rng(0x1ed9 | 1);
    let phi: Vec<f32> = (0..m * d).map(|_| rng.below(5) as f32 - 2.0).collect();
    let tg: Vec<usize> = (0..m).map(|_| rng.below(v)).collect();
    let mut led = Ledger::new(d, v);
    led.fold_batch(
        &phi,
        &tg,
        m,
        d,
        v,
        &mut vec![0f32; d * d],
        &mut vec![0f32; d * v],
    );
    (led, d, v)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Minimal safetensors file: `name -> f32 tensor`, in the given order.
fn safetensors_file(tensors: &[(&str, &[f32])]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut data: Vec<u8> = Vec::new();
    for (i, (name, vals)) in tensors.iter().enumerate() {
        let (a, b) = (data.len(), data.len() + 4 * vals.len());
        if i > 0 {
            header.push(',');
        }
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{a},{b}]}}",
            vals.len()
        ));
        data.extend_from_slice(&f32_bytes(vals));
    }
    header.push('}');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&data);
    out
}

/// The format whose loader reads `fmt`: an OLD-version row (`nsd_v1`, ...) is read by the same loader as its current one.
pub fn base_fmt(fmt: &str) -> &str {
    match fmt {
        "nsd_v1" => "nsd",
        "countlm_seed_v1" => "countlm_seed",
        "token_seed_v2" => "token_seed",
        "flm_v2" => "flm",
        "ledger_v1" => "ledger",
        "fold_blob_v1" => "fold_blob",
        other => other,
    }
}

/// What an older build wrote for the same model: the current bytes without the trailer under the old magic
/// (`NSD1`, `HTCLM02`, `FLM2`, `FLL1`, `FOLD`), or for the `.seed` of `CountLM` the bare codec stream.
fn old_version(fmt: &str, new: &[u8]) -> Vec<u8> {
    let body = &new[..new.len() - 8];
    let swap = |magic: &[u8]| {
        let mut v = body.to_vec();
        v[..magic.len()].copy_from_slice(magic);
        v
    };
    match fmt {
        "nsd_v1" => swap(b"NSD1"),
        "countlm_seed_v1" => body[5..].to_vec(), // drop the `HTCK2` magic: what is left is the codec stream
        "token_seed_v2" => swap(b"HTCLM02"),
        "flm_v2" => swap(b"FLM2"),
        "ledger_v1" => swap(b"FLL1"),
        "fold_blob_v1" => swap(b"FOLD"),
        other => panic!("no old version of {other}"),
    }
}

/// The pristine files of one format: `(file name, bytes)`; the first is the one a single-file loader opens.
pub fn pristine(fmt: &str) -> Vec<(String, Vec<u8>)> {
    if base_fmt(fmt) != fmt {
        let mut files = pristine(base_fmt(fmt));
        files[0].1 = old_version(fmt, &files[0].1);
        return files;
    }
    let one = |name: &str, b: Vec<u8>| vec![(name.to_string(), b)];
    match fmt {
        "nsd" => {
            let m = trained_tiny(Mode::Ternary, 20);
            let tmp = std::env::temp_dir().join(format!("qualify-nsd-{}.nsd", std::process::id()));
            let chars: Vec<u8> = (0..m.cfg.vocab as u8).map(|c| b'a' + c).collect();
            m.save_nsd(&chars, tmp.to_str().unwrap()).unwrap();
            let b = std::fs::read(&tmp).unwrap();
            std::fs::remove_file(&tmp).ok();
            one("model.nsd", b)
        }
        "state" => one("trainer.nss", trained_tiny(Mode::Fp, 20).save_state()),
        "countlm_seed" => {
            let mut lm = CountLM::new(3);
            lm.fold(&gen_text(400, 1));
            one("model.seed", lm.seed_bytes())
        }
        "token_seed" => {
            let mut lm = TokenCountLM::new(4, 256);
            lm.fold_ranges_par_bytes(&gen_text(3000, 2), &[(0, 3000)]);
            one("token.seed", lm.seed_bytes())
        }
        "flm" => {
            let tmp = std::env::temp_dir().join(format!("qualify-flm-{}.flm", std::process::id()));
            synth_flm().save(tmp.to_str().unwrap()).unwrap();
            let b = std::fs::read(&tmp).unwrap();
            std::fs::remove_file(&tmp).ok();
            one("model.flm", b)
        }
        "ledger" => {
            let (led, d, v) = synth_ledger();
            let tmp = std::env::temp_dir().join(format!("qualify-led-{}.fll", std::process::id()));
            led.save(d, v, tmp.to_str().unwrap()).unwrap();
            let b = std::fs::read(&tmp).unwrap();
            std::fs::remove_file(&tmp).ok();
            one("ledger.fll", b)
        }
        "fold_blob" => {
            let mut ps = ParamSet::new();
            ps.add("embed").add("head");
            let mut rng = Rng(0xb10b | 1);
            let a: Vec<f32> = (0..64).map(|_| rng.normal() as f32).collect();
            let b: Vec<f32> = (0..32).map(|_| rng.normal() as f32).collect();
            let lin = Lineage {
                run_id: "qualify".into(),
                step: 20,
                config: vec![("layers".into(), "2".into())],
                dataset: "synthetic".into(),
                metric: Some(1.5),
                ema: Some(1.6),
            };
            let blob = pack(
                &ps,
                |n| if n == "embed" { a.clone() } else { b.clone() },
                &lin,
            );
            one("ckpt.fold", blob)
        }
        "sharded_safetensors" => {
            let mut rng = Rng(0x57ad | 1);
            let t: Vec<Vec<f32>> = [48usize, 32, 40, 24]
                .iter()
                .map(|&n| (0..n).map(|_| rng.normal() as f32).collect())
                .collect();
            let s1 = safetensors_file(&[("a.weight", &t[0]), ("b.weight", &t[1])]);
            let s2 = safetensors_file(&[("c.weight", &t[2]), ("d.weight", &t[3])]);
            let idx = "{\"metadata\":{},\"weight_map\":{\"a.weight\":\"model-00001-of-00002.safetensors\",\"b.weight\":\"model-00001-of-00002.safetensors\",\"c.weight\":\"model-00002-of-00002.safetensors\",\"d.weight\":\"model-00002-of-00002.safetensors\"}}";
            vec![
                (
                    "model.safetensors.index.json".to_string(),
                    idx.as_bytes().to_vec(),
                ),
                ("model-00001-of-00002.safetensors".to_string(), s1),
                ("model-00002-of-00002.safetensors".to_string(), s2),
            ]
        }
        other => panic!("unknown format {other}"),
    }
}

/// Write `files` into `dir` (created, emptied first).
pub fn materialize(dir: &Path, files: &[(String, Vec<u8>)]) {
    std::fs::remove_dir_all(dir).ok();
    std::fs::create_dir_all(dir).unwrap();
    for (n, b) in files {
        std::fs::write(dir.join(n), b).unwrap();
    }
}

/// The path the format's loader is handed, given the directory its files live in.
pub fn load_path(fmt: &str, dir: &Path, files: &[(String, Vec<u8>)]) -> PathBuf {
    if fmt == "sharded_safetensors" {
        dir.to_path_buf()
    } else {
        dir.join(&files[0].0)
    }
}

fn fp_f32(h: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        h.extend_from_slice(&x.to_bits().to_le_bytes());
    }
}

/// Canonical digest of a byte `CountLM`: its `.seed` payload entries, sorted (the table iterates in hash order).
pub fn countlm_digest(lm: &CountLM) -> u64 {
    let b = lm.seed_bytes();
    let payload = hashtrinity::codec::decompress(&b[5..b.len() - 8]); // `HTCK2` magic, codec stream, trailer
    let mut ent: Vec<&[u8]> = payload[16..].chunks_exact(19).collect();
    ent.sort_unstable();
    let mut h = payload[..16].to_vec();
    for e in ent {
        h.extend_from_slice(e);
    }
    fnv64(&h)
}

/// Whether two byte `CountLM`s hold identical counts: the group inverse makes this exact and cheap (`a ⊖ b` leaves
/// zero nonzero entries iff every key cancels), with no trip through the context-mixing codec, which runs at
/// about 50 KB/s and would dominate a many-trial check. The sorted-entry digest above cross-checks this oracle.
pub fn counts_equal(a: &CountLM, b: &CountLM) -> bool {
    let mut d = a.clone();
    d.unfold(b);
    d.signature() == (0, 0) && a.signature() == b.signature()
}

/// Canonical digests of a `TokenCountLM`: `(counts, links)`, each over sorted entries. `link_conflicts` is an
/// event count that depends on fold schedule, so it is deliberately in neither.
pub fn token_digests(lm: &TokenCountLM) -> (u64, u64) {
    let p = lm.seed_bytes();
    let n_shard = u64::from_le_bytes(p[20..28].try_into().unwrap()) as usize;
    let counts = &p[28..28 + 16 * n_shard];
    let n_link =
        u64::from_le_bytes(p[28 + 16 * n_shard..36 + 16 * n_shard].try_into().unwrap()) as usize;
    let links = &p[36 + 16 * n_shard..36 + 16 * n_shard + 16 * n_link];
    let digest = |b: &[u8]| {
        let mut e: Vec<&[u8]> = b.chunks_exact(16).collect();
        e.sort_unstable();
        let mut h = p[7..12].to_vec(); // order + vocab
        for x in e {
            h.extend_from_slice(x);
        }
        fnv64(&h)
    };
    (digest(counts), digest(links))
}

fn ledger_fp(led: &Ledger, d: usize, v: usize) -> u64 {
    let tmp = std::env::temp_dir().join(format!("qualify-ledfp-{}.fll", std::process::id()));
    led.save(d, v, tmp.to_str().unwrap()).unwrap();
    let b = std::fs::read(&tmp).unwrap();
    std::fs::remove_file(&tmp).ok();
    fnv64(&b)
}

/// Load `path` with the format's own loader and fingerprint the result; `Err` is the loader's error.
pub fn load_fp(fmt: &str, path: &Path) -> Result<u64, String> {
    let fmt = base_fmt(fmt);
    let ps = path.to_str().unwrap();
    let e = |x: std::io::Error| x.to_string();
    match fmt {
        "nsd" => {
            let (m, chars) = NullSeed::load_nsd(ps).map_err(e)?;
            let mut h = chars;
            for w in [
                m.cfg.vocab,
                m.cfg.n_layer,
                m.cfg.n_head,
                m.cfg.n_embd,
                m.cfg.block,
            ] {
                h.extend_from_slice(&(w as u64).to_le_bytes());
            }
            h.push(u8::from(m.cfg.has_bias));
            h.push(m.mode as u8);
            fp_f32(&mut h, &m.p);
            Ok(fnv64(&h))
        }
        "state" => {
            let b = std::fs::read(path).map_err(e)?;
            let m = NullSeed::load_state(&b).map_err(e)?;
            Ok(fnv64(&m.save_state()))
        }
        "countlm_seed" => {
            // served behaviour: signature plus the next-byte distribution at every third position of the corpus
            let lm = CountLM::load(ps).map_err(e)?;
            let r = lm.reader();
            let text = gen_text(400, 1);
            let mut h = lm.order().to_le_bytes().to_vec();
            h.extend_from_slice(&lm.signature().0.to_le_bytes());
            for i in (0..text.len() - 4).step_by(3) {
                for p in r.dist(&text[i..i + 3]) {
                    h.extend_from_slice(&p.to_bits().to_le_bytes());
                }
            }
            Ok(fnv64(&h))
        }
        "token_seed" => {
            let (a, b) = token_digests(&TokenCountLM::load(ps).map_err(e)?);
            Ok(a ^ b.rotate_left(1))
        }
        "flm" => {
            let a = FoldLmArt::load(ps).map_err(e)?;
            let mut h = Vec::new();
            for w in [a.v, a.k, a.de, a.dk, a.gammas.len(), a.group] {
                h.extend_from_slice(&(w as u64).to_le_bytes());
            }
            fp_f32(&mut h, &a.gammas);
            fp_f32(&mut h, &[a.rho, a.t_emb, a.read.tau, a.read.beta]);
            h.push(u8::from(a.has_kn));
            h.push(u8::from(a.read.log));
            h.extend_from_slice(&a.seed.to_le_bytes());
            h.extend_from_slice(&a.chars);
            fp_f32(&mut h, &a.lnp);
            fp_f32(&mut h, &a.scales);
            h.extend(a.codes.iter().map(|&c| c as u8));
            Ok(fnv64(&h))
        }
        "ledger" => {
            let (led, d, v) = Ledger::load(ps).map_err(e)?;
            Ok(ledger_fp(&led, d, v))
        }
        "fold_blob" => {
            let b = std::fs::read(path).map_err(e)?;
            let u = unpack(&b)?;
            let mut h = u.manifest.into_bytes();
            h.extend_from_slice(&u.data);
            h.extend_from_slice(u.meta.to_tsv().as_bytes());
            Ok(fnv64(&h))
        }
        "sharded_safetensors" => {
            let ck = Checkpoint::open(path).map_err(|x| x.to_string())?;
            let mut h = Vec::new();
            for n in ["a.weight", "b.weight", "c.weight", "d.weight"] {
                let t = ck.tensor(n).map_err(|x| x.to_string())?;
                h.extend_from_slice(n.as_bytes());
                fp_f32(&mut h, &t.values);
            }
            Ok(fnv64(&h))
        }
        other => Err(format!("unknown format {other}")),
    }
}
