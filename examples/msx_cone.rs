//! msx_cone — REG-3: the cone fraction of the MSXF2 feature coupling.
//!
//! Reads the framework's MSXF2 train file, quantizes each of the 10 per-slice features into
//! 16 bins, builds the co-occurrence coupling (each slice = a 10-clique over (feature, bin)
//! nodes), and reports `cone_fraction` over the top 16 modes. The `r` meter: ≈1 means a
//! dominant cone (learnable structure at this lift); small means a flat spectrum (no
//! structure — stop).

use modelfold::medical::msx::{self, F_SLICE, PLANES};
use modelfold::spectral::Coupling;

const BINS: usize = 16;
const NODES: usize = F_SLICE * BINS;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/data/rsna/fold/msx_train.bin".to_string());
    let studies = msx::load_features(&path);

    // Per-feature min/max over all slices (for binning).
    let mut mins = [f32::MAX; F_SLICE];
    let mut maxs = [f32::MIN; F_SLICE];
    for s in &studies {
        for p in 0..PLANES {
            let f = &s.planes[p];
            for sl in 0..s.slices(p) {
                for k in 0..F_SLICE {
                    let v = f[sl * F_SLICE + k];
                    mins[k] = mins[k].min(v);
                    maxs[k] = maxs[k].max(v);
                }
            }
        }
    }
    let span: [f32; F_SLICE] = std::array::from_fn(|k| (maxs[k] - mins[k]).max(1e-9));

    // Co-occurrence coupling: each slice is a 10-clique over (feature, bin) nodes.
    let mut c = Coupling::new(NODES);
    let mut n_slices = 0usize;
    for s in &studies {
        for p in 0..PLANES {
            let f = &s.planes[p];
            for sl in 0..s.slices(p) {
                let mut nodes = [0u32; F_SLICE];
                for k in 0..F_SLICE {
                    let v = f[sl * F_SLICE + k];
                    let bin = (((v - mins[k]) / span[k]) * BINS as f32).floor() as usize;
                    nodes[k] = (k * BINS + bin.min(BINS - 1)) as u32;
                }
                for a in 0..F_SLICE {
                    for b in a + 1..F_SLICE {
                        c.fold(nodes[a], nodes[b], 1.0);
                    }
                }
                n_slices += 1;
            }
        }
    }

    let modes = c.top_modes(16, 64);
    let cone = c.cone_fraction(&modes);
    let top = modes.first().map(|(l, _)| *l).unwrap_or(0.0);
    println!(
        "REG-3 cone_fraction({} slices, {} nodes, r=16) = {:.4}  (λ1={:.2})",
        n_slices, NODES, cone, top
    );
    println!(
        "verdict: {}",
        if cone > 0.5 {
            "cone dominant — learnable structure at this lift"
        } else {
            "FLAT — no learnable structure at this lift; stop"
        }
    );
}
