//! Checks the concrete claim: forward and "backward" are the same traversal, not two sequential
//! passes. `grad_forward_mode_1l1h` computes dL/dtheta and dL/dgate in ONE left-to-right pass (no
//! cache, no reverse-time loop) by carrying the state's OWN tangent alongside it — itself just another
//! instance of the same rotor recurrence. Compares against `grad`'s existing reverse-mode (forward()
//! builds a full cache, then a separate reverse loop) on the SAME random model/data. If they agree,
//! the "two sequential passes" in `grad` are provably unnecessary for the coupling parameters.
//!
//!   cargo run --release -p modelfold --example rotor_forward_mode_check

use modelfold::rotorlm::RotorLM;

fn main() {
    let (v, d, h, layers) = (11usize, 8usize, 1usize, 1usize);
    let m = RotorLM::new(v, d, h, layers, 0xC0FFEE);
    let toks: Vec<usize> = (0..40).map(|i| (i * 3 + 1) % v).collect();

    let (loss_fwd, dtheta_fwd, dgate_fwd) = m.grad_forward_mode_1l1h(&toks);
    let (loss_rev, gr) = m.grad(&toks);
    // layers=1,h=1: the coupling entries sit at `v*d + 4*d*d` (gate) and `+h` (theta) — `grad`'s own
    // `loff` layout (Wq,Wk,Wv,Wo each d*d, then h gates, then h thetas).
    let base = v * d + 4 * d * d;
    let (dgate_rev, dtheta_rev) = (gr[base], gr[base + h]);

    println!("loss: forward-mode {loss_fwd:.10}  reverse-mode {loss_rev:.10}  (same forward() under both — sanity)");
    println!(
        "dL/dtheta: forward-mode {dtheta_fwd:.10}  reverse-mode {dtheta_rev:.10}  diff {:.3e}",
        (dtheta_fwd - dtheta_rev).abs()
    );
    println!(
        "dL/dgate:  forward-mode {dgate_fwd:.10}  reverse-mode {dgate_rev:.10}  diff {:.3e}",
        (dgate_fwd - dgate_rev).abs()
    );

    let ok = (loss_fwd - loss_rev).abs() < 1e-8
        && (dtheta_fwd - dtheta_rev).abs() < 1e-6
        && (dgate_fwd - dgate_rev).abs() < 1e-6;
    println!(
        "\n{}",
        if ok {
            "MATCH: the single forward pass reproduces grad's reverse-mode result exactly. Forward and backward ARE the same traversal for this parameter."
        } else {
            "MISMATCH: the forward-mode derivation above has a real error -- do not report this as working."
        }
    );
}
