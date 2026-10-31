//! Verify the DCT-II transform against its definition.
// Verify DCT-II transform correctness
fn main() {
    use std::f64::consts::PI;

    let n = 8usize;
    // Build DCT-II basis
    let mut basis = vec![0.0f64; n * n];
    for k in 0..n {
        let scale = if k == 0 {
            (1.0 / n as f64).sqrt()
        } else {
            (2.0 / n as f64).sqrt()
        };
        for i in 0..n {
            basis[k * n + i] =
                scale * ((2.0 * i as f64 + 1.0) * k as f64 * PI / (2.0 * n as f64)).cos();
        }
    }

    // Test signal: ramp
    let signal: [f64; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];

    // Forward DCT-II: coef[k] = Σ_i D[k,i] * signal[i]
    let mut coef = [0.0f64; 8];
    for k in 0..n {
        let mut s = 0.0;
        for i in 0..n {
            s += basis[k * n + i] * signal[i];
        }
        coef[k] = s;
    }

    // Inverse DCT-II: recon[i] = Σ_k D[k,i] * coef[k] = Σ_k D[k,i] * Σ_j D[k,j] * signal[j]
    // = Σ_j signal[j] * Σ_k D[k,i] * D[k,j]
    // For orthonormal D: Σ_k D[k,i] * D[k,j] = δ_ij
    // So recon[i] = signal[i] exactly
    let mut recon = [0.0f64; 8];
    for i in 0..n {
        let mut s = 0.0;
        for k in 0..n {
            s += basis[k * n + i] * coef[k];
        }
        recon[i] = s;
    }

    println!("Original: {:?}", &signal[..4]);
    println!("Recon:    {:?}", &recon[..4]);
    let err: f64 = signal
        .iter()
        .zip(recon.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    println!("Recon MSE: {:.2e} (should be ~0 for orthonormal)", err);

    // Check orthonormality: D^T D = I
    let mut dt_d = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += basis[k * n + i] * basis[k * n + j];
            }
            dt_d[i * n + j] = s;
        }
    }
    println!("\nD^T D (should be identity):");
    for i in 0..n {
        println!("  {:?}", &dt_d[i * n..i * n + n]);
    }
}
