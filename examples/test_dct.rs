//! Test DCT-II with constant and edge-constant patches.
use modelfold::spectral_image::dct_basis;

const PATCH_SIZE: usize = 8;

fn main() {
    let basis = dct_basis(PATCH_SIZE);

    // Test 1: constant patch = 0.5 everywhere
    // DC coefficient = 0.5 * sqrt(8*8) = 0.5 * 8 = 4 (orthonormal scaling)
    // All AC coefficients = 0
    let const_patch: [f64; 64] = [0.5; 64];

    // Forward DCT: col then row (column-major)
    let mut blk = const_patch; // column-major input
    let mut col_proj = [0.0f64; 64];
    for j in 0..8 {
        for i in 0..8 {
            let mut s = 0.0;
            for k in 0..8 {
                s += blk[k * 8 + j] * basis[i * 8 + k]; // col transform
            }
            col_proj[i * 8 + j] = s;
        }
    }
    let mut coef = [0.0f64; 64];
    for i in 0..8 {
        for j in 0..8 {
            let mut s = 0.0;
            for l in 0..8 {
                s += col_proj[j * 8 + l] * basis[i * 8 + l]; // row transform
            }
            coef[j * 8 + i] = s;
        }
    }

    println!(
        "Constant patch DC coef[0][0] = {:.6} (expected ~4.0)",
        coef[0]
    );
    println!("Constant patch AC coefs (should be ~0):");
    let mut ac_max = 0.0f64;
    for k in 0..8 {
        for l in 0..8 {
            if k != 0 || l != 0 {
                ac_max = ac_max.max(coef[k * 8 + l].abs());
            }
        }
    }
    println!("  max |AC| = {:.6}", ac_max);

    // Inverse DCT
    let mut row_proj = [0.0f64; 64];
    for i in 0..8 {
        for j in 0..8 {
            let mut s = 0.0;
            for k in 0..8 {
                s += coef[j * 8 + k] * basis[i * 8 + k]; // row inverse
            }
            row_proj[j * 8 + i] = s;
        }
    }
    let mut recon = [0.0f64; 64];
    for j in 0..8 {
        for i in 0..8 {
            let mut s = 0.0;
            for l in 0..8 {
                s += row_proj[l * 8 + j] * basis[i * 8 + l]; // col inverse
            }
            recon[i * 8 + j] = s;
        }
    }

    let err_max = recon
        .iter()
        .zip(const_patch.iter())
        .map(|(r, c)| (r - c).abs())
        .fold(0.0f64, f64::max);
    println!(
        "\nInverse DCT max error: {:.2e} (should be near 0)",
        err_max
    );

    // Test 2: step edge (left half = 0, right half = 1)
    let mut step_patch = [0.0f64; 64];
    for j in 0..8 {
        for i in 0..8 {
            step_patch[j * 8 + i] = if i < 4 { 0.0 } else { 1.0 };
        }
    }

    // Forward
    let mut col_proj2 = [0.0f64; 64];
    for j in 0..8 {
        for i in 0..8 {
            let mut s = 0.0;
            for k in 0..8 {
                s += step_patch[k * 8 + j] * basis[i * 8 + k];
            }
            col_proj2[i * 8 + j] = s;
        }
    }
    let mut coef2 = [0.0f64; 64];
    for i in 0..8 {
        for j in 0..8 {
            let mut s = 0.0;
            for l in 0..8 {
                s += col_proj2[j * 8 + l] * basis[i * 8 + l];
            }
            coef2[j * 8 + i] = s;
        }
    }

    // Threshold at 0.1, reconstruct
    let coef_thresh: Vec<f64> = coef2
        .iter()
        .map(|&v| if v.abs() < 0.1 { 0.0 } else { v })
        .collect();

    let mut row_proj2 = [0.0f64; 64];
    for i in 0..8 {
        for j in 0..8 {
            let mut s = 0.0;
            for k in 0..8 {
                s += coef_thresh[j * 8 + k] * basis[i * 8 + k];
            }
            row_proj2[j * 8 + i] = s;
        }
    }
    let mut recon2 = [0.0f64; 64];
    for j in 0..8 {
        for i in 0..8 {
            let mut s = 0.0;
            for l in 0..8 {
                s += row_proj2[l * 8 + j] * basis[i * 8 + l];
            }
            recon2[i * 8 + j] = s;
        }
    }

    let mse: f64 = recon2
        .iter()
        .zip(step_patch.iter())
        .map(|(r, c)| (r - c).powi(2))
        .sum::<f64>()
        / 64.0;
    println!("\nStep patch with τ=0.1 threshold:");
    println!("  recon DC = {:.4} (expected ~0.5)", recon2[0]);
    println!("  MSE = {:.6}", mse);
    let psnr = if mse > 0.0 {
        20.0 * 1.0_f64.log10() - 10.0 * mse.log10()
    } else {
        999.0
    };
    println!(
        "  PSNR = {:.2} dB (high value expected since threshold kills AC)",
        psnr
    );
}
