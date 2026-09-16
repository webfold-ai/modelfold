//! Byte digests of the dense kernel modules — the gate that the MoE work did not move them.
fn fnv(b: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for x in b {
        h ^= *x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
fn main() {
    use modelfold::simt::Carrier::*;
    for (m, k, seg, c) in [
        (896u32, 896u32, 1u32, Q4),
        (4864, 896, 16, Q4),
        (896, 4864, 1, Q8),
        (1024, 512, 4, F16),
        (512, 512, 1, F32),
        (2048, 1024, 8, Q2),
    ] {
        let b = modelfold::simt::gemv_bytes(m, k, 128, seg, c);
        println!(
            "gemv     m{m} k{k} seg{seg} {c:?}: {} bytes, fnv {:#018x}",
            b.len(),
            fnv(&b)
        );
    }
    for (m, k, seg, c) in [
        (896u32, 896u32, 1u32, Q4),
        (4864, 896, 16, Q4),
        (896, 4864, 1, Q8),
        (2048, 1024, 8, Q2),
    ] {
        let b = modelfold::simt::gemv_dp4a_dyn_bytes(m, k, 128, seg, c);
        println!(
            "dp4a_dyn m{m} k{k} seg{seg} {c:?}: {} bytes, fnv {:#018x}",
            b.len(),
            fnv(&b)
        );
    }
    for (n, uo, dpw) in [(4864u32, 4864u32, 2u32), (1024, 1024, 1), (768, 768, 4)] {
        let b = modelfold::simt_nn::silu_mul_q_bytes(n, uo, dpw);
        println!(
            "silu_mul_q n{n} dpw{dpw}: {} bytes, fnv {:#018x}",
            b.len(),
            fnv(&b)
        );
    }
    for (n, eps) in [(896u32, 1e-6f32), (2048, 1e-5)] {
        let b = modelfold::simt_nn::rmsnorm_fused_bytes(n, eps);
        println!("rmsnorm n{n}: {} bytes, fnv {:#018x}", b.len(), fnv(&b));
    }
}
