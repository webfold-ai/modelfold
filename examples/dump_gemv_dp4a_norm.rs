//! Throwaway: dump the emitted SPIR-V of `gemv_dp4a_norm_bytes` for `spirv-dis` (see the notes below).
// Throwaway: dump real emitted SPIR-V bytes for gemv_dp4a_norm_bytes (Q8 chart, DP4A path)
// to a .spv file for spirv-dis, matching hashtrinity's own kernel-bytes-producing API
// (src/simt_nn.rs). Not part of the crate — for real-instruction-frequency measurement.
fn main() {
    let bytes = modelfold::simt_nn::gemv_dp4a_norm_bytes(
        256,
        256,
        256,
        1,
        modelfold::simt::Carrier::Q8,
        1e-5,
        None,
    );
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/gemv_dp4a_norm.spv".to_string());
    std::fs::write(&path, &bytes).expect("write spv");
    eprintln!("wrote {} bytes to {}", bytes.len(), path);
}
