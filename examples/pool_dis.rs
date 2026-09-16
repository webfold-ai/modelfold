fn main() {
    std::fs::write(
        "/tmp/claude-1000/poolfill.spv",
        modelfold::simt_nn::pool_fill_bytes(2, 64, 2048, 64, 32, 16),
    )
    .unwrap();
}
