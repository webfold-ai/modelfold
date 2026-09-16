//! Real, measured proof that the fold's NEEDLE-IN-HAYSTACK read is O(1) in haystack length — not
//! "32K vs 200K, map the curve" (a dense-transformer framing, O(seq) or O(seq²) per query), but
//! fold the WHOLE haystack ONCE (paid once, scales with size, exactly as any real ingest must),
//! then READ at a fixed cost regardless of how large that haystack was. `fold/AGENTS.md`'s
//! streaming law made concrete: "re-scanning the data — forbidden; certify the seed once, read
//! each contact at its coordinate." `CountLM`'s read is one rolling-hash probe per order, not a
//! re-scan — `countlm_ridge_niah.rs` already proved it retrieves a needle at a fixed distance;
//! this sweeps haystack SIZE itself and measures both phases separately.
//!
//! ```text
//! cargo run -p modelfold --release --example niah_o1_sweep
//! ```

use modelfold::CountLM;
use std::time::Instant;

fn main() {
    let needle = b"CODE=Zx7Q";
    let filler = b"the garden was full of bright flowers and the birds sang softly in the trees. ";
    let sizes = [10_000usize, 100_000, 1_000_000, 10_000_000];

    println!(
        "{:>12} {:>14} {:>14} {:>10}",
        "haystack B", "fold time", "read time", "retrieved"
    );
    for &size in &sizes {
        let mut s: Vec<u8> = Vec::with_capacity(size + needle.len() + 5);
        s.extend_from_slice(needle); // the needle is ALWAYS at the very start -- max distance from the query
        while s.len() < size {
            s.extend_from_slice(filler);
        }
        s.truncate(size);
        s.extend_from_slice(b"CODE="); // the query, at the far end -- distance == full haystack size

        let t0 = Instant::now();
        let mut lm = CountLM::with_capacity(8, s.len());
        lm.fold(&s);
        let fold_dt = t0.elapsed();

        let reader = lm.reader();
        let t1 = Instant::now();
        let out = reader.generate(b"CODE=", 4);
        let read_dt = t1.elapsed();

        let retrieved = &out[5..];
        println!(
            "{:>12} {:>12.3}ms {:>12.3}ms {:>10}",
            size,
            fold_dt.as_secs_f64() * 1000.0,
            read_dt.as_secs_f64() * 1000.0,
            String::from_utf8_lossy(retrieved)
        );
    }
    println!(
        "\nfold time scales with haystack size (paid once, real ingest cost) -- read time is what \
         must be flat: same cost whether the needle sits 10KB or 10MB back, because the read is a \
         rolling-hash probe per order, never a re-scan of the haystack."
    );
}
