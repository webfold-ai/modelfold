//! Head-to-head vision primitive benchmark against supplied reference repositories.
//!
//! The paired Supervision runner is `scripts/vision_h2h_supervision.py`. Both generate the same
//! class-aware NMS corpus and emit line-delimited JSON for direct result comparison.

use std::hint::black_box;
use std::time::Instant;

use modelfold::vision::post::nms;
use modelfold::vision::{NmsMode, Rect, ScoredRect};

fn corpus(n: usize) -> Vec<ScoredRect> {
    (0..n)
        .map(|index| {
            let cluster = index / 4;
            let within = (index % 4) as i64;
            let x0 = (cluster % 32) as i64 * 24 + within * 2;
            let y0 = (cluster / 32) as i64 * 24 + within * 2;
            ScoredRect {
                rect: Rect::new(x0, y0, x0 + 30, y0 + 30),
                score: (n - index) as f32,
                class_id: Some((cluster % 3) as u32),
            }
        })
        .collect()
}

fn digest(rects: &[ScoredRect]) -> (u64, u64) {
    rects.iter().fold((0, 0), |(sum, square_sum), item| {
        let class_id = u64::from(item.class_id.unwrap_or_default());
        let value = (item.rect.x0 as u64).wrapping_mul(3)
            ^ (item.rect.y0 as u64).wrapping_mul(5)
            ^ (item.rect.x1 as u64).wrapping_mul(7)
            ^ (item.rect.y1 as u64).wrapping_mul(11)
            ^ class_id.wrapping_mul(13);
        (
            sum.wrapping_add(value),
            square_sum.wrapping_add(value.wrapping_mul(value)),
        )
    })
}

fn percentile(samples: &mut [u128], numerator: usize, denominator: usize) -> u128 {
    samples.sort_unstable();
    let index = (samples.len() - 1) * numerator / denominator;
    samples[index]
}

fn peak_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status.lines().find_map(|line| {
                line.strip_prefix("VmHWM:")?
                    .split_whitespace()
                    .next()?
                    .parse()
                    .ok()
            })
        })
        .unwrap_or(0)
}

fn main() {
    for n in [128, 512, 2048] {
        let candidates = corpus(n);
        for _ in 0..3 {
            black_box(nms(&candidates, 1, 2, NmsMode::ClassAware));
        }

        let mut samples_ns = Vec::with_capacity(31);
        let mut last = Vec::new();
        for _ in 0..31 {
            let start = Instant::now();
            last = nms(black_box(&candidates), 1, 2, NmsMode::ClassAware);
            samples_ns.push(start.elapsed().as_nanos());
            black_box(&last);
        }
        let result_digest = digest(&last);
        let mut p50_samples = samples_ns.clone();
        let p50_ns = percentile(&mut p50_samples, 1, 2);
        let p95_ns = percentile(&mut samples_ns, 19, 20);
        let throughput = n as f64 * 1_000_000_000.0 / p50_ns as f64;
        println!(
            "{{\"engine\":\"modelfold\",\"case\":\"class_aware_nms\",\"n\":{n},\"kept\":{},\"digest\":[{},{}],\"p50_ns\":{p50_ns},\"p95_ns\":{p95_ns},\"items_per_second\":{throughput:.3},\"peak_rss_kib\":{}}}",
            last.len(),
            result_digest.0,
            result_digest.1,
            peak_rss_kib()
        );
    }
}
