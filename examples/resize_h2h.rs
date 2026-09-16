//! Head-to-head exact downsampling benchmark against PureCV.

use std::hint::black_box;
use std::time::Instant;

use transcode::png::Image;
use transcode::resize::resize_area;

const SOURCE: usize = 1024;
const DESTINATION: usize = 256;

fn source() -> Vec<u8> {
    let mut state = 1_u64;
    let mut pixels = vec![0_u8; SOURCE * SOURCE * 4];
    for y in 0..SOURCE {
        for x in 0..SOURCE {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let index = (y * SOURCE + x) * 4;
            pixels[index] = ((x * 17 + y * 13) & 255) as u8;
            pixels[index + 1] = if (x + y) & 1 == 0 { 0 } else { 255 };
            pixels[index + 2] = (state >> 40) as u8;
            pixels[index + 3] = 255;
        }
    }
    pixels
}

fn oracle(pixels: &[u8]) -> Vec<u8> {
    let mut result = vec![0_u8; DESTINATION * DESTINATION * 4];
    for y in 0..DESTINATION {
        for x in 0..DESTINATION {
            for channel in 0..4 {
                let mut sum = 0_u32;
                for dy in 0..4 {
                    for dx in 0..4 {
                        sum +=
                            u32::from(pixels[(((y * 4 + dy) * SOURCE + x * 4 + dx) * 4) + channel]);
                    }
                }
                result[(y * DESTINATION + x) * 4 + channel] = (sum / 16) as u8;
            }
        }
    }
    result
}

fn quality(actual: &[u8], expected: &[u8]) -> (u8, f64) {
    let mut max_error = 0_u8;
    let mut squared_error = 0_f64;
    let mut count = 0_u64;
    for (pixel, truth) in actual.chunks_exact(4).zip(expected.chunks_exact(4)) {
        for channel in 0..3 {
            let error = pixel[channel].abs_diff(truth[channel]);
            max_error = max_error.max(error);
            squared_error += f64::from(error).powi(2);
            count += 1;
        }
    }
    if squared_error == 0.0 {
        return (max_error, f64::INFINITY);
    }
    let mse = squared_error / count as f64;
    (max_error, 10.0 * (255.0 * 255.0 / mse).log10())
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
    let engine = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "transcode".into());
    let pixels = source();
    let expected = oracle(&pixels);
    let mut samples = Vec::with_capacity(21);
    let actual = if engine == "transcode" {
        let image = Image {
            width: SOURCE as u32,
            height: SOURCE as u32,
            pixels,
        };
        for _ in 0..3 {
            black_box(resize_area(&image, DESTINATION as u32, DESTINATION as u32));
        }
        let mut output = Image {
            width: 0,
            height: 0,
            pixels: Vec::new(),
        };
        for _ in 0..21 {
            let start = Instant::now();
            output = resize_area(black_box(&image), DESTINATION as u32, DESTINATION as u32);
            samples.push(start.elapsed().as_nanos());
            black_box(&output);
        }
        output.pixels
    } else {
        panic!("engine must be transcode");
    };
    samples.sort_unstable();
    let p50_ns = samples[samples.len() / 2];
    let p95_ns = samples[(samples.len() - 1) * 19 / 20];
    let (max_error, psnr) = quality(&actual, &expected);
    println!(
        "{{\"engine\":\"{engine}\",\"case\":\"rgba_area_downsample_1024_to_256\",\"max_error\":{max_error},\"psnr_db\":{psnr},\"p50_ns\":{p50_ns},\"p95_ns\":{p95_ns},\"megapixels_per_second\":{:.3},\"peak_rss_kib\":{}}}",
        SOURCE as f64 * SOURCE as f64 * 1_000.0 / p50_ns as f64,
        peak_rss_kib()
    );
}
