//! Scalar, checkpoint-backed CLIP-L/14 image encoder.
//!
//! The fixed architecture is patch14 convolution, 257 learned-position tokens of width 1024, and
//! 24 pre-norm blocks with 16-head full bidirectional attention and QuickGELU 4096-wide MLPs. Dense
//! attention costs `O(layers * tokens^2 * width)` and the affine layers cost their model FLOPs.
//! Payloads are direct-read one tensor at a time; peak working memory is weights for the current
//! operation plus `O(tokens * (width + mlp_width + 3*width))` activations. This is not O(1)
//! inference.

use super::model::{normalized_embedding, Embedder, Embedding, ImageView, RegionRequest};
use crate::data::safetensors::{Checkpoint, CheckpointError};
use std::fmt;
use std::path::Path;

const IMAGE: usize = 224;
const PATCH: usize = 14;
const GRID: usize = 16;
const TOKENS: usize = 257;
const WIDTH: usize = 1024;
const DEPTH: usize = 24;
const HEADS: usize = 16;
const HEAD_WIDTH: usize = 64;
const MLP: usize = 4096;

/// Owned CLIP token matrix in row-major `[tokens, width]` layout.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipTokens {
    /// Matrix dimensions, always `[257, 1024]` for this model.
    pub shape: [usize; 2],
    /// Row-major token values.
    pub values: Vec<f32>,
}

/// CLIP checkpoint, image, or numerical failure.
#[derive(Debug)]
pub enum ClipError {
    /// Checkpoint framing, lookup, or I/O failed.
    Checkpoint(CheckpointError),
    /// A checkpoint tensor has the wrong dimensions.
    Shape {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// CHW input is not exactly `[3,224,224]`.
    InputLength { expected: usize, actual: usize },
    /// Image views must have one gray, three RGB, or four RGBA channels.
    UnsupportedChannels(u8),
    /// The requested region is empty or outside the source image.
    InvalidRegion,
    /// Input or output contained a non-finite value, or CLS had zero norm.
    Numerical,
}

impl fmt::Display for ClipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Checkpoint(e) => write!(f, "{e}"),
            Self::Shape {
                name,
                expected,
                actual,
            } => write!(f, "{name}: expected {expected:?}, got {actual:?}"),
            Self::InputLength { expected, actual } => {
                write!(f, "expected {expected} CHW values, got {actual}")
            }
            Self::UnsupportedChannels(c) => write!(f, "unsupported image channel count {c}"),
            Self::InvalidRegion => write!(f, "invalid image region"),
            Self::Numerical => write!(f, "non-finite or zero-norm CLIP result"),
        }
    }
}

impl std::error::Error for ClipError {}

impl From<CheckpointError> for ClipError {
    fn from(value: CheckpointError) -> Self {
        Self::Checkpoint(value)
    }
}

/// A validated CLIP-L/14 image encoder checkpoint.
pub struct ClipL14 {
    checkpoint: Checkpoint,
}

impl ClipL14 {
    /// Opens a checkpoint and validates every tensor used by the forward pass before inference.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ClipError> {
        let checkpoint = Checkpoint::open(path)?;
        validate(
            &checkpoint,
            "model.vision_model.embeddings.patch_embedding.weight",
            &[WIDTH, 3, PATCH, PATCH],
        )?;
        validate(
            &checkpoint,
            "model.vision_model.embeddings.class_embedding",
            &[WIDTH],
        )?;
        validate(
            &checkpoint,
            "model.vision_model.embeddings.position_embedding.weight",
            &[TOKENS, WIDTH],
        )?;
        validate(
            &checkpoint,
            "model.vision_model.pre_layrnorm.weight",
            &[WIDTH],
        )?;
        validate(
            &checkpoint,
            "model.vision_model.pre_layrnorm.bias",
            &[WIDTH],
        )?;
        for layer in 0..DEPTH {
            let prefix = format!("model.vision_model.transformer.layers.{layer}");
            validate(
                &checkpoint,
                &format!("{prefix}.layer_norm1.weight"),
                &[WIDTH],
            )?;
            validate(&checkpoint, &format!("{prefix}.layer_norm1.bias"), &[WIDTH])?;
            validate(
                &checkpoint,
                &format!("{prefix}.self_attn.qkv_proj.weight"),
                &[3 * WIDTH, WIDTH],
            )?;
            validate(
                &checkpoint,
                &format!("{prefix}.self_attn.qkv_proj.bias"),
                &[3 * WIDTH],
            )?;
            validate(
                &checkpoint,
                &format!("{prefix}.self_attn.out_proj.weight"),
                &[WIDTH, WIDTH],
            )?;
            validate(
                &checkpoint,
                &format!("{prefix}.self_attn.out_proj.bias"),
                &[WIDTH],
            )?;
            validate(
                &checkpoint,
                &format!("{prefix}.layer_norm2.weight"),
                &[WIDTH],
            )?;
            validate(&checkpoint, &format!("{prefix}.layer_norm2.bias"), &[WIDTH])?;
            validate(
                &checkpoint,
                &format!("{prefix}.mlp.fc1.weight"),
                &[MLP, WIDTH],
            )?;
            validate(&checkpoint, &format!("{prefix}.mlp.fc1.bias"), &[MLP])?;
            validate(
                &checkpoint,
                &format!("{prefix}.mlp.fc2.weight"),
                &[WIDTH, MLP],
            )?;
            validate(&checkpoint, &format!("{prefix}.mlp.fc2.bias"), &[WIDTH])?;
        }
        Ok(Self { checkpoint })
    }

    /// Runs the encoder over normalized row-major CHW `[3,224,224]` values.
    pub fn forward_chw(&self, image: &[f32]) -> Result<ClipTokens, ClipError> {
        if image.len() != 3 * IMAGE * IMAGE {
            return Err(ClipError::InputLength {
                expected: 3 * IMAGE * IMAGE,
                actual: image.len(),
            });
        }
        if image.iter().any(|x| !x.is_finite()) {
            return Err(ClipError::Numerical);
        }
        let mut x = self.patch_embed(image)?;
        for layer in 0..DEPTH {
            x = self.block(x, layer)?;
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(ClipError::Numerical);
        }
        Ok(ClipTokens {
            shape: [TOKENS, WIDTH],
            values: x,
        })
    }

    /// Preprocesses an image and runs the complete encoder.
    pub fn forward_image(&self, image: ImageView<'_>) -> Result<ClipTokens, ClipError> {
        self.forward_chw(&preprocess(image)?)
    }

    fn get(&self, name: &str) -> Result<Vec<f32>, ClipError> {
        Ok(self.checkpoint.tensor(name)?.values)
    }

    fn patch_embed(&self, image: &[f32]) -> Result<Vec<f32>, ClipError> {
        let weight = self.get("model.vision_model.embeddings.patch_embedding.weight")?;
        let class = self.get("model.vision_model.embeddings.class_embedding")?;
        let position = self.get("model.vision_model.embeddings.position_embedding.weight")?;
        let mut x = vec![0.0; TOKENS * WIDTH];
        x[..WIDTH].copy_from_slice(&class);
        for gy in 0..GRID {
            for gx in 0..GRID {
                let token = 1 + gy * GRID + gx;
                for oc in 0..WIDTH {
                    let mut sum = 0.0;
                    let wb = oc * 3 * PATCH * PATCH;
                    for channel in 0..3 {
                        for ky in 0..PATCH {
                            let iy = gy * PATCH + ky;
                            for kx in 0..PATCH {
                                let ix = gx * PATCH + kx;
                                sum += weight[wb + channel * PATCH * PATCH + ky * PATCH + kx]
                                    * image[channel * IMAGE * IMAGE + iy * IMAGE + ix];
                            }
                        }
                    }
                    x[token * WIDTH + oc] = sum;
                }
            }
        }
        for (value, positional) in x.iter_mut().zip(position) {
            *value += positional;
        }
        let norm_w = self.get("model.vision_model.pre_layrnorm.weight")?;
        let norm_b = self.get("model.vision_model.pre_layrnorm.bias")?;
        layer_norm(&mut x, TOKENS, WIDTH, &norm_w, &norm_b);
        Ok(x)
    }

    fn block(&self, x: Vec<f32>, layer: usize) -> Result<Vec<f32>, ClipError> {
        let prefix = format!("model.vision_model.transformer.layers.{layer}");
        let mut normalized = x.clone();
        let norm_w = self.get(&format!("{prefix}.layer_norm1.weight"))?;
        let norm_b = self.get(&format!("{prefix}.layer_norm1.bias"))?;
        layer_norm(&mut normalized, TOKENS, WIDTH, &norm_w, &norm_b);
        let qkv_w = self.get(&format!("{prefix}.self_attn.qkv_proj.weight"))?;
        let qkv_b = self.get(&format!("{prefix}.self_attn.qkv_proj.bias"))?;
        let qkv = linear(&normalized, TOKENS, WIDTH, &qkv_w, Some(&qkv_b), 3 * WIDTH);
        drop((normalized, qkv_w, qkv_b));
        let attended = attention(&qkv);
        drop(qkv);
        let out_w = self.get(&format!("{prefix}.self_attn.out_proj.weight"))?;
        let out_b = self.get(&format!("{prefix}.self_attn.out_proj.bias"))?;
        let projected = linear(&attended, TOKENS, WIDTH, &out_w, Some(&out_b), WIDTH);
        drop((attended, out_w, out_b));
        let mut residual = x;
        for (value, update) in residual.iter_mut().zip(projected) {
            *value += update;
        }

        let mut normalized = residual.clone();
        let norm_w = self.get(&format!("{prefix}.layer_norm2.weight"))?;
        let norm_b = self.get(&format!("{prefix}.layer_norm2.bias"))?;
        layer_norm(&mut normalized, TOKENS, WIDTH, &norm_w, &norm_b);
        let fc1_w = self.get(&format!("{prefix}.mlp.fc1.weight"))?;
        let fc1_b = self.get(&format!("{prefix}.mlp.fc1.bias"))?;
        let mut hidden = linear(&normalized, TOKENS, WIDTH, &fc1_w, Some(&fc1_b), MLP);
        drop((normalized, fc1_w, fc1_b));
        for value in &mut hidden {
            *value = quick_gelu(*value);
        }
        let fc2_w = self.get(&format!("{prefix}.mlp.fc2.weight"))?;
        let fc2_b = self.get(&format!("{prefix}.mlp.fc2.bias"))?;
        let mlp = linear(&hidden, TOKENS, MLP, &fc2_w, Some(&fc2_b), WIDTH);
        drop((hidden, fc2_w, fc2_b));
        for (value, update) in residual.iter_mut().zip(mlp) {
            *value += update;
        }
        Ok(residual)
    }
}

impl Embedder for ClipL14 {
    type Error = ClipError;

    /// Uses the class token, CLIP's explicit global summary token, and returns its L2-normalized
    /// 1024-dimensional value. Regions are independently cropped then contain-resized.
    fn embed(&self, request: RegionRequest<'_>) -> Result<Vec<Embedding>, Self::Error> {
        let regions: Vec<Option<super::geometry::Rect>> = if request.regions.is_empty() {
            vec![None]
        } else {
            request.regions.iter().copied().map(Some).collect()
        };
        let mut output = Vec::with_capacity(regions.len());
        for region in regions {
            let view = region_view(request.image, region)?;
            let tokens = self.forward_image(view)?;
            let values =
                normalized_embedding(&tokens.values[..WIDTH]).map_err(|_| ClipError::Numerical)?;
            output.push(Embedding { region, values });
        }
        Ok(output)
    }
}

/// Converts gray, RGB, or RGBA interleaved bytes to normalized CHW `[3,224,224]`.
///
/// Resizing preserves aspect ratio using the reference's rounded contained dimensions, centers on
/// an RGB-127 canvas, and applies bilinear interpolation at half-pixel sample centers with edge
/// clamping. Alpha is ignored (RGBA is converted to RGB, not composited). Complexity is
/// `O(224^2)` output work and `O(3*224^2)` output memory.
pub fn preprocess(image: ImageView<'_>) -> Result<Vec<f32>, ClipError> {
    image.validate().map_err(|_| ClipError::InvalidRegion)?;
    if !matches!(image.channels, 1 | 3 | 4) {
        return Err(ClipError::UnsupportedChannels(image.channels));
    }
    let width = image.width as usize;
    let height = image.height as usize;
    let scale = (IMAGE as f32 / width as f32).min(IMAGE as f32 / height as f32);
    let resized_w = ((width as f32 * scale).round() as usize).clamp(1, IMAGE);
    let resized_h = ((height as f32 * scale).round() as usize).clamp(1, IMAGE);
    let x0 = (IMAGE - resized_w) / 2;
    let y0 = (IMAGE - resized_h) / 2;
    let padding = 127.0 / 127.5 - 1.0;
    let mut output = vec![padding; 3 * IMAGE * IMAGE];
    for y in 0..resized_h {
        let sy = ((y as f32 + 0.5) * height as f32 / resized_h as f32 - 0.5)
            .clamp(0.0, (height - 1) as f32);
        let ya = sy.floor() as usize;
        let yb = (ya + 1).min(height - 1);
        let fy = sy - ya as f32;
        for x in 0..resized_w {
            let sx = ((x as f32 + 0.5) * width as f32 / resized_w as f32 - 0.5)
                .clamp(0.0, (width - 1) as f32);
            let xa = sx.floor() as usize;
            let xb = (xa + 1).min(width - 1);
            let fx = sx - xa as f32;
            for channel in 0..3 {
                let a =
                    pixel(image, xa, ya, channel) * (1.0 - fx) + pixel(image, xb, ya, channel) * fx;
                let b =
                    pixel(image, xa, yb, channel) * (1.0 - fx) + pixel(image, xb, yb, channel) * fx;
                output[channel * IMAGE * IMAGE + (y0 + y) * IMAGE + x0 + x] =
                    (a * (1.0 - fy) + b * fy) / 127.5 - 1.0;
            }
        }
    }
    Ok(output)
}

fn pixel(image: ImageView<'_>, x: usize, y: usize, channel: usize) -> f32 {
    let channels = usize::from(image.channels);
    let source_channel = if channels == 1 { 0 } else { channel };
    f32::from(image.data[y * image.stride + x * channels + source_channel])
}

fn region_view<'a>(
    image: ImageView<'a>,
    region: Option<super::geometry::Rect>,
) -> Result<ImageView<'a>, ClipError> {
    let Some(region) = region else {
        return Ok(image);
    };
    if region.x0 < 0
        || region.y0 < 0
        || region.x1 <= region.x0
        || region.y1 <= region.y0
        || region.x1 > i64::from(image.width)
        || region.y1 > i64::from(image.height)
    {
        return Err(ClipError::InvalidRegion);
    }
    let offset =
        region.y0 as usize * image.stride + region.x0 as usize * usize::from(image.channels);
    ImageView::new(
        region.width() as u32,
        region.height() as u32,
        image.channels,
        image.stride,
        &image.data[offset..],
    )
    .map_err(|_| ClipError::InvalidRegion)
}

fn validate(checkpoint: &Checkpoint, name: &str, expected: &[usize]) -> Result<(), ClipError> {
    let actual = &checkpoint.info(name)?.shape;
    if actual != expected {
        return Err(ClipError::Shape {
            name: name.into(),
            expected: expected.to_vec(),
            actual: actual.clone(),
        });
    }
    Ok(())
}

#[inline]
fn quick_gelu(value: f32) -> f32 {
    value / (1.0 + (-1.702 * value).exp())
}

fn layer_norm(values: &mut [f32], rows: usize, width: usize, weight: &[f32], bias: &[f32]) {
    for row in values.chunks_exact_mut(width).take(rows) {
        let mean = row.iter().sum::<f32>() / width as f32;
        let variance = row.iter().map(|value| (value - mean).powi(2)).sum::<f32>() / width as f32;
        let inverse = 1.0 / (variance + 1.0e-5).sqrt();
        for index in 0..width {
            row[index] = (row[index] - mean) * inverse * weight[index] + bias[index];
        }
    }
}

fn linear(
    input: &[f32],
    rows: usize,
    width: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    output: usize,
) -> Vec<f32> {
    let mut result = vec![0.0; rows * output];
    for row in 0..rows {
        for out in 0..output {
            let mut sum = bias.map_or(0.0, |values| values[out]);
            for column in 0..width {
                sum += input[row * width + column] * weight[out * width + column];
            }
            result[row * output + out] = sum;
        }
    }
    result
}

fn attention(qkv: &[f32]) -> Vec<f32> {
    let mut output = vec![0.0; TOKENS * WIDTH];
    let scale = 1.0 / (HEAD_WIDTH as f32).sqrt();
    let mut logits = vec![0.0; TOKENS];
    for head in 0..HEADS {
        let q0 = head * HEAD_WIDTH;
        let k0 = WIDTH + q0;
        let v0 = 2 * WIDTH + q0;
        for query in 0..TOKENS {
            for key in 0..TOKENS {
                let mut dot = 0.0;
                for d in 0..HEAD_WIDTH {
                    dot += qkv[query * 3 * WIDTH + q0 + d] * qkv[key * 3 * WIDTH + k0 + d];
                }
                logits[key] = dot * scale;
            }
            let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut denominator = 0.0;
            for value in &mut logits {
                *value = (*value - maximum).exp();
                denominator += *value;
            }
            for key in 0..TOKENS {
                let probability = logits[key] / denominator;
                for d in 0..HEAD_WIDTH {
                    output[query * WIDTH + q0 + d] += probability * qkv[key * 3 * WIDTH + v0 + d];
                }
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_gray_exact_fill_and_padding() {
        let data = [0_u8, 255];
        let image = ImageView::new(2, 1, 1, 2, &data).unwrap();
        let output = preprocess(image).unwrap();
        let padding = 127.0 / 127.5 - 1.0;
        assert_eq!(output[0], padding);
        let y = (IMAGE - 112) / 2;
        assert_eq!(output[y * IMAGE], -1.0);
        assert_eq!(output[y * IMAGE + IMAGE - 1], 1.0);
        assert_eq!(output[IMAGE * IMAGE + y * IMAGE], -1.0);
    }

    #[test]
    fn preprocess_rgb_and_rgba_channel_semantics_are_exact() {
        let rgb = [0_u8, 127, 255];
        let rgba = [0_u8, 127, 255, 9];
        let a = preprocess(ImageView::new(1, 1, 3, 3, &rgb).unwrap()).unwrap();
        let b = preprocess(ImageView::new(1, 1, 4, 4, &rgba).unwrap()).unwrap();
        assert_eq!(a, b);
        assert_eq!(a[0], -1.0);
        assert_eq!(a[IMAGE * IMAGE], 127.0 / 127.5 - 1.0);
        assert_eq!(a[2 * IMAGE * IMAGE], 1.0);
        assert!(matches!(
            preprocess(ImageView::new(1, 1, 2, 2, &[0, 0]).unwrap()),
            Err(ClipError::UnsupportedChannels(2))
        ));
    }

    #[test]
    fn helper_math_matches_known_values() {
        assert_eq!(quick_gelu(0.0), 0.0);
        let mut row = vec![1.0, 3.0];
        layer_norm(&mut row, 1, 2, &[1.0, 1.0], &[0.0, 0.0]);
        assert!((row[0] + 0.999_995).abs() < 1.0e-5);
        assert!((row[1] - 0.999_995).abs() < 1.0e-5);
        assert_eq!(
            linear(&[2.0, 3.0], 1, 2, &[4.0, 5.0], Some(&[1.0]), 1),
            [24.0]
        );
    }

    #[test]
    fn load_rejects_first_malformed_checkpoint_shape() {
        let dir = std::env::temp_dir().join(format!("modelfold_clip_bad_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let header = r#"{"model.vision_model.embeddings.patch_embedding.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&0_f32.to_le_bytes());
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
        assert!(matches!(ClipL14::load(&dir), Err(ClipError::Shape { .. })));
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn load_npy(path: &Path) -> (Vec<usize>, Vec<f32>) {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(&bytes[..6], b"\x93NUMPY");
        let major = bytes[6];
        let (header_len, start) = if major == 1 {
            (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
        } else {
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12,
            )
        };
        let header = std::str::from_utf8(&bytes[start..start + header_len]).unwrap();
        assert!(header.contains("'<f4'") || header.contains("\"<f4\""));
        let shape_text = header.split("'shape':").nth(1).unwrap();
        let shape_text = shape_text
            .split('(')
            .nth(1)
            .unwrap()
            .split(')')
            .next()
            .unwrap();
        let shape = shape_text
            .split(',')
            .filter_map(|n| n.trim().parse().ok())
            .collect();
        let values = bytes[start + header_len..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        (shape, values)
    }

    #[test]
    #[ignore = "requires MODELFOLD_CLIP_ORACLE_DIR with checkpoint, clip_in.npy, and clip_out.npy"]
    fn real_checkpoint_matches_oracle() {
        let Ok(dir) = std::env::var("MODELFOLD_CLIP_ORACLE_DIR") else {
            return;
        };
        let input_path = Path::new(&dir).join("clip_in.npy");
        let output_path = Path::new(&dir).join("clip_out.npy");
        if !input_path.is_file() || !output_path.is_file() {
            return;
        }
        let (input_shape, input) = load_npy(&input_path);
        let (output_shape, expected) = load_npy(&output_path);
        assert_eq!(input_shape, [1, 3, IMAGE, IMAGE]);
        assert_eq!(output_shape, [1, TOKENS, WIDTH]);
        let actual = ClipL14::load(&dir).unwrap().forward_chw(&input).unwrap();
        let max_error = actual
            .values
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_error < 2.0e-2, "max abs error {max_error}");
    }
}
