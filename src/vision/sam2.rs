//! Checkpoint-backed SAM2.1 Hiera-T point-prompt segmentation.
//!
//! This is a dependency-free f32 port of Meta's Apache-2.0 SAM2 lineage, derived from the tracked
//! `gguf-compare/src/{sam2hiera,sam2mask}.rs` oracle implementations.  It deliberately keeps image
//! encoding separate from prompt decoding: the expensive Hiera/FPN result can be reused for any
//! number of point-prompt calls.
//!
//! Preprocessing contract: one-, three-, or four-channel interleaved bytes are interpreted as gray,
//! RGB, or RGBA (alpha ignored); RGB is bilinearly resized so its longest edge is 1024, placed at the
//! top-left of a 1024-square canvas, then converted to CHW as `(byte / 255 - mean) / std` with
//! ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`. Padding is
//! zero in normalized space. Point coordinates remain in source-image pixels and undergo the same
//! resize. Decoder logits are bilinearly expanded, padding is discarded, and masks are returned at
//! source resolution with a zero-logit threshold.
//!
//! CPU inference is dense and intentionally simple. Encoder global attention is quadratic in its
//! token count; window attention is quadratic per window. Decoder cross-attention is
//! `O((points + output tokens) * 64 * 64 * 256)`. Model weights are read on demand and activations,
//! including three FPN maps and attention workspaces, require hundreds of MiB for a 1024 image.

use std::f32::consts::{FRAC_1_SQRT_2, PI};
use std::fmt;
use std::path::Path;

use apeiron::map::hashtrinity::par::{Pool, SendPtr};

use super::model::{
    ImageView, ImageViewError, PointPrompt, Prompt, PromptedSegmenter, SegmentationRequest,
};
use super::observation::{AttributeValue, Geometry, Mask, MaskData, Observation};
use crate::data::safetensors::{Checkpoint, CheckpointError, Tensor};

const SIZE: usize = 1024;
const HID: usize = 256;
const EPS: f32 = 1.0e-6;
const STAGES: [usize; 4] = [1, 2, 7, 2];
const DIMS: [usize; 4] = [96, 192, 384, 768];
const HEADS: [usize; 4] = [1, 2, 4, 8];
const WINDOWS: [usize; 4] = [8, 4, 14, 7];
const GLOBAL_BLOCKS: [usize; 3] = [5, 7, 9];

/// A failure to load or execute SAM2.1 Hiera-T.
#[derive(Debug)]
pub enum Sam2Error {
    /// Checkpoint framing, I/O, or tensor lookup failed.
    Checkpoint(CheckpointError),
    /// A checkpoint tensor has a shape other than the architecture requires.
    TensorShape {
        /// Exact checkpoint tensor name.
        name: String,
        /// Required row-major shape.
        expected: Vec<usize>,
        /// Stored row-major shape.
        actual: Vec<usize>,
    },
    /// The borrowed image layout is invalid.
    InvalidImage(ImageViewError),
    /// Only gray, RGB, and RGBA byte images are accepted.
    UnsupportedChannels(u8),
    /// A box, mask, or text prompt was supplied.
    UnsupportedPrompt(&'static str),
    /// No point prompt was supplied.
    EmptyPrompts,
    /// A point coordinate is non-finite or outside the source image.
    InvalidPoint { index: usize },
    /// An embedding or decoder helper has malformed dimensions.
    InvalidShape(&'static str),
    /// The Vulkan backend could not initialize or execute an operation.
    #[cfg(feature = "gpu")]
    Gpu(String),
}

impl fmt::Display for Sam2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Checkpoint(e) => write!(f, "SAM2 checkpoint: {e}"),
            Self::TensorShape {
                name,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "tensor {name} has shape {actual:?}, expected {expected:?}"
                )
            }
            Self::InvalidImage(e) => write!(f, "invalid image: {e:?}"),
            Self::UnsupportedChannels(c) => write!(f, "SAM2 does not support {c} image channels"),
            Self::UnsupportedPrompt(kind) => {
                write!(f, "SAM2 point decoder does not support {kind} prompts")
            }
            Self::EmptyPrompts => write!(f, "SAM2 requires at least one point prompt"),
            Self::InvalidPoint { index } => {
                write!(f, "point prompt {index} is outside the image or non-finite")
            }
            Self::InvalidShape(detail) => write!(f, "invalid SAM2 tensor dimensions: {detail}"),
            #[cfg(feature = "gpu")]
            Self::Gpu(detail) => write!(f, "SAM2 GPU: {detail}"),
        }
    }
}

impl std::error::Error for Sam2Error {}

impl From<CheckpointError> for Sam2Error {
    fn from(value: CheckpointError) -> Self {
        Self::Checkpoint(value)
    }
}

/// Geometry needed to map model-space prompts and logits back to the source image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sam2ImageTransform {
    /// Source width.
    pub source_width: u32,
    /// Source height.
    pub source_height: u32,
    /// Width occupied in the 1024-square model canvas.
    pub resized_width: usize,
    /// Height occupied in the 1024-square model canvas.
    pub resized_height: usize,
    /// Isotropic source-to-model scale.
    pub scale: f32,
}

/// Cached Hiera/FPN image representation. It is independent of all prompts.
#[derive(Clone, Debug)]
pub struct Sam2ImageEmbedding {
    transform: Sam2ImageTransform,
    fpn: [FeatureMap; 3],
}

impl Sam2ImageEmbedding {
    /// Returns the preprocessing transform associated with this cache.
    pub fn transform(&self) -> Sam2ImageTransform {
        self.transform
    }
}

/// One of the three multimask decoder candidates.
#[derive(Clone, Debug, PartialEq)]
pub struct Sam2MaskCandidate {
    /// Row-major 256 by 256 model-space logits.
    pub logits: Vec<f32>,
    /// Decoder-predicted mask IoU in `[0, 1]`.
    pub iou: f32,
}

/// Loaded SAM2.1 Hiera-T image encoder and point decoder.
pub struct Sam2HieraTiny {
    checkpoint: Checkpoint,
    #[cfg(feature = "gpu")]
    gpu: std::cell::RefCell<Option<super::sam2_gpu::Sam2Gpu>>,
}

#[derive(Clone, Debug)]
struct Grid {
    h: usize,
    w: usize,
    c: usize,
    data: Vec<f32>,
}

#[derive(Clone, Debug)]
struct FeatureMap {
    h: usize,
    w: usize,
    data: Vec<f32>,
}

impl Grid {
    fn zeros(h: usize, w: usize, c: usize) -> Result<Self, Sam2Error> {
        let n = h
            .checked_mul(w)
            .and_then(|n| n.checked_mul(c))
            .ok_or(Sam2Error::InvalidShape("grid size overflow"))?;
        Ok(Self {
            h,
            w,
            c,
            data: vec![0.0; n],
        })
    }
    fn pixel(&self, y: usize, x: usize) -> &[f32] {
        let start = (y * self.w + x) * self.c;
        &self.data[start..start + self.c]
    }
}

impl Sam2HieraTiny {
    /// Opens a single-file or sharded checkpoint directory and validates every tensor used by this
    /// architecture before inference begins.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Sam2Error> {
        let checkpoint = Checkpoint::open(path)?;
        validate_checkpoint(&checkpoint)?;
        Ok(Self {
            checkpoint,
            #[cfg(feature = "gpu")]
            gpu: std::cell::RefCell::new(None),
        })
    }

    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor, Sam2Error> {
        tensor(&self.checkpoint, name, shape)
    }

    /// Routes dense transformer and 1x1 convolution projections through the sovereign Vulkan
    /// runtime. Other operations retain their exact CPU implementation.
    #[cfg(feature = "gpu")]
    pub fn enable_gpu(&mut self) -> Result<String, Sam2Error> {
        let backend = super::sam2_gpu::Sam2Gpu::new().map_err(Sam2Error::Gpu)?;
        let name = backend.device_name().to_owned();
        *self.gpu.get_mut() = Some(backend);
        Ok(name)
    }

    fn linear(
        &self,
        x: &[f32],
        n: usize,
        k: usize,
        w: &[f32],
        b: &[f32],
        out: usize,
    ) -> Result<Vec<f32>, Sam2Error> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu.borrow_mut().as_mut() {
            return gpu.linear(x, n, k, w, b, out).map_err(Sam2Error::Gpu);
        }
        linear(x, n, k, w, b, out)
    }

    /// Preprocesses and encodes an image once. The returned cache can be passed to any number of
    /// [`Self::decode_candidates`] or [`Self::decode_best`] calls.
    pub fn encode_image(&self, image: ImageView<'_>) -> Result<Sam2ImageEmbedding, Sam2Error> {
        let (pixels, transform) = preprocess(image)?;
        let fpn = self.encode_pixels(&pixels)?;
        Ok(Sam2ImageEmbedding { transform, fpn })
    }

    /// Decodes one or more jointly interpreted foreground/background points and preserves all three
    /// SAM multimask candidates. Points use source-image pixel coordinates.
    pub fn decode_candidates(
        &self,
        embedding: &Sam2ImageEmbedding,
        points: &[PointPrompt],
    ) -> Result<[Sam2MaskCandidate; 3], Sam2Error> {
        validate_points(points, embedding.transform)?;
        self.decode(&embedding.fpn, embedding.transform, points)
    }

    /// Explicitly selects the highest predicted-IoU candidate.
    pub fn decode_best(
        &self,
        embedding: &Sam2ImageEmbedding,
        points: &[PointPrompt],
    ) -> Result<Sam2MaskCandidate, Sam2Error> {
        let candidates = self.decode_candidates(embedding, points)?;
        Ok(select_best(&candidates).clone())
    }

    /// Converts all three candidates to source-resolution model-neutral observations.
    pub fn candidates_to_observations(
        &self,
        embedding: &Sam2ImageEmbedding,
        candidates: &[Sam2MaskCandidate; 3],
    ) -> Result<Vec<Observation>, Sam2Error> {
        candidates
            .iter()
            .enumerate()
            .map(|(index, candidate)| candidate_observation(candidate, index, embedding.transform))
            .collect()
    }

    fn encode_pixels(&self, pixels: &[f32]) -> Result<[FeatureMap; 3], Sam2Error> {
        if pixels.len() != 3 * SIZE * SIZE {
            return Err(Sam2Error::InvalidShape(
                "encoder input must be [3,1024,1024]",
            ));
        }
        let pw = self.tensor(
            "vision_encoder.backbone.patch_embed.projection.weight",
            &[96, 3, 7, 7],
        )?;
        let pb = self.tensor("vision_encoder.backbone.patch_embed.projection.bias", &[96])?;
        let (chw, h, w) = conv2d(pixels, 3, SIZE, SIZE, &pw.values, &pb.values, 96, 7, 4, 3)?;
        let mut grid = Grid::zeros(h, w, 96)?;
        for y in 0..h {
            for x in 0..w {
                for c in 0..96 {
                    grid.data[(y * w + x) * 96 + c] = chw[(c * h + y) * w + x];
                }
            }
        }
        let base = self.tensor("vision_encoder.backbone.pos_embed", &[1, 96, 7, 7])?;
        let local = self.tensor("vision_encoder.backbone.pos_embed_window", &[1, 96, 8, 8])?;
        let pos = bicubic_resize(&base.values, 96, 7, 7, h, w)?;
        for y in 0..h {
            for x in 0..w {
                for c in 0..96 {
                    grid.data[(y * w + x) * 96 + c] +=
                        pos[(c * h + y) * w + x] + local.values[(c * 8 + y % 8) * 8 + x % 8];
                }
            }
        }

        let mut stage_outputs = Vec::with_capacity(4);
        let mut block = 0;
        for (stage, &count) in STAGES.iter().enumerate() {
            for in_stage in 0..count {
                grid = self.hiera_block(&grid, block, stage, in_stage)?;
                block += 1;
            }
            stage_outputs.push(grid.clone());
        }
        self.fpn(&stage_outputs)
    }

    fn hiera_block(
        &self,
        input: &Grid,
        block: usize,
        stage: usize,
        in_stage: usize,
    ) -> Result<Grid, Sam2Error> {
        let p = format!("vision_encoder.backbone.blocks.{block}");
        let cin = if stage > 0 && in_stage == 0 {
            DIMS[stage - 1]
        } else {
            DIMS[stage]
        };
        let cout = DIMS[stage];
        let qpool = stage > 0 && in_stage == 0;
        if input.c != cin {
            return Err(Sam2Error::InvalidShape("Hiera stage channel mismatch"));
        }
        let nw = self.tensor(&format!("{p}.layer_norm1.weight"), &[cin])?;
        let nb = self.tensor(&format!("{p}.layer_norm1.bias"), &[cin])?;
        let normalized = Grid {
            h: input.h,
            w: input.w,
            c: cin,
            data: layer_norm(&input.data, input.h * input.w, cin, &nw.values, &nb.values)?,
        };
        let residual = if cin != cout {
            let w = self.tensor(&format!("{p}.proj.weight"), &[cout, cin])?;
            let b = self.tensor(&format!("{p}.proj.bias"), &[cout])?;
            let projected = Grid {
                h: input.h,
                w: input.w,
                c: cout,
                data: self.linear(
                    &normalized.data,
                    input.h * input.w,
                    cin,
                    &w.values,
                    &b.values,
                    cout,
                )?,
            };
            if qpool {
                max_pool(&projected)?
            } else {
                projected
            }
        } else {
            input.clone()
        };
        let mut ws = if qpool {
            WINDOWS[stage - 1]
        } else {
            WINDOWS[stage]
        };
        if GLOBAL_BLOCKS.contains(&block) {
            ws = 0;
        }
        let attention = if ws == 0 {
            self.hiera_attention(&normalized, &p, cout, HEADS[stage], qpool)?
        } else {
            let (windows, across) = window_partition(&normalized, ws)?;
            let mut output = Vec::with_capacity(windows.len());
            for window in &windows {
                output.push(self.hiera_attention(window, &p, cout, HEADS[stage], qpool)?);
            }
            window_unpartition(
                &output,
                if qpool { ws / 2 } else { ws },
                across,
                residual.h,
                residual.w,
                cout,
            )?
        };
        if attention.data.len() != residual.data.len() {
            return Err(Sam2Error::InvalidShape("attention/residual mismatch"));
        }
        let mut hidden = residual;
        for (a, b) in hidden.data.iter_mut().zip(attention.data) {
            *a += b;
        }
        let nw = self.tensor(&format!("{p}.layer_norm2.weight"), &[cout])?;
        let nb = self.tensor(&format!("{p}.layer_norm2.bias"), &[cout])?;
        let n = hidden.h * hidden.w;
        let normalized = layer_norm(&hidden.data, n, cout, &nw.values, &nb.values)?;
        let iw = self.tensor(&format!("{p}.mlp.proj_in.weight"), &[cout * 4, cout])?;
        let ib = self.tensor(&format!("{p}.mlp.proj_in.bias"), &[cout * 4])?;
        let mut middle = self.linear(&normalized, n, cout, &iw.values, &ib.values, cout * 4)?;
        apply_gelu(&mut middle);
        let ow = self.tensor(&format!("{p}.mlp.proj_out.weight"), &[cout, cout * 4])?;
        let ob = self.tensor(&format!("{p}.mlp.proj_out.bias"), &[cout])?;
        let mlp = self.linear(&middle, n, cout * 4, &ow.values, &ob.values, cout)?;
        for (a, b) in hidden.data.iter_mut().zip(mlp) {
            *a += b;
        }
        Ok(hidden)
    }

    fn hiera_attention(
        &self,
        input: &Grid,
        p: &str,
        dim: usize,
        heads: usize,
        qpool: bool,
    ) -> Result<Grid, Sam2Error> {
        let n = input.h * input.w;
        let w = self.tensor(&format!("{p}.attn.qkv.weight"), &[3 * dim, input.c])?;
        let b = self.tensor(&format!("{p}.attn.qkv.bias"), &[3 * dim])?;
        let qkv = self.linear(&input.data, n, input.c, &w.values, &b.values, 3 * dim)?;
        let mut q = vec![0.0; n * dim];
        let mut k = vec![0.0; n * dim];
        let mut v = vec![0.0; n * dim];
        for t in 0..n {
            let src = t * 3 * dim;
            let dst = t * dim;
            q[dst..dst + dim].copy_from_slice(&qkv[src..src + dim]);
            k[dst..dst + dim].copy_from_slice(&qkv[src + dim..src + 2 * dim]);
            v[dst..dst + dim].copy_from_slice(&qkv[src + 2 * dim..src + 3 * dim]);
        }
        let query = if qpool {
            max_pool(&Grid {
                h: input.h,
                w: input.w,
                c: dim,
                data: q,
            })?
        } else {
            Grid {
                h: input.h,
                w: input.w,
                c: dim,
                data: q,
            }
        };
        let nq = query.h * query.w;
        let attended = attention_core(&query.data, nq, &k, &v, n, dim, heads)?;
        let w = self.tensor(&format!("{p}.attn.proj.weight"), &[dim, dim])?;
        let b = self.tensor(&format!("{p}.attn.proj.bias"), &[dim])?;
        Ok(Grid {
            h: query.h,
            w: query.w,
            c: dim,
            data: self.linear(&attended, nq, dim, &w.values, &b.values, dim)?,
        })
    }

    fn fpn(&self, stages: &[Grid]) -> Result<[FeatureMap; 3], Sam2Error> {
        if stages.len() != 4 {
            return Err(Sam2Error::InvalidShape("FPN requires four stages"));
        }
        let channels = [768, 384, 192, 96];
        let mut maps = Vec::with_capacity(4);
        let mut previous: Option<FeatureMap> = None;
        for i in (0..4).rev() {
            let grid = &stages[i];
            let ci = 3 - i;
            let cin = channels[ci];
            let w = self.tensor(
                &format!("vision_encoder.neck.convs.{ci}.weight"),
                &[256, cin, 1, 1],
            )?;
            let b = self.tensor(&format!("vision_encoder.neck.convs.{ci}.bias"), &[256])?;
            let projected =
                self.linear(&grid.data, grid.h * grid.w, cin, &w.values, &b.values, 256)?;
            let mut data = vec![0.0; projected.len()];
            for pos in 0..grid.h * grid.w {
                for c in 0..256 {
                    data[c * grid.h * grid.w + pos] = projected[pos * 256 + c];
                }
            }
            if (i == 2 || i == 3) && previous.is_some() {
                let p = previous
                    .as_ref()
                    .ok_or(Sam2Error::InvalidShape("missing FPN parent"))?;
                for c in 0..256 {
                    for y in 0..grid.h {
                        for x in 0..grid.w {
                            data[(c * grid.h + y) * grid.w + x] +=
                                p.data[(c * p.h + y / 2) * p.w + x / 2];
                        }
                    }
                }
            }
            let map = FeatureMap {
                h: grid.h,
                w: grid.w,
                data,
            };
            previous = Some(map.clone());
            maps.push(map);
        }
        maps.reverse();
        Ok([maps.remove(0), maps.remove(0), maps.remove(0)])
    }

    fn decode(
        &self,
        fpn: &[FeatureMap; 3],
        transform: Sam2ImageTransform,
        points: &[PointPrompt],
    ) -> Result<[Sam2MaskCandidate; 3], Sam2Error> {
        if [
            (fpn[0].h, fpn[0].w),
            (fpn[1].h, fpn[1].w),
            (fpn[2].h, fpn[2].w),
        ] != [(256, 256), (128, 128), (64, 64)]
        {
            return Err(Sam2Error::InvalidShape("decoder FPN sizes"));
        }
        let sparse = self.prompt_sparse(points, transform)?;
        let no_memory = self.tensor("no_memory_embedding", &[1, 1, 256])?;
        let no_mask = self.tensor("prompt_encoder.no_mask_embed.weight", &[1, 256])?;
        let image_map = &fpn[2];
        let nimg = image_map.h * image_map.w;
        let mut keys = vec![0.0; nimg * HID];
        for y in 0..image_map.h {
            for x in 0..image_map.w {
                let p = y * image_map.w + x;
                for c in 0..HID {
                    keys[p * HID + c] = image_map.data[(c * image_map.h + y) * image_map.w + x]
                        + no_memory.values[c]
                        + no_mask.values[c];
                }
            }
        }
        let image_pe = self.image_pe(64, 64)?;
        let obj = self.tensor("mask_decoder.obj_score_token.weight", &[1, 256])?;
        let iou = self.tensor("mask_decoder.iou_token.weight", &[1, 256])?;
        let masks = self.tensor("mask_decoder.mask_tokens.weight", &[4, 256])?;
        let nt = 6 + points.len() + 1;
        let mut queries = vec![0.0; nt * HID];
        queries[..HID].copy_from_slice(&obj.values);
        queries[HID..2 * HID].copy_from_slice(&iou.values);
        queries[2 * HID..6 * HID].copy_from_slice(&masks.values);
        queries[6 * HID..].copy_from_slice(&sparse);
        let query_pe = queries.clone();
        for layer in 0..2 {
            self.two_way_block(
                layer,
                &mut queries,
                &mut keys,
                &query_pe,
                &image_pe,
                layer == 0,
            )?;
        }
        let q: Vec<f32> = queries.iter().zip(&query_pe).map(|(a, b)| a + b).collect();
        let k: Vec<f32> = keys.iter().zip(&image_pe).map(|(a, b)| a + b).collect();
        let add = self.decoder_attention(
            "mask_decoder.transformer.final_attn_token_to_image",
            &q,
            nt,
            &k,
            nimg,
            &keys,
            128,
        )?;
        for (a, b) in queries.iter_mut().zip(add) {
            *a += b;
        }
        let nw = self.tensor(
            "mask_decoder.transformer.layer_norm_final_attn.weight",
            &[256],
        )?;
        let nb = self.tensor(
            "mask_decoder.transformer.layer_norm_final_attn.bias",
            &[256],
        )?;
        queries = layer_norm(&queries, nt, HID, &nw.values, &nb.values)?;

        let mut image_cf = vec![0.0; HID * nimg];
        for p in 0..nimg {
            for c in 0..HID {
                image_cf[c * nimg + p] = keys[p * HID + c];
            }
        }
        let feat1 = self.conv1x1(&fpn[1], "mask_decoder.conv_s1", 64)?;
        let feat0 = self.conv1x1(&fpn[0], "mask_decoder.conv_s0", 32)?;
        let mut up1 =
            self.conv_transpose(&image_cf, 256, 64, 64, "mask_decoder.upscale_conv1", 64)?;
        for (a, b) in up1.iter_mut().zip(feat1) {
            *a += b;
        }
        up1 = self.layer_norm_cf(&up1, 64, 128, 128, "mask_decoder.upscale_layer_norm")?;
        apply_gelu(&mut up1);
        let mut up2 = self.conv_transpose(&up1, 64, 128, 128, "mask_decoder.upscale_conv2", 32)?;
        for (a, b) in up2.iter_mut().zip(feat0) {
            *a += b;
        }
        apply_gelu(&mut up2);

        let mut all_masks = Vec::with_capacity(4);
        for m in 0..4 {
            let hyper = self.mlp3(
                &queries[(2 + m) * HID..(3 + m) * HID],
                &format!("mask_decoder.output_hypernetworks_mlps.{m}"),
                HID,
                32,
            )?;
            let mut logits = vec![0.0; 256 * 256];
            for p in 0..256 * 256 {
                for c in 0..32 {
                    logits[p] += hyper[c] * up2[c * 256 * 256 + p];
                }
            }
            all_masks.push(logits);
        }
        let mut scores = self.mlp3(
            &queries[HID..2 * HID],
            "mask_decoder.iou_prediction_head",
            HID,
            4,
        )?;
        scores
            .iter_mut()
            .for_each(|v| *v = 1.0 / (1.0 + (-*v).exp()));
        Ok([
            Sam2MaskCandidate {
                logits: all_masks.remove(1),
                iou: scores[1],
            },
            Sam2MaskCandidate {
                logits: all_masks.remove(1),
                iou: scores[2],
            },
            Sam2MaskCandidate {
                logits: all_masks.remove(1),
                iou: scores[3],
            },
        ])
    }

    fn prompt_sparse(
        &self,
        points: &[PointPrompt],
        transform: Sam2ImageTransform,
    ) -> Result<Vec<f32>, Sam2Error> {
        let pe = self.tensor(
            "prompt_encoder.shared_embedding.positional_embedding",
            &[2, 128],
        )?;
        let point = self.tensor("prompt_encoder.point_embed.weight", &[4, 256])?;
        let padding = self.tensor("prompt_encoder.not_a_point_embed.weight", &[1, 256])?;
        let mut coords = vec![0.0; points.len() * 2];
        for (i, p) in points.iter().enumerate() {
            let scale_x = transform.resized_width as f32 / transform.source_width as f32;
            let scale_y = transform.resized_height as f32 / transform.source_height as f32;
            coords[2 * i] = ((p.x * scale_x + 0.5) / SIZE as f32) * 2.0 - 1.0;
            coords[2 * i + 1] = ((p.y * scale_y + 0.5) / SIZE as f32) * 2.0 - 1.0;
        }
        let encoded = fourier(&coords, points.len(), &pe.values)?;
        let mut out = vec![0.0; (points.len() + 1) * HID];
        for (i, p) in points.iter().enumerate() {
            let label = usize::from(p.foreground);
            for c in 0..HID {
                out[i * HID + c] = encoded[i * HID + c] + point.values[label * HID + c];
            }
        }
        out[points.len() * HID..].copy_from_slice(&padding.values);
        Ok(out)
    }

    fn image_pe(&self, h: usize, w: usize) -> Result<Vec<f32>, Sam2Error> {
        let pe = self.tensor("shared_image_embedding.positional_embedding", &[2, 128])?;
        let mut xy = vec![0.0; h * w * 2];
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                xy[2 * p] = ((x as f32 + 0.5) / w as f32) * 2.0 - 1.0;
                xy[2 * p + 1] = ((y as f32 + 0.5) / h as f32) * 2.0 - 1.0;
            }
        }
        fourier(&xy, h * w, &pe.values)
    }

    #[allow(clippy::too_many_arguments)]
    fn decoder_attention(
        &self,
        p: &str,
        qin: &[f32],
        nq: usize,
        kin: &[f32],
        nk: usize,
        vin: &[f32],
        internal: usize,
    ) -> Result<Vec<f32>, Sam2Error> {
        let qw = self.tensor(&format!("{p}.q_proj.weight"), &[internal, HID])?;
        let qb = self.tensor(&format!("{p}.q_proj.bias"), &[internal])?;
        let kw = self.tensor(&format!("{p}.k_proj.weight"), &[internal, HID])?;
        let kb = self.tensor(&format!("{p}.k_proj.bias"), &[internal])?;
        let vw = self.tensor(&format!("{p}.v_proj.weight"), &[internal, HID])?;
        let vb = self.tensor(&format!("{p}.v_proj.bias"), &[internal])?;
        let q = self.linear(qin, nq, HID, &qw.values, &qb.values, internal)?;
        let k = self.linear(kin, nk, HID, &kw.values, &kb.values, internal)?;
        let v = self.linear(vin, nk, HID, &vw.values, &vb.values, internal)?;
        let core = attention_core(&q, nq, &k, &v, nk, internal, 8)?;
        let ow = self.tensor(&format!("{p}.o_proj.weight"), &[HID, internal])?;
        let ob = self.tensor(&format!("{p}.o_proj.bias"), &[HID])?;
        self.linear(&core, nq, internal, &ow.values, &ob.values, HID)
    }

    fn two_way_block(
        &self,
        layer: usize,
        queries: &mut Vec<f32>,
        keys: &mut Vec<f32>,
        qpe: &[f32],
        kpe: &[f32],
        skip: bool,
    ) -> Result<(), Sam2Error> {
        let p = format!("mask_decoder.transformer.layers.{layer}");
        let nt = queries.len() / HID;
        let nk = keys.len() / HID;
        if skip {
            *queries = self.decoder_attention(
                &format!("{p}.self_attn"),
                queries,
                nt,
                queries,
                nt,
                queries,
                HID,
            )?;
        }
        if !skip {
            let qp: Vec<f32> = queries.iter().zip(qpe).map(|(a, b)| a + b).collect();
            let a =
                self.decoder_attention(&format!("{p}.self_attn"), &qp, nt, &qp, nt, queries, HID)?;
            for (i, v) in queries.iter_mut().zip(a) {
                *i += v;
            }
        }
        *queries = self.named_norm(queries, nt, &format!("{p}.layer_norm1"))?;
        let qp: Vec<f32> = queries.iter().zip(qpe).map(|(a, b)| a + b).collect();
        let kp: Vec<f32> = keys.iter().zip(kpe).map(|(a, b)| a + b).collect();
        let a = self.decoder_attention(
            &format!("{p}.cross_attn_token_to_image"),
            &qp,
            nt,
            &kp,
            nk,
            keys,
            128,
        )?;
        for (i, v) in queries.iter_mut().zip(a) {
            *i += v;
        }
        *queries = self.named_norm(queries, nt, &format!("{p}.layer_norm2"))?;
        let iw = self.tensor(&format!("{p}.mlp.proj_in.weight"), &[2048, HID])?;
        let ib = self.tensor(&format!("{p}.mlp.proj_in.bias"), &[2048])?;
        let mut mid = self.linear(queries, nt, HID, &iw.values, &ib.values, 2048)?;
        mid.iter_mut().for_each(|v| *v = v.max(0.0));
        let ow = self.tensor(&format!("{p}.mlp.proj_out.weight"), &[HID, 2048])?;
        let ob = self.tensor(&format!("{p}.mlp.proj_out.bias"), &[HID])?;
        let a = self.linear(&mid, nt, 2048, &ow.values, &ob.values, HID)?;
        for (i, v) in queries.iter_mut().zip(a) {
            *i += v;
        }
        *queries = self.named_norm(queries, nt, &format!("{p}.layer_norm3"))?;
        let qp: Vec<f32> = queries.iter().zip(qpe).map(|(a, b)| a + b).collect();
        let kp: Vec<f32> = keys.iter().zip(kpe).map(|(a, b)| a + b).collect();
        let a = self.decoder_attention(
            &format!("{p}.cross_attn_image_to_token"),
            &kp,
            nk,
            &qp,
            nt,
            queries,
            128,
        )?;
        for (i, v) in keys.iter_mut().zip(a) {
            *i += v;
        }
        *keys = self.named_norm(keys, nk, &format!("{p}.layer_norm4"))?;
        Ok(())
    }

    fn named_norm(&self, x: &[f32], n: usize, p: &str) -> Result<Vec<f32>, Sam2Error> {
        let w = self.tensor(&format!("{p}.weight"), &[HID])?;
        let b = self.tensor(&format!("{p}.bias"), &[HID])?;
        layer_norm(x, n, HID, &w.values, &b.values)
    }
    fn mlp3(&self, x: &[f32], p: &str, hidden: usize, out: usize) -> Result<Vec<f32>, Sam2Error> {
        let iw = self.tensor(&format!("{p}.proj_in.weight"), &[hidden, HID])?;
        let ib = self.tensor(&format!("{p}.proj_in.bias"), &[hidden])?;
        let mut h = self.linear(x, 1, HID, &iw.values, &ib.values, hidden)?;
        h.iter_mut().for_each(|v| *v = v.max(0.0));
        let mw = self.tensor(&format!("{p}.layers.0.weight"), &[hidden, hidden])?;
        let mb = self.tensor(&format!("{p}.layers.0.bias"), &[hidden])?;
        let mut m = self.linear(&h, 1, hidden, &mw.values, &mb.values, hidden)?;
        m.iter_mut().for_each(|v| *v = v.max(0.0));
        let ow = self.tensor(&format!("{p}.proj_out.weight"), &[out, hidden])?;
        let ob = self.tensor(&format!("{p}.proj_out.bias"), &[out])?;
        self.linear(&m, 1, hidden, &ow.values, &ob.values, out)
    }
    fn conv1x1(&self, input: &FeatureMap, p: &str, cout: usize) -> Result<Vec<f32>, Sam2Error> {
        if input.data.len() != HID * input.h * input.w {
            return Err(Sam2Error::InvalidShape("FPN channel count"));
        }
        let w = self.tensor(&format!("{p}.weight"), &[cout, HID, 1, 1])?;
        let b = self.tensor(&format!("{p}.bias"), &[cout])?;
        let positions = input.h * input.w;
        let mut rows = vec![0.0; positions * HID];
        for pos in 0..positions {
            for channel in 0..HID {
                rows[pos * HID + channel] = input.data[channel * positions + pos];
            }
        }
        let projected = self.linear(&rows, positions, HID, &w.values, &b.values, cout)?;
        let mut out = vec![0.0; cout * positions];
        for pos in 0..positions {
            for channel in 0..cout {
                out[channel * positions + pos] = projected[pos * cout + channel];
            }
        }
        Ok(out)
    }
    fn conv_transpose(
        &self,
        input: &[f32],
        cin: usize,
        h: usize,
        w: usize,
        p: &str,
        cout: usize,
    ) -> Result<Vec<f32>, Sam2Error> {
        if input.len() != cin * h * w {
            return Err(Sam2Error::InvalidShape("transposed convolution input"));
        }
        let wt = self.tensor(&format!("{p}.weight"), &[cin, cout, 2, 2])?;
        let b = self.tensor(&format!("{p}.bias"), &[cout])?;
        let (oh, ow) = (h * 2, w * 2);
        let mut out = vec![0.0; cout * oh * ow];
        for o in 0..cout {
            out[o * oh * ow..(o + 1) * oh * ow].fill(b.values[o]);
        }
        for y in 0..h {
            for x in 0..w {
                for i in 0..cin {
                    let v = input[(i * h + y) * w + x];
                    for ky in 0..2 {
                        for kx in 0..2 {
                            for o in 0..cout {
                                out[(o * oh + 2 * y + ky) * ow + 2 * x + kx] +=
                                    v * wt.values[((i * cout + o) * 2 + ky) * 2 + kx];
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
    fn layer_norm_cf(
        &self,
        input: &[f32],
        c: usize,
        h: usize,
        w: usize,
        p: &str,
    ) -> Result<Vec<f32>, Sam2Error> {
        if input.len() != c * h * w {
            return Err(Sam2Error::InvalidShape("channel-first layer norm input"));
        }
        let wt = self.tensor(&format!("{p}.weight"), &[c])?;
        let b = self.tensor(&format!("{p}.bias"), &[c])?;
        let mut out = vec![0.0; input.len()];
        for pos in 0..h * w {
            let mean = (0..c).map(|ch| input[ch * h * w + pos]).sum::<f32>() / c as f32;
            let var = (0..c)
                .map(|ch| {
                    let d = input[ch * h * w + pos] - mean;
                    d * d
                })
                .sum::<f32>()
                / c as f32;
            let inv = 1.0 / (var + EPS).sqrt();
            for ch in 0..c {
                out[ch * h * w + pos] =
                    (input[ch * h * w + pos] - mean) * inv * wt.values[ch] + b.values[ch];
            }
        }
        Ok(out)
    }
}

impl PromptedSegmenter for Sam2HieraTiny {
    type Error = Sam2Error;
    fn segment(&self, request: SegmentationRequest<'_>) -> Result<Vec<Observation>, Self::Error> {
        let points = point_prompts(request.prompts)?;
        let embedding = self.encode_image(request.image)?;
        let candidates = self.decode_candidates(&embedding, &points)?;
        self.candidates_to_observations(&embedding, &candidates)
    }
}

/// Applies the documented SAM2 preprocessing contract.
pub fn preprocess(image: ImageView<'_>) -> Result<(Vec<f32>, Sam2ImageTransform), Sam2Error> {
    image.validate().map_err(Sam2Error::InvalidImage)?;
    if !matches!(image.channels, 1 | 3 | 4) {
        return Err(Sam2Error::UnsupportedChannels(image.channels));
    }
    let sw = image.width as usize;
    let sh = image.height as usize;
    let scale = SIZE as f32 / (sw.max(sh) as f32);
    let rw = ((sw as f32 * scale).round() as usize).clamp(1, SIZE);
    let rh = ((sh as f32 * scale).round() as usize).clamp(1, SIZE);
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];
    let mut out = vec![0.0; 3 * SIZE * SIZE];
    for y in 0..rh {
        let sy = ((y as f32 + 0.5) * sh as f32 / rh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..rw {
            let sx = ((x as f32 + 0.5) * sw as f32 / rw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            for c in 0..3 {
                let sample = |xx, yy| -> f32 {
                    let ch = if image.channels == 1 { 0 } else { c };
                    image.data[yy * image.stride + xx * image.channels as usize + ch] as f32
                };
                let top = sample(x0, y0) * (1.0 - fx) + sample(x1, y0) * fx;
                let bottom = sample(x0, y1) * (1.0 - fx) + sample(x1, y1) * fx;
                out[(c * SIZE + y) * SIZE + x] =
                    ((top * (1.0 - fy) + bottom * fy) / 255.0 - mean[c]) / std[c];
            }
        }
    }
    Ok((
        out,
        Sam2ImageTransform {
            source_width: image.width,
            source_height: image.height,
            resized_width: rw,
            resized_height: rh,
            scale,
        },
    ))
}

fn validate_points(points: &[PointPrompt], t: Sam2ImageTransform) -> Result<(), Sam2Error> {
    if points.is_empty() {
        return Err(Sam2Error::EmptyPrompts);
    }
    for (i, p) in points.iter().enumerate() {
        if !p.x.is_finite()
            || !p.y.is_finite()
            || p.x < 0.0
            || p.y < 0.0
            || p.x >= t.source_width as f32
            || p.y >= t.source_height as f32
        {
            return Err(Sam2Error::InvalidPoint { index: i });
        }
    }
    Ok(())
}

fn point_prompts(prompts: &[Prompt]) -> Result<Vec<PointPrompt>, Sam2Error> {
    let mut points = Vec::with_capacity(prompts.len());
    for prompt in prompts {
        match prompt {
            Prompt::Point(point) => points.push(*point),
            Prompt::Box(_) => return Err(Sam2Error::UnsupportedPrompt("box")),
            Prompt::Mask(_) => return Err(Sam2Error::UnsupportedPrompt("mask")),
            Prompt::Text(_) => return Err(Sam2Error::UnsupportedPrompt("text")),
        }
    }
    if points.is_empty() {
        Err(Sam2Error::EmptyPrompts)
    } else {
        Ok(points)
    }
}
fn tensor(checkpoint: &Checkpoint, name: &str, expected: &[usize]) -> Result<Tensor, Sam2Error> {
    let info = checkpoint.info(name)?;
    if info.shape != expected {
        return Err(Sam2Error::TensorShape {
            name: name.into(),
            expected: expected.to_vec(),
            actual: info.shape.clone(),
        });
    }
    let value = checkpoint.tensor(name)?;
    if value.values.len() != expected.iter().product::<usize>() {
        return Err(Sam2Error::InvalidShape("tensor payload length"));
    }
    Ok(value)
}

fn validate_checkpoint(c: &Checkpoint) -> Result<(), Sam2Error> {
    let mut check = |name: &str, shape: &[usize]| -> Result<(), Sam2Error> {
        let info = c.info(name)?;
        if info.shape != shape {
            return Err(Sam2Error::TensorShape {
                name: name.into(),
                expected: shape.to_vec(),
                actual: info.shape.clone(),
            });
        }
        Ok(())
    };
    check(
        "vision_encoder.backbone.patch_embed.projection.weight",
        &[96, 3, 7, 7],
    )?;
    check("vision_encoder.backbone.patch_embed.projection.bias", &[96])?;
    check("vision_encoder.backbone.pos_embed", &[1, 96, 7, 7])?;
    check("vision_encoder.backbone.pos_embed_window", &[1, 96, 8, 8])?;
    let mut block = 0;
    for (stage, &count) in STAGES.iter().enumerate() {
        for local in 0..count {
            let p = format!("vision_encoder.backbone.blocks.{block}");
            let ci = if stage > 0 && local == 0 {
                DIMS[stage - 1]
            } else {
                DIMS[stage]
            };
            let co = DIMS[stage];
            check(&format!("{p}.layer_norm1.weight"), &[ci])?;
            check(&format!("{p}.layer_norm1.bias"), &[ci])?;
            check(&format!("{p}.attn.qkv.weight"), &[3 * co, ci])?;
            check(&format!("{p}.attn.qkv.bias"), &[3 * co])?;
            check(&format!("{p}.attn.proj.weight"), &[co, co])?;
            check(&format!("{p}.attn.proj.bias"), &[co])?;
            if ci != co {
                check(&format!("{p}.proj.weight"), &[co, ci])?;
                check(&format!("{p}.proj.bias"), &[co])?;
            }
            check(&format!("{p}.layer_norm2.weight"), &[co])?;
            check(&format!("{p}.layer_norm2.bias"), &[co])?;
            check(&format!("{p}.mlp.proj_in.weight"), &[4 * co, co])?;
            check(&format!("{p}.mlp.proj_in.bias"), &[4 * co])?;
            check(&format!("{p}.mlp.proj_out.weight"), &[co, 4 * co])?;
            check(&format!("{p}.mlp.proj_out.bias"), &[co])?;
            block += 1;
        }
    }
    for (i, &ci) in [768, 384, 192, 96].iter().enumerate() {
        check(
            &format!("vision_encoder.neck.convs.{i}.weight"),
            &[256, ci, 1, 1],
        )?;
        check(&format!("vision_encoder.neck.convs.{i}.bias"), &[256])?;
    }
    check(
        "prompt_encoder.shared_embedding.positional_embedding",
        &[2, 128],
    )?;
    check("prompt_encoder.point_embed.weight", &[4, 256])?;
    check("prompt_encoder.not_a_point_embed.weight", &[1, 256])?;
    check("prompt_encoder.no_mask_embed.weight", &[1, 256])?;
    check("shared_image_embedding.positional_embedding", &[2, 128])?;
    check("no_memory_embedding", &[1, 1, 256])?;
    check("mask_decoder.obj_score_token.weight", &[1, 256])?;
    check("mask_decoder.iou_token.weight", &[1, 256])?;
    check("mask_decoder.mask_tokens.weight", &[4, 256])?;
    for layer in 0..2 {
        let p = format!("mask_decoder.transformer.layers.{layer}");
        for (attn, internal) in [
            ("self_attn", 256),
            ("cross_attn_token_to_image", 128),
            ("cross_attn_image_to_token", 128),
        ] {
            for q in ["q_proj", "k_proj", "v_proj"] {
                check(&format!("{p}.{attn}.{q}.weight"), &[internal, 256])?;
                check(&format!("{p}.{attn}.{q}.bias"), &[internal])?;
            }
            check(&format!("{p}.{attn}.o_proj.weight"), &[256, internal])?;
            check(&format!("{p}.{attn}.o_proj.bias"), &[256])?;
        }
        for n in 1..=4 {
            check(&format!("{p}.layer_norm{n}.weight"), &[256])?;
            check(&format!("{p}.layer_norm{n}.bias"), &[256])?;
        }
        check(&format!("{p}.mlp.proj_in.weight"), &[2048, 256])?;
        check(&format!("{p}.mlp.proj_in.bias"), &[2048])?;
        check(&format!("{p}.mlp.proj_out.weight"), &[256, 2048])?;
        check(&format!("{p}.mlp.proj_out.bias"), &[256])?;
    }
    let p = "mask_decoder.transformer.final_attn_token_to_image";
    for q in ["q_proj", "k_proj", "v_proj"] {
        check(&format!("{p}.{q}.weight"), &[128, 256])?;
        check(&format!("{p}.{q}.bias"), &[128])?;
    }
    check(&format!("{p}.o_proj.weight"), &[256, 128])?;
    check(&format!("{p}.o_proj.bias"), &[256])?;
    check(
        "mask_decoder.transformer.layer_norm_final_attn.weight",
        &[256],
    )?;
    check(
        "mask_decoder.transformer.layer_norm_final_attn.bias",
        &[256],
    )?;
    for (p, ci, co) in [
        ("mask_decoder.conv_s0", 256, 32),
        ("mask_decoder.conv_s1", 256, 64),
    ] {
        check(&format!("{p}.weight"), &[co, ci, 1, 1])?;
        check(&format!("{p}.bias"), &[co])?;
    }
    for (p, ci, co) in [
        ("mask_decoder.upscale_conv1", 256, 64),
        ("mask_decoder.upscale_conv2", 64, 32),
    ] {
        check(&format!("{p}.weight"), &[ci, co, 2, 2])?;
        check(&format!("{p}.bias"), &[co])?;
    }
    check("mask_decoder.upscale_layer_norm.weight", &[64])?;
    check("mask_decoder.upscale_layer_norm.bias", &[64])?;
    for m in 0..4 {
        validate_mlp(
            &mut check,
            &format!("mask_decoder.output_hypernetworks_mlps.{m}"),
            256,
            32,
        )?;
    }
    validate_mlp(&mut check, "mask_decoder.iou_prediction_head", 256, 4)?;
    Ok(())
}
fn validate_mlp<F>(check: &mut F, p: &str, h: usize, o: usize) -> Result<(), Sam2Error>
where
    F: FnMut(&str, &[usize]) -> Result<(), Sam2Error>,
{
    check(&format!("{p}.proj_in.weight"), &[h, 256])?;
    check(&format!("{p}.proj_in.bias"), &[h])?;
    check(&format!("{p}.layers.0.weight"), &[h, h])?;
    check(&format!("{p}.layers.0.bias"), &[h])?;
    check(&format!("{p}.proj_out.weight"), &[o, h])?;
    check(&format!("{p}.proj_out.bias"), &[o])
}

fn par_range(len: usize, min_per_task: usize, f: impl Fn(usize, usize) + Sync) {
    let pool = Pool::global();
    let tasks = pool.width().min(len.div_ceil(min_per_task)).max(1);
    let per_task = len.div_ceil(tasks);
    pool.dispatch(tasks, |task| {
        let start = task * per_task;
        let end = ((task + 1) * per_task).min(len);
        if start < end {
            f(start, end);
        }
    });
}

fn linear(
    x: &[f32],
    n: usize,
    k: usize,
    w: &[f32],
    b: &[f32],
    out: usize,
) -> Result<Vec<f32>, Sam2Error> {
    if x.len() != n * k || w.len() != out * k || b.len() != out {
        return Err(Sam2Error::InvalidShape("linear"));
    }
    let mut y = vec![0.0; n * out];
    let output = SendPtr(y.as_mut_ptr());
    let run = |start: usize, end: usize| {
        for i in start..end {
            for o in 0..out {
                let mut s = b[o];
                for j in 0..k {
                    s += x[i * k + j] * w[o * k + j];
                }
                unsafe { *output.add(i * out + o) = s };
            }
        }
    };
    if n >= 256 {
        par_range(n, 32, run);
    } else {
        run(0, n);
    }
    Ok(y)
}
fn layer_norm(x: &[f32], n: usize, c: usize, w: &[f32], b: &[f32]) -> Result<Vec<f32>, Sam2Error> {
    if x.len() != n * c || w.len() != c || b.len() != c {
        return Err(Sam2Error::InvalidShape("layer norm"));
    }
    let mut y = vec![0.0; x.len()];
    let output = SendPtr(y.as_mut_ptr());
    let run = |start: usize, end: usize| {
        for i in start..end {
            let row = &x[i * c..(i + 1) * c];
            let mean = row.iter().sum::<f32>() / c as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / c as f32;
            let inv = 1.0 / (var + EPS).sqrt();
            for j in 0..c {
                unsafe { *output.add(i * c + j) = (row[j] - mean) * inv * w[j] + b[j] };
            }
        }
    };
    if n >= 256 {
        par_range(n, 64, run);
    } else {
        run(0, n);
    }
    Ok(y)
}
fn erf(x: f32) -> f32 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    s * (1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t
            + 0.254_829_6)
            * t
            * (-x * x).exp())
}
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * FRAC_1_SQRT_2))
}

fn apply_gelu(values: &mut [f32]) {
    let output = SendPtr(values.as_mut_ptr());
    let run = |start: usize, end: usize| {
        for index in start..end {
            let value = unsafe { *output.add(index) };
            unsafe { *output.add(index) = gelu(value) };
        }
    };
    if values.len() >= 16_384 {
        par_range(values.len(), 4096, run);
    } else {
        run(0, values.len());
    }
}
#[allow(clippy::too_many_arguments)]
fn conv2d(
    input: &[f32],
    cin: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    bias: &[f32],
    cout: usize,
    k: usize,
    stride: usize,
    pad: usize,
) -> Result<(Vec<f32>, usize, usize), Sam2Error> {
    if input.len() != cin * h * w || weight.len() != cout * cin * k * k || bias.len() != cout {
        return Err(Sam2Error::InvalidShape("convolution"));
    }
    let oh = (h + 2 * pad - k) / stride + 1;
    let ow = (w + 2 * pad - k) / stride + 1;
    let mut out = vec![0.0; cout * oh * ow];
    let output = SendPtr(out.as_mut_ptr());
    par_range(cout, 1, |start, end| {
        for o in start..end {
            for y in 0..oh {
                for x in 0..ow {
                    let mut s = bias[o];
                    for i in 0..cin {
                        for ky in 0..k {
                            let iy = y * stride + ky;
                            if iy < pad || iy - pad >= h {
                                continue;
                            }
                            for kx in 0..k {
                                let ix = x * stride + kx;
                                if ix >= pad && ix - pad < w {
                                    s += input[(i * h + iy - pad) * w + ix - pad]
                                        * weight[((o * cin + i) * k + ky) * k + kx];
                                }
                            }
                        }
                    }
                    unsafe { *output.add((o * oh + y) * ow + x) = s };
                }
            }
        }
    });
    Ok((out, oh, ow))
}
fn max_pool(g: &Grid) -> Result<Grid, Sam2Error> {
    if !g.h.is_multiple_of(2) || !g.w.is_multiple_of(2) {
        return Err(Sam2Error::InvalidShape("q-pool requires even grid"));
    }
    let mut o = Grid::zeros(g.h / 2, g.w / 2, g.c)?;
    for y in 0..o.h {
        for x in 0..o.w {
            for c in 0..g.c {
                let mut m = f32::NEG_INFINITY;
                for dy in 0..2 {
                    for dx in 0..2 {
                        m = m.max(g.pixel(2 * y + dy, 2 * x + dx)[c]);
                    }
                }
                o.data[(y * o.w + x) * o.c + c] = m;
            }
        }
    }
    Ok(o)
}
fn window_partition(g: &Grid, ws: usize) -> Result<(Vec<Grid>, usize), Sam2Error> {
    if ws == 0 {
        return Err(Sam2Error::InvalidShape("zero window"));
    }
    let nh = g.h.div_ceil(ws);
    let nw = g.w.div_ceil(ws);
    let mut out = Vec::with_capacity(nh * nw);
    for wy in 0..nh {
        for wx in 0..nw {
            let mut win = Grid::zeros(ws, ws, g.c)?;
            for y in 0..ws {
                for x in 0..ws {
                    let gy = wy * ws + y;
                    let gx = wx * ws + x;
                    if gy < g.h && gx < g.w {
                        let d = (y * ws + x) * g.c;
                        win.data[d..d + g.c].copy_from_slice(g.pixel(gy, gx));
                    }
                }
            }
            out.push(win);
        }
    }
    Ok((out, nw))
}
fn window_unpartition(
    windows: &[Grid],
    ws: usize,
    nw: usize,
    h: usize,
    w: usize,
    c: usize,
) -> Result<Grid, Sam2Error> {
    if nw == 0 || windows.iter().any(|g| g.h != ws || g.w != ws || g.c != c) {
        return Err(Sam2Error::InvalidShape("window unpartition"));
    }
    let mut out = Grid::zeros(h, w, c)?;
    for (i, win) in windows.iter().enumerate() {
        let wy = i / nw;
        let wx = i % nw;
        for y in 0..ws {
            for x in 0..ws {
                let gy = wy * ws + y;
                let gx = wx * ws + x;
                if gy < h && gx < w {
                    let d = (gy * w + gx) * c;
                    out.data[d..d + c].copy_from_slice(win.pixel(y, x));
                }
            }
        }
    }
    Ok(out)
}
fn attention_core(
    q: &[f32],
    nq: usize,
    k: &[f32],
    v: &[f32],
    nk: usize,
    dim: usize,
    heads: usize,
) -> Result<Vec<f32>, Sam2Error> {
    if heads == 0
        || !dim.is_multiple_of(heads)
        || q.len() != nq * dim
        || k.len() != nk * dim
        || v.len() != nk * dim
        || nk == 0
    {
        return Err(Sam2Error::InvalidShape("attention"));
    }
    let hd = dim / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0; nq * dim];
    let output = SendPtr(out.as_mut_ptr());
    let work = heads * nq;
    let run = |start: usize, end: usize| {
        let mut scores = vec![0.0; nk];
        for item in start..end {
            let h = item / nq;
            let i = item % nq;
            let off = h * hd;
            let mut mx = f32::NEG_INFINITY;
            for j in 0..nk {
                let mut dot = 0.0;
                for d in 0..hd {
                    dot += q[i * dim + off + d] * k[j * dim + off + d];
                }
                scores[j] = dot * scale;
                mx = mx.max(scores[j]);
            }
            let mut z = 0.0;
            for s in &mut scores {
                *s = (*s - mx).exp();
                z += *s;
            }
            for j in 0..nk {
                let a = scores[j] / z;
                for d in 0..hd {
                    unsafe {
                        *output.add(i * dim + off + d) += a * v[j * dim + off + d];
                    }
                }
            }
        }
    };
    if nq >= 256 {
        par_range(work, 8, run);
    } else {
        run(0, work);
    }
    Ok(out)
}
fn cubic(x: f32) -> f32 {
    let a = -0.75;
    let x = x.abs();
    if x <= 1.0 {
        (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0
    } else if x < 2.0 {
        a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a
    } else {
        0.0
    }
}
fn bicubic_resize(
    input: &[f32],
    c: usize,
    ih: usize,
    iw: usize,
    oh: usize,
    ow: usize,
) -> Result<Vec<f32>, Sam2Error> {
    if input.len() != c * ih * iw || ih == 0 || iw == 0 || oh == 0 || ow == 0 {
        return Err(Sam2Error::InvalidShape("bicubic resize"));
    }
    let mut out = vec![0.0; c * oh * ow];
    for ch in 0..c {
        for y in 0..oh {
            let sy = (y as f32 + 0.5) * ih as f32 / oh as f32 - 0.5;
            let iy = sy.floor() as isize;
            for x in 0..ow {
                let sx = (x as f32 + 0.5) * iw as f32 / ow as f32 - 0.5;
                let ix = sx.floor() as isize;
                let mut sum = 0.0;
                for dy in -1..=2 {
                    let yy = (iy + dy).clamp(0, ih as isize - 1) as usize;
                    let wy = cubic(sy - (iy + dy) as f32);
                    for dx in -1..=2 {
                        let xx = (ix + dx).clamp(0, iw as isize - 1) as usize;
                        sum += input[(ch * ih + yy) * iw + xx] * wy * cubic(sx - (ix + dx) as f32);
                    }
                }
                out[(ch * oh + y) * ow + x] = sum;
            }
        }
    }
    Ok(out)
}
fn fourier(coords: &[f32], n: usize, pe: &[f32]) -> Result<Vec<f32>, Sam2Error> {
    if coords.len() != 2 * n || pe.len() != 256 {
        return Err(Sam2Error::InvalidShape("Fourier prompt encoding"));
    }
    let mut out = vec![0.0; n * HID];
    for i in 0..n {
        for j in 0..128 {
            let a = (coords[2 * i] * pe[j] + coords[2 * i + 1] * pe[128 + j]) * 2.0 * PI;
            out[i * HID + j] = a.sin();
            out[i * HID + 128 + j] = a.cos();
        }
    }
    Ok(out)
}
fn select_best(c: &[Sam2MaskCandidate; 3]) -> &Sam2MaskCandidate {
    let mut best = 0;
    for i in 1..3 {
        if c[i].iou.total_cmp(&c[best].iou).is_gt() {
            best = i;
        }
    }
    &c[best]
}
fn candidate_observation(
    candidate: &Sam2MaskCandidate,
    index: usize,
    t: Sam2ImageTransform,
) -> Result<Observation, Sam2Error> {
    if candidate.logits.len() != 256 * 256 {
        return Err(Sam2Error::InvalidShape("candidate logits"));
    }
    let canvas = resize_logits(&candidate.logits, 256, 256, 256, 256, SIZE, SIZE)?;
    let cropped = resize_logits(
        &canvas,
        SIZE,
        SIZE,
        t.resized_width,
        t.resized_height,
        t.source_width as usize,
        t.source_height as usize,
    )?;
    let values = cropped.into_iter().map(|v| u8::from(v > 0.0)).collect();
    let mut observation = Observation::new(Geometry::Mask(Mask {
        x: 0,
        y: 0,
        width: t.source_width,
        height: t.source_height,
        data: MaskData::Dense {
            stride: t.source_width,
            values,
        },
    }));
    observation.score = Some(candidate.iou);
    observation.class_label = Some("sam2_mask".into());
    observation.attributes.push((
        "predicted_iou".into(),
        AttributeValue::Float(candidate.iou as f64),
    ));
    observation.attributes.push((
        "candidate_index".into(),
        AttributeValue::Integer(index as i64),
    ));
    Ok(observation)
}
fn resize_logits(
    input: &[f32],
    iw: usize,
    ih: usize,
    cw: usize,
    ch: usize,
    ow: usize,
    oh: usize,
) -> Result<Vec<f32>, Sam2Error> {
    if input.len() != iw * ih || cw == 0 || ch == 0 || cw > iw || ch > ih || ow == 0 || oh == 0 {
        return Err(Sam2Error::InvalidShape("logit resize"));
    }
    let mut out = vec![0.0; ow * oh];
    for y in 0..oh {
        let sy = ((y as f32 + 0.5) * ch as f32 / oh as f32 - 0.5).clamp(0.0, (ch - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(ch - 1);
        let fy = sy - y0 as f32;
        for x in 0..ow {
            let sx = ((x as f32 + 0.5) * cw as f32 / ow as f32 - 0.5).clamp(0.0, (cw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(cw - 1);
            let fx = sx - x0 as f32;
            let a = input[y0 * iw + x0] * (1.0 - fx) + input[y0 * iw + x1] * fx;
            let b = input[y1 * iw + x0] * (1.0 - fx) + input[y1 * iw + x1] * fx;
            out[y * ow + x] = a * (1.0 - fy) + b * fy;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preprocessing_resizes_pads_normalizes_and_ignores_alpha() {
        let rgb = [255, 0, 0, 0, 255, 0];
        let rgba = [255, 0, 0, 7, 0, 255, 0, 9];
        let a = preprocess(ImageView::new(2, 1, 3, 6, &rgb).unwrap()).unwrap();
        let b = preprocess(ImageView::new(2, 1, 4, 8, &rgba).unwrap()).unwrap();
        assert_eq!(a.1.resized_width, 1024);
        assert_eq!(a.1.resized_height, 512);
        assert_eq!(a.0, b.0);
        assert!((a.0[0] - (1.0 - 0.485) / 0.229).abs() < 1e-5);
        assert_eq!(a.0[700 * 1024], 0.0);
    }
    #[test]
    fn windows_round_trip_padded_grid() {
        let g = Grid {
            h: 3,
            w: 5,
            c: 2,
            data: (0..30).map(|v| v as f32).collect(),
        };
        let (w, nw) = window_partition(&g, 4).unwrap();
        let r = window_unpartition(&w, 4, nw, 3, 5, 2).unwrap();
        assert_eq!(r.data, g.data);
    }
    #[test]
    fn positional_interpolation_preserves_constant_planes() {
        let mut x = vec![0.0; 2 * 3 * 3];
        x[..9].fill(2.0);
        x[9..].fill(-3.0);
        let y = bicubic_resize(&x, 2, 3, 3, 7, 5).unwrap();
        assert!(y[..35].iter().all(|v| (*v - 2.0).abs() < 1e-5));
        assert!(y[35..].iter().all(|v| (*v + 3.0).abs() < 1e-5));
    }
    #[test]
    fn source_prompt_coordinates_apply_resize_and_half_pixel() {
        let t = Sam2ImageTransform {
            source_width: 200,
            source_height: 100,
            resized_width: 1024,
            resized_height: 512,
            scale: 5.12,
        };
        let p = PointPrompt {
            x: 100.0,
            y: 50.0,
            foreground: true,
        };
        validate_points(&[p], t).unwrap();
        let x = ((p.x * t.scale + 0.5) / 1024.0) * 2.0 - 1.0;
        assert!((x - 0.0009765625).abs() < 1e-6);
        assert!(matches!(
            validate_points(&[PointPrompt { x: 200.0, ..p }], t),
            Err(Sam2Error::InvalidPoint { .. })
        ));
    }
    #[test]
    fn synthetic_candidates_select_explicit_best_and_convert_all() {
        let t = Sam2ImageTransform {
            source_width: 2,
            source_height: 1,
            resized_width: 1024,
            resized_height: 512,
            scale: 512.0,
        };
        let c = [
            Sam2MaskCandidate {
                logits: vec![-1.0; 65536],
                iou: 0.1,
            },
            Sam2MaskCandidate {
                logits: vec![1.0; 65536],
                iou: 0.9,
            },
            Sam2MaskCandidate {
                logits: vec![0.0; 65536],
                iou: 0.2,
            },
        ];
        assert_eq!(select_best(&c).iou, 0.9);
        for (i, v) in c.iter().enumerate() {
            let o = candidate_observation(v, i, t).unwrap();
            assert_eq!(o.score, Some(v.iou));
        }
    }
    #[test]
    fn unsupported_prompts_are_typed_before_inference() {
        let mask = Mask {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
            data: MaskData::Dense {
                stride: 1,
                values: vec![1],
            },
        };
        assert!(matches!(
            point_prompts(&[Prompt::Box(super::super::geometry::Rect::new(0, 0, 1, 1))]),
            Err(Sam2Error::UnsupportedPrompt("box"))
        ));
        assert!(matches!(
            point_prompts(&[Prompt::Mask(mask)]),
            Err(Sam2Error::UnsupportedPrompt("mask"))
        ));
        assert!(matches!(
            point_prompts(&[Prompt::Text("x".into())]),
            Err(Sam2Error::UnsupportedPrompt("text"))
        ));
        assert!(matches!(point_prompts(&[]), Err(Sam2Error::EmptyPrompts)));
    }
    #[test]
    fn malformed_helper_shapes_return_errors() {
        assert!(linear(&[1.0], 2, 1, &[1.0], &[0.0], 1).is_err());
        assert!(window_unpartition(&[], 4, 0, 1, 1, 1).is_err());
        assert!(resize_logits(&[], 256, 256, 1, 1, 1, 1).is_err());
    }
    #[test]
    fn checkpoint_load_rejects_malformed_tensor_shapes() {
        let dir = std::env::temp_dir().join(format!("sam2_bad_shape_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let header = r#"{"vision_encoder.backbone.patch_embed.projection.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&0.0_f32.to_le_bytes());
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        assert!(matches!(
            Sam2HieraTiny::load(&dir),
            Err(Sam2Error::TensorShape { .. })
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    #[ignore = "set SAM2_ORACLE_DIR to a real checkpoint containing tracked ref_*.npy artifacts"]
    fn real_oracle_is_artifact_gated() {
        let dir = std::env::var("SAM2_ORACLE_DIR")
            .expect("SAM2_ORACLE_DIR missing; no checkpoint result is inferred");
        let mut model = Sam2HieraTiny::load(&dir).expect("checkpoint must validate");
        #[cfg(feature = "gpu")]
        if std::env::var("SAM2_GPU").ok().as_deref() == Some("1") {
            let device = model.enable_gpu().expect("SAM2 GPU initialization");
            eprintln!("SAM2 GPU device: {device}");
        }
        let (_, pixels) = load_npy(&Path::new(&dir).join("ref_pixel.npy"));
        let fpn = model.encode_pixels(&pixels).expect("encoder execution");
        let mut encoder_error = 0.0_f32;
        for (index, feature) in fpn.iter().enumerate() {
            let (shape, expected) = load_npy(&Path::new(&dir).join(format!("ref_fpn_{index}.npy")));
            assert_eq!(shape, [1, 256, feature.h, feature.w]);
            encoder_error = encoder_error.max(max_abs(&feature.data, &expected));
        }
        assert!(
            encoder_error < 2.0e-2,
            "encoder max abs error {encoder_error}"
        );
        eprintln!("SAM2 encoder max abs error: {encoder_error:.6e}");

        let (_, point) = load_npy(&Path::new(&dir).join("ref_point.npy"));
        assert!(point.len() >= 2);
        let transform = Sam2ImageTransform {
            source_width: 1024,
            source_height: 1024,
            resized_width: 1024,
            resized_height: 1024,
            scale: 1.0,
        };
        let candidates = model
            .decode(
                &fpn,
                transform,
                &[PointPrompt {
                    x: point[0],
                    y: point[1],
                    foreground: true,
                }],
            )
            .expect("decoder execution");
        let (mask_shape, expected_masks) = load_npy(&Path::new(&dir).join("ref_masks.npy"));
        let (iou_shape, expected_iou) = load_npy(&Path::new(&dir).join("ref_iou.npy"));
        assert_eq!(mask_shape[mask_shape.len() - 3..], [3, 256, 256]);
        assert_eq!(iou_shape[iou_shape.len() - 1], 3);
        let mut decoder_error = 0.0_f32;
        for (index, candidate) in candidates.iter().enumerate() {
            let start = index * 256 * 256;
            decoder_error = decoder_error.max(max_abs(
                &candidate.logits,
                &expected_masks[start..start + 256 * 256],
            ));
            decoder_error = decoder_error.max((candidate.iou - expected_iou[index]).abs());
        }
        assert!(
            decoder_error < 5.0e-2,
            "decoder max abs error {decoder_error}"
        );
        eprintln!("SAM2 decoder max abs error: {decoder_error:.6e}");
    }

    fn max_abs(left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len());
        left.iter()
            .zip(right)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    fn load_npy(path: &Path) -> (Vec<usize>, Vec<f32>) {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(
            bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
            "invalid NPY magic"
        );
        let major = bytes[6];
        let (header_start, header_len) = if major == 1 {
            (10, usize::from(u16::from_le_bytes([bytes[8], bytes[9]])))
        } else {
            assert!(bytes.len() >= 12 && (major == 2 || major == 3));
            (
                12,
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            )
        };
        let data_start = header_start + header_len;
        assert!(data_start <= bytes.len());
        let header =
            std::str::from_utf8(&bytes[header_start..data_start]).expect("NPY header UTF-8");
        assert!(header.contains("'<f4'") || header.contains("\"<f4\""));
        assert!(!header.contains("'fortran_order': True"));
        let shape_start = header.find('(').expect("NPY shape") + 1;
        let shape_end = header[shape_start..].find(')').expect("NPY shape end") + shape_start;
        let shape: Vec<usize> = header[shape_start..shape_end]
            .split(',')
            .filter_map(|part| part.trim().parse().ok())
            .collect();
        let values: Vec<f32> = bytes[data_start..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(shape.iter().product::<usize>(), values.len());
        (shape, values)
    }
}
