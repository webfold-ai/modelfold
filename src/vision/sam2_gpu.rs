//! Vulkan dense-projection backend for SAM2.

use apeiron::map::hashtrinity::Table;

use crate::gpu::{Buffer, DescriptorSet, Dispatch, Gpu, Pipeline};
use crate::simt::gemv_batch_bytes;

const LOCAL: u32 = 256;
const MAX_ACTIVATION_ELEMENTS: usize = 32 * 1024 * 1024;
const MAX_WEIGHT_ELEMENTS: usize = 3 * 1024 * 1024;
const MAX_BATCH: usize = u16::MAX as usize;

pub(crate) struct Sam2Gpu {
    gpu: Gpu,
    weight: Buffer,
    input: Buffer,
    output: Buffer,
    output_ptr: *mut u8,
    transposed: Vec<f32>,
    pipelines: Table<(u32, u32), (Pipeline, DescriptorSet)>,
}

impl Sam2Gpu {
    pub(crate) fn new() -> Result<Self, String> {
        let gpu = Gpu::with_stage_capacity(128 << 20)?;
        let weight = gpu.device_buffer(MAX_WEIGHT_ELEMENTS * size_of::<f32>());
        let input = gpu.device_buffer(MAX_ACTIVATION_ELEMENTS * size_of::<f32>());
        let (output, output_ptr) = gpu.host_read_buffer(MAX_ACTIVATION_ELEMENTS * size_of::<f32>());
        Ok(Self {
            gpu,
            weight,
            input,
            output,
            output_ptr,
            transposed: Vec::new(),
            pipelines: Table::with_capacity(32),
        })
    }

    pub(crate) fn device_name(&self) -> &str {
        self.gpu.device_name()
    }

    pub(crate) fn linear(
        &mut self,
        x: &[f32],
        n: usize,
        k: usize,
        weight: &[f32],
        bias: &[f32],
        out: usize,
    ) -> Result<Vec<f32>, String> {
        if x.len() != n * k || weight.len() != out * k || bias.len() != out {
            return Err("linear shape mismatch".into());
        }
        if x.len() > MAX_ACTIVATION_ELEMENTS
            || n * out > MAX_ACTIVATION_ELEMENTS
            || weight.len() > MAX_WEIGHT_ELEMENTS
        {
            return Err(format!(
                "linear buffers exceed SAM2 GPU capacity: n={n}, k={k}, out={out}"
            ));
        }

        self.transposed.resize(weight.len(), 0.0);
        for output in 0..out {
            for input in 0..k {
                self.transposed[input * out + output] = weight[output * k + input];
            }
        }

        let mut result = vec![0.0; n * out];
        let (pipeline, dset) = self.pipeline(out as u32, k as u32);
        for start in (0..n).step_by(MAX_BATCH) {
            let rows = (n - start).min(MAX_BATCH);
            let dispatch = Dispatch {
                pipe: pipeline,
                dset,
                groups: ((out as u32).div_ceil(LOCAL), rows as u32),
            };
            self.gpu.staged_dispatch(
                &[
                    (&self.weight, as_bytes(&self.transposed)),
                    (&self.input, as_bytes(&x[start * k..(start + rows) * k])),
                ],
                &[dispatch],
            );
            unsafe {
                result[start * out..(start + rows) * out].copy_from_slice(
                    std::slice::from_raw_parts(self.output_ptr.cast::<f32>(), rows * out),
                );
            }
        }
        for row in result.chunks_exact_mut(out) {
            for (value, add) in row.iter_mut().zip(bias) {
                *value += add;
            }
        }
        Ok(result)
    }

    fn pipeline(&mut self, out: u32, k: u32) -> (Pipeline, DescriptorSet) {
        if let Some(&cached) = self.pipelines.get_exact(&(out, k)) {
            return cached;
        }
        let pipeline = self.gpu.pipeline(&gemv_batch_bytes(out, k, LOCAL), 3);
        let dset = self
            .gpu
            .bind(&pipeline, &[&self.weight, &self.input, &self.output]);
        self.pipelines.put((out, k), (pipeline, dset));
        (pipeline, dset)
    }
}

fn as_bytes(values: &[f32]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}
