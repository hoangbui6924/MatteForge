//! BiRefNet_lite inference through ONNX Runtime (`ort`).
//!
//! The session is loaded once and shared; `ort` needs `&mut Session` to run, so calls are
//! serialized by a mutex. ONNX Runtime already spreads one run over all cores (intra-op
//! threads), so parallel batches gain from overlapping decode/postprocess, not from
//! running the model twice at once.

use std::{path::Path, sync::Mutex};

use image::GrayImage;
use ndarray::Array4;
use ort::{
    environment::Environment,
    session::{Session, builder::GraphOptimizationLevel},
    value::TensorRef,
};

use crate::{Error, Result};

/// Where the model actually runs (after any GPU fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    Cpu,
    /// NVIDIA CUDA (feature `cuda`, needs a CUDA 12 capable driver).
    Cuda,
    /// DirectML (feature `directml`): any DirectX 12 GPU on Windows, NVIDIA/AMD/Intel.
    DirectMl,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MatterOptions {
    /// Try the GPU providers compiled in (CUDA, then DirectML) before the CPU.
    pub prefer_gpu: bool,
    /// ONNX Runtime intra-op threads; 0 lets ONNX Runtime decide.
    pub intra_threads: usize,
    /// Disable ONNX Runtime's CPU memory arena and memory pattern. Measured on BiRefNet_lite
    /// at 1024x1024: peak RAM 6.3 GB -> 5.1 GB for about the same speed.
    pub low_memory: bool,
}

pub struct Matter {
    session: Mutex<Session>,
    device: Device,
    /// Spatial input size baked into the model, if it is not dynamic.
    fixed_input: Option<(u32, u32)>,
    _env: Environment,
}

impl Matter {
    /// Load an ONNX model; GPU failures fall back to the CPU.
    pub fn load(path: &Path, opts: MatterOptions) -> Result<Self> {
        if !path.is_file() {
            return Err(Error::ModelUnavailable(format!(
                "không thấy file {} (xem README, mục Tải mô hình)",
                path.display()
            )));
        }
        let env = ort::init().with_name("matteforge").build().map_err(Error::inference)?;

        let mut picked = None;
        if opts.prefer_gpu {
            // only the providers compiled into this build
            let candidates = [(cfg!(feature = "cuda"), Device::Cuda), (cfg!(feature = "directml"), Device::DirectMl)];
            for device in candidates.into_iter().filter_map(|(on, d)| on.then_some(d)) {
                match Self::build(&env, path, &opts, device) {
                    Ok(session) => {
                        picked = Some((session, device));
                        break;
                    }
                    Err(e) => tracing::warn!("không dùng được {device:?}: {e}"),
                }
            }
            if picked.is_none() {
                tracing::warn!("không có GPU khả dụng, chạy trên CPU");
            }
        }
        let (session, device) = match picked {
            Some(p) => p,
            None => (Self::build(&env, path, &opts, Device::Cpu)?, Device::Cpu),
        };
        let fixed_input = fixed_spatial_size(&session);
        Ok(Self { session: Mutex::new(session), device, fixed_input, _env: env })
    }

    fn build(env: &Environment, path: &Path, opts: &MatterOptions, device: Device) -> Result<Session> {
        let mut builder = Session::builder(env)
            .map_err(Error::inference)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(Error::inference)?
            .with_intra_threads(opts.intra_threads)
            .map_err(Error::inference)?;

        match device {
            Device::Cpu => {
                if opts.low_memory {
                    builder = builder
                        .with_memory_pattern(false)
                        .map_err(Error::inference)?
                        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
                        .map_err(Error::inference)?;
                }
            }
            #[cfg(feature = "cuda")]
            Device::Cuda => {
                builder = builder
                    .with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])
                    .map_err(Error::inference)?;
            }
            #[cfg(feature = "directml")]
            Device::DirectMl => {
                // DirectML does not support parallel execution or memory pattern optimization
                builder = builder
                    .with_memory_pattern(false)
                    .map_err(Error::inference)?
                    .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])
                    .map_err(Error::inference)?;
            }
            #[allow(unreachable_patterns)]
            other => return Err(Error::ModelUnavailable(format!("bản build này không bật {other:?}"))),
        }

        builder.commit_from_file(path).map_err(|e| Error::ModelUnavailable(e.to_string()))
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// `(height, width)` the model requires, or `None` if its input size is dynamic.
    pub fn fixed_input(&self) -> Option<(u32, u32)> {
        self.fixed_input
    }

    /// Run the model on a preprocessed `[1, 3, S, S]` tensor and return the foreground
    /// probability map as an 8-bit mask at the model's output resolution.
    pub fn predict(&self, input: &Array4<f32>) -> Result<GrayImage> {
        let tensor = TensorRef::from_array_view(input.view()).map_err(Error::inference)?;
        let mut session = self.session.lock().map_err(|_| Error::Inference("session bị khóa hỏng".into()))?;
        let outputs = session.run(ort::inputs![tensor]).map_err(Error::inference)?;

        // BiRefNet exports put the final, full-resolution prediction first (same as rembg)
        let (shape, data) = outputs[0].try_extract_tensor::<f32>().map_err(Error::inference)?;
        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let (h, w) = match dims.as_slice() {
            [.., h, w] if *h > 0 && *w > 0 => (*h, *w),
            _ => return Err(Error::Inference(format!("đầu ra có shape lạ: {dims:?}"))),
        };
        let plane = &data[..h * w];
        Ok(to_mask(plane, w as u32, h as u32))
    }
}

fn fixed_spatial_size(session: &Session) -> Option<(u32, u32)> {
    let ort::value::ValueType::Tensor { shape, .. } = session.inputs().first()?.dtype() else {
        return None;
    };
    match shape.iter().copied().collect::<Vec<i64>>().as_slice() {
        [_, _, h, w] if *h > 0 && *w > 0 => Some((*h as u32, *w as u32)),
        _ => None,
    }
}

/// Logits or probabilities -> u8 mask. If every value already lies in [0, 1] the model ends
/// in a sigmoid; otherwise apply one here.
fn to_mask(values: &[f32], width: u32, height: u32) -> GrayImage {
    let is_prob = values.iter().all(|v| (0.0..=1.0).contains(v));
    let px = values
        .iter()
        .map(|&v| {
            let p = if is_prob { v } else { 1.0 / (1.0 + (-v).exp()) };
            (p * 255.0).round().clamp(0.0, 255.0) as u8
        })
        .collect();
    GrayImage::from_raw(width, height, px).expect("length checked by caller")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logits_get_sigmoid() {
        let m = to_mask(&[-20.0, 0.0, 20.0, 3.0], 2, 2);
        assert_eq!(m.as_raw(), &[0, 128, 255, 243]);
    }

    #[test]
    fn probabilities_pass_through() {
        let m = to_mask(&[0.0, 0.5, 1.0, 0.25], 2, 2);
        assert_eq!(m.as_raw(), &[0, 128, 255, 64]);
    }

    #[test]
    fn missing_model_is_reported() {
        let err = Matter::load(Path::new("does/not/exist.onnx"), MatterOptions::default()).err().unwrap();
        assert!(matches!(err, Error::ModelUnavailable(_)));
    }
}
