//! MatteForge core: everything that touches pixels, independent of the web server.
//!
//! Flow for one image: [`decode`] -> [`preprocess`] -> [`infer`] -> [`postprocess`] -> PNG.
//! [`pipeline::Engine`] ties the steps together; [`batch`] runs many images in parallel.

pub mod batch;
pub mod color;
pub mod decode;
pub mod error;
pub mod infer;
pub mod metrics;
pub mod pipeline;
pub mod postprocess;
pub mod preprocess;
#[cfg(feature = "raw")]
pub mod raw;

pub use color::Space;
pub use error::{Error, Result};

/// Pixel storage the image functions accept: an owned `Vec<u8>` ([`image::RgbImage`],
/// [`image::GrayImage`]) or a borrowed `&[u8]`, a view over memory owned elsewhere (a NumPy
/// array in the Python binding) that is read in place, without a copy.
pub trait Pixels: std::ops::Deref<Target = [u8]> {}
impl<T: std::ops::Deref<Target = [u8]>> Pixels for T {}

/// RGB8 image over borrowed bytes (row-major, 3 bytes per pixel, no padding).
pub type RgbView<'a> = image::ImageBuffer<image::Rgb<u8>, &'a [u8]>;
/// Single-channel 8-bit image over borrowed bytes.
pub type GrayView<'a> = image::ImageBuffer<image::Luma<u8>, &'a [u8]>;
pub use image;
pub use ndarray;
pub use pipeline::{
    Background, Engine, EngineConfig, EngineStatus, OutputKind, ProcessOptions, Processed, Timings,
};
