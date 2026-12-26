//! MatteForge core: everything that touches pixels, independent of the web server.
//!
//! Flow for one image: [`decode`] -> [`preprocess`] -> [`infer`] -> [`postprocess`] -> PNG.
//! [`pipeline::Engine`] ties the steps together; [`batch`] runs many images in parallel.

pub mod batch;
pub mod decode;
pub mod error;
pub mod infer;
pub mod metrics;
pub mod pipeline;
pub mod postprocess;
pub mod preprocess;

pub use error::{Error, Result};
pub use image;
pub use ndarray;
pub use pipeline::{
    Background, Engine, EngineConfig, EngineStatus, OutputKind, ProcessOptions, Processed, Timings,
};
