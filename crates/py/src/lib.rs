//! Python binding of MatteForge (PyO3 + rust-numpy, built with maturin).
//!
//! Images cross the boundary as NumPy `uint8` arrays: (H, W, 3) RGB in; (H, W) alpha, or
//! (H, W, 4) RGBA / (H, W, 3) RGB cut-outs out.
//! - In: a C-contiguous RGB array is read in place through a borrowed view (no copy). Any other
//!   layout (a slice, a transposed array, RGBA) is packed into an RGB buffer once.
//! - Out: the Rust `Vec` holding the result becomes the NumPy array's memory (no copy).
//! - Every call releases the GIL (`Python::detach`) while Rust works, so Python threads process
//!   images in parallel. The module declares itself safe without the GIL (`gil_used = false`),
//!   so importing it on free-threaded CPython does not turn the GIL back on.
//!
//! While a call runs, its input arrays must not be written from another Python thread (the same
//! rule as for any extension that releases the GIL).

use std::{
    borrow::Cow,
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};

use matteforge_core::{
    Background, Engine as CoreEngine, EngineConfig, Error, Space,
    image::{DynamicImage, GrayImage, ImageBuffer, Luma, Rgb},
    infer::Device,
    pipeline, postprocess as post, preprocess as pre,
};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
    ndarray::{Array2, Array3},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

/// See [`set_parallel`].
static PARALLEL: AtomicBool = AtomicBool::new(true);

thread_local! {
    /// One-thread rayon pool per calling thread, used when [`PARALLEL`] is off.
    static OWN_POOL: rayon::ThreadPool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("cannot start a rayon thread");
}

/// Run `f` without the GIL; the image steps inside spread over all cores (shared rayon pool), or
/// stay on one core when parallelism is off (each calling thread gets a pool of its own, so
/// Python threads do not queue behind each other).
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> T + Send) -> T {
    py.detach(|| {
        if PARALLEL.load(Ordering::Relaxed) {
            f()
        } else {
            OWN_POOL.with(|pool| pool.install(f))
        }
    })
}

/// RGB / gray pixels borrowed from a NumPy array, or packed into an owned buffer.
type Rgb8<'a> = ImageBuffer<Rgb<u8>, Cow<'a, [u8]>>;
type Gray8<'a> = ImageBuffer<Luma<u8>, Cow<'a, [u8]>>;

fn py_err(e: Error) -> PyErr {
    match e {
        Error::Decode(_) | Error::TooLarge { .. } | Error::Image(_) => {
            PyValueError::new_err(e.to_string())
        }
        Error::ModelUnavailable(_) | Error::Inference(_) | Error::Io(_) => {
            PyRuntimeError::new_err(e.to_string())
        }
    }
}

fn dims(h: usize, w: usize) -> PyResult<(u32, u32)> {
    match (u32::try_from(w), u32::try_from(h)) {
        (Ok(w), Ok(h)) if w > 0 && h > 0 => Ok((w, h)),
        _ => Err(PyValueError::new_err(format!(
            "kích thước ảnh không hợp lệ: {h}x{w}"
        ))),
    }
}

/// (H, W, 3) or (H, W, 4) uint8 array -> RGB image. Borrowed when the array is C-contiguous
/// (row-major) RGB; otherwise the pixels are packed into a new buffer (the alpha channel of RGBA input is
/// dropped).
fn rgb<'a>(a: &'a PyReadonlyArray3<'_, u8>) -> PyResult<Rgb8<'a>> {
    let view = a.as_array();
    let (h, w, c) = view.dim();
    if c != 3 && c != 4 {
        return Err(PyValueError::new_err(format!(
            "ảnh phải có dạng (H, W, 3) hoặc (H, W, 4), nhận được ({h}, {w}, {c})"
        )));
    }
    let (w32, h32) = dims(h, w)?;
    // as_slice() also accepts Fortran-ordered arrays, whose bytes are not row-major pixels
    let px = match (c, a.is_c_contiguous(), a.as_slice()) {
        (3, true, Ok(s)) => Cow::Borrowed(s),
        _ => {
            let mut v = Vec::with_capacity(h * w * 3);
            for p in view.rows() {
                v.extend_from_slice(&[p[0], p[1], p[2]]);
            }
            Cow::Owned(v)
        }
    };
    Ok(ImageBuffer::from_raw(w32, h32, px).expect("buffer is H*W*3 bytes"))
}

/// (H, W) uint8 array -> gray image, borrowed when C-contiguous.
fn gray<'a>(a: &'a PyReadonlyArray2<'_, u8>) -> PyResult<Gray8<'a>> {
    let view = a.as_array();
    let (h, w) = view.dim();
    let (w32, h32) = dims(h, w)?;
    let px = match (a.is_c_contiguous(), a.as_slice()) {
        (true, Ok(s)) => Cow::Borrowed(s),
        _ => Cow::Owned(view.iter().copied().collect()),
    };
    Ok(ImageBuffer::from_raw(w32, h32, px).expect("buffer is H*W bytes"))
}

fn same_size(img: &Rgb8<'_>, alpha: &Gray8<'_>) -> PyResult<()> {
    if img.dimensions() == alpha.dimensions() {
        Ok(())
    } else {
        let ((iw, ih), (aw, ah)) = (img.dimensions(), alpha.dimensions());
        Err(PyValueError::new_err(format!(
            "alpha {ah}x{aw} không cùng kích thước với ảnh {ih}x{iw}"
        )))
    }
}

fn background(s: &str) -> PyResult<Background> {
    s.parse().map_err(py_err)
}

/// Gray image -> (H, W) array that takes over the Rust buffer.
fn gray_out(py: Python<'_>, img: GrayImage) -> Bound<'_, PyArray2<u8>> {
    let (w, h) = img.dimensions();
    Array2::from_shape_vec((h as usize, w as usize), img.into_raw())
        .expect("buffer is H*W bytes")
        .into_pyarray(py)
}

/// RGB / RGBA image -> (H, W, C) array that takes over the Rust buffer.
fn image_out(py: Python<'_>, img: DynamicImage) -> Bound<'_, PyArray3<u8>> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let (c, raw) = match img {
        DynamicImage::ImageRgb8(i) => (3, i.into_raw()),
        DynamicImage::ImageRgba8(i) => (4, i.into_raw()),
        other => (4, other.into_rgba8().into_raw()),
    };
    Array3::from_shape_vec((h, w, c), raw)
        .expect("buffer is H*W*C bytes")
        .into_pyarray(py)
}

/// BiRefNet background remover. Loads the ONNX model once; one engine can be shared by many
/// Python threads (calls run in parallel, model runs are serialized inside ONNX Runtime).
#[pyclass(frozen, name = "Engine", module = "matteforge")]
struct Engine {
    inner: CoreEngine,
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (model, *, gpu = false, input_size = 1024, decontaminate = true, threads = 0, linear = false))]
    fn new(
        py: Python<'_>,
        model: PathBuf,
        gpu: bool,
        input_size: u32,
        decontaminate: bool,
        threads: usize,
        linear: bool,
    ) -> PyResult<Self> {
        if input_size == 0 {
            return Err(PyValueError::new_err("input_size phải lớn hơn 0"));
        }
        let cfg = EngineConfig {
            model_path: model,
            input_size,
            prefer_gpu: gpu,
            intra_threads: threads,
            decontaminate,
            space: Space::linear(linear),
            ..Default::default()
        };
        let inner = py.detach(|| CoreEngine::new(cfg));
        match inner.status().error {
            Some(e) => Err(PyRuntimeError::new_err(e)),
            None => Ok(Self { inner }),
        }
    }

    /// "cpu", "cuda" or "directml": where the model actually runs.
    #[getter]
    fn device(&self) -> &'static str {
        match self.inner.status().device {
            Some(Device::Cpu) | None => "cpu",
            Some(Device::Cuda) => "cuda",
            Some(Device::DirectMl) => "directml",
        }
    }

    /// Side of the square image the model receives.
    #[getter]
    fn input_size(&self) -> u32 {
        self.inner.input_size()
    }

    #[getter]
    fn model(&self) -> String {
        self.inner.config().model_path.display().to_string()
    }

    /// Full-resolution alpha matte (H, W) of an (H, W, 3) RGB image.
    fn alpha<'py>(
        &self,
        py: Python<'py>,
        image: PyReadonlyArray3<'py, u8>,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let img = rgb(&image)?;
        let a = run(py, || self.inner.alpha(&img)).map_err(py_err)?;
        Ok(gray_out(py, a))
    }

    /// Cut-out of an (H, W, 3) RGB image: (H, W, 4) RGBA when `background` is "transparent",
    /// otherwise (H, W, 3) RGB on that color ("white", "black", "#rrggbb").
    #[pyo3(signature = (image, background = "transparent"))]
    fn remove<'py>(
        &self,
        py: Python<'py>,
        image: PyReadonlyArray3<'py, u8>,
        background: &str,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let bg = self::background(background)?;
        let img = rgb(&image)?;
        let out = run(py, || self.inner.cutout(&img, bg)).map_err(py_err)?;
        Ok(image_out(py, out))
    }

    fn __repr__(&self) -> String {
        format!(
            "Engine(model={:?}, device={:?}, input_size={})",
            self.model(),
            self.device(),
            self.input_size()
        )
    }
}

/// SIMD resize (fast_image_resize, bilinear convolution) of an RGB image to width x height;
/// `linear=True` averages in linear light (sRGB -> linear -> resize -> sRGB).
#[pyfunction]
#[pyo3(signature = (image, width, height, *, linear = false))]
fn resize<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'py, u8>,
    width: u32,
    height: u32,
    linear: bool,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    dims(height as usize, width as usize)?;
    let img = rgb(&image)?;
    let out = run(py, || {
        pre::resize_rgb_in(&img, width, height, Space::linear(linear))
    })
    .map_err(py_err)?;
    Ok(image_out(py, DynamicImage::ImageRgb8(out)))
}

/// Model mask -> width x height alpha: upscale, then snap values <= low to 0 and >= high to 255.
#[pyfunction]
#[pyo3(signature = (mask, width, height, low = 8, high = 247))]
fn upscale_alpha<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray2<'py, u8>,
    width: u32,
    height: u32,
    low: u8,
    high: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    dims(height as usize, width as usize)?;
    let m = gray(&mask)?;
    let out = run(py, || {
        let mut a = post::upscale_alpha(&m, width, height)?;
        post::refine_alpha(&mut a, low, high);
        Ok(a)
    })
    .map_err(py_err)?;
    Ok(gray_out(py, out))
}

/// Color decontamination: the pure subject color at every pixel (blur fusion), so the cut-out
/// carries no halo of the old background.
#[pyfunction]
#[pyo3(signature = (image, alpha, *, linear = false))]
fn decontaminate<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'py, u8>,
    alpha: PyReadonlyArray2<'py, u8>,
    linear: bool,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let (img, a) = (rgb(&image)?, gray(&alpha)?);
    same_size(&img, &a)?;
    let out = run(py, || {
        post::decontaminate_in(&img, &a, Space::linear(linear))
    });
    Ok(image_out(py, DynamicImage::ImageRgb8(out)))
}

/// Image + alpha -> RGBA (transparent) or RGB over a color (blended in linear light with
/// `linear=True`). No decontamination.
#[pyfunction]
#[pyo3(signature = (image, alpha, background = "transparent", *, linear = false))]
fn compose<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'py, u8>,
    alpha: PyReadonlyArray2<'py, u8>,
    background: &str,
    linear: bool,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let bg = self::background(background)?;
    let (img, a) = (rgb(&image)?, gray(&alpha)?);
    same_size(&img, &a)?;
    let cfg = EngineConfig {
        decontaminate: false,
        space: Space::linear(linear),
        ..Default::default()
    };
    let out = run(py, || pipeline::cutout(&cfg, &img, &a, bg));
    Ok(image_out(py, out))
}

/// Everything after the model, as `Engine.remove` does it: upscale + refine the model mask
/// (any size) to the image, decontaminate (optional) and compose.
#[pyfunction]
#[pyo3(signature = (image, mask, background = "transparent", decontaminate = true, *, linear = false))]
fn postprocess<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'py, u8>,
    mask: PyReadonlyArray2<'py, u8>,
    background: &str,
    decontaminate: bool,
    linear: bool,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let bg = self::background(background)?;
    let (img, m) = (rgb(&image)?, gray(&mask)?);
    let cfg = EngineConfig {
        decontaminate,
        space: Space::linear(linear),
        ..Default::default()
    };
    let out = run(py, || {
        let a = pipeline::finish_alpha(&cfg, &m, img.width(), img.height())?;
        Ok(pipeline::cutout(&cfg, &img, &a, bg))
    })
    .map_err(py_err)?;
    Ok(image_out(py, out))
}

/// Encoded file (bytes) -> (H, W, 3) RGB, upright: JPEG, PNG, WebP and, in builds with the
/// `raw` feature (the default), camera RAW files (CR2, NEF, ARW, DNG, ...). Images of more
/// than `max_megapixels` are refused (ValueError) before their pixels are decoded.
#[pyfunction]
#[pyo3(signature = (data, *, max_megapixels = 64))]
fn decode<'py>(
    py: Python<'py>,
    data: &[u8],
    max_megapixels: u64,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let limits = matteforge_core::decode::DecodeLimits {
        max_pixels: max_megapixels.saturating_mul(1_000_000),
        ..Default::default()
    };
    let img = run(py, || matteforge_core::decode::decode(data, &limits)).map_err(py_err)?;
    Ok(image_out(py, DynamicImage::ImageRgb8(img)))
}

/// True when this build reads camera RAW files.
#[pyfunction]
fn supports_raw() -> bool {
    cfg!(feature = "raw")
}

/// Parallel image steps inside each call (default True). Set False when Python already runs
/// images on several threads (ThreadPoolExecutor): every call then stays on the calling
/// thread's own core instead of sharing the all-core pool with the other calls. Does not
/// change ONNX Runtime's threads (see `Engine(threads=...)`).
#[pyfunction]
fn set_parallel(enabled: bool) {
    PARALLEL.store(enabled, Ordering::Relaxed);
}

/// Address of the pixels Rust reads for `image`: equal to `image.ctypes.data` when the array is
/// borrowed without a copy. For tests.
#[pyfunction]
fn _input_address(image: PyReadonlyArray3<'_, u8>) -> PyResult<usize> {
    Ok(rgb(&image)?.as_raw().as_ptr() as usize)
}

#[pymodule(gil_used = false)]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    m.add_function(wrap_pyfunction!(resize, m)?)?;
    m.add_function(wrap_pyfunction!(upscale_alpha, m)?)?;
    m.add_function(wrap_pyfunction!(decontaminate, m)?)?;
    m.add_function(wrap_pyfunction!(compose, m)?)?;
    m.add_function(wrap_pyfunction!(postprocess, m)?)?;
    m.add_function(wrap_pyfunction!(set_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(supports_raw, m)?)?;
    m.add_function(wrap_pyfunction!(_input_address, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
