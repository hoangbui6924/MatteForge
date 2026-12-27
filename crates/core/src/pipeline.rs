//! The whole flow for one image, plus the engine state shared by the server and the CLI.

use std::{path::PathBuf, str::FromStr, time::Instant};

use image::{DynamicImage, GrayImage, ImageBuffer, ImageEncoder, Luma, Rgb, codecs::png};
use serde::Serialize;

use crate::{
    Error, Pixels, Result,
    color::Space,
    decode::{DecodeLimits, decode},
    infer::{Device, Matter, MatterOptions},
    postprocess::{compose_over_in, compose_rgba, decontaminate_in, refine_alpha, upscale_alpha},
    preprocess::preprocess_in,
};

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_path: PathBuf,
    /// Square model input size; BiRefNet was trained at 1024. Ignored when the ONNX file has a
    /// fixed input size (the official BiRefNet exports do): the model's own size wins.
    pub input_size: u32,
    pub prefer_gpu: bool,
    /// ONNX Runtime intra-op threads; 0 lets ONNX Runtime decide.
    pub intra_threads: usize,
    /// Trade a little speed for about 1 GB less RAM (see [`MatterOptions::low_memory`]).
    pub low_memory: bool,
    pub limits: DecodeLimits,
    /// Run color decontamination on the edge band (slower, cleaner edges).
    pub decontaminate: bool,
    /// Alpha snapping thresholds for [`refine_alpha`].
    pub alpha_low: u8,
    pub alpha_high: u8,
    /// Color space of the resize, the decontamination and the blend over a color
    /// ([`Space::Linear`]: in linear light).
    pub space: Space,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("models/BiRefNet_lite.onnx"),
            input_size: 1024,
            prefer_gpu: false,
            intra_threads: 0,
            low_memory: true,
            limits: DecodeLimits::default(),
            decontaminate: true,
            alpha_low: 8,
            alpha_high: 247,
            space: Space::Srgb,
        }
    }
}

/// What the client wants behind the subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Background {
    #[default]
    Transparent,
    Color([u8; 3]),
}

impl FromStr for Background {
    type Err = Error;

    /// Accepts `transparent`, `white`, `black`, `#rrggbb` or `rrggbb`.
    fn from_str(s: &str) -> Result<Self> {
        let s = s.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "transparent" | "none" => return Ok(Self::Transparent),
            "white" => return Ok(Self::Color([255, 255, 255])),
            "black" => return Ok(Self::Color([0, 0, 0])),
            _ => {}
        }
        let hex = s.strip_prefix('#').unwrap_or(&s);
        let bad = || {
            Error::Image(format!(
                "màu nền không hợp lệ: {s} (dùng transparent hoặc #rrggbb)"
            ))
        };
        if hex.len() != 6 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(bad());
        }
        let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| bad());
        Ok(Self::Color([byte(0)?, byte(2)?, byte(4)?]))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputKind {
    /// The subject cut out (RGBA, or RGB on the chosen color).
    #[default]
    Cutout,
    /// The black/white alpha mask only.
    Mask,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessOptions {
    pub background: Background,
    pub output: OutputKind,
}

/// Milliseconds spent in each step, reported to the UI and used by benchmarks.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Timings {
    pub decode_ms: f64,
    pub preprocess_ms: f64,
    pub infer_ms: f64,
    pub postprocess_ms: f64,
    pub encode_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone)]
pub struct Processed {
    pub png: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub timings: Timings,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineStatus {
    pub model_loaded: bool,
    pub device: Option<Device>,
    pub model_path: String,
    pub input_size: u32,
    pub decontaminate: bool,
    pub error: Option<String>,
}

pub struct Engine {
    cfg: EngineConfig,
    matter: std::result::Result<Matter, String>,
    /// Size actually fed to the model.
    input_size: u32,
}

impl Engine {
    /// Never fails: if the model cannot be loaded the engine still starts (so the web UI can
    /// say what is wrong) and every request returns [`Error::ModelUnavailable`].
    pub fn new(cfg: EngineConfig) -> Self {
        let opts = MatterOptions {
            prefer_gpu: cfg.prefer_gpu,
            intra_threads: cfg.intra_threads,
            low_memory: cfg.low_memory,
        };
        let matter = Matter::load(&cfg.model_path, opts).map_err(|e| e.to_string());
        let mut input_size = cfg.input_size;
        match &matter {
            Ok(m) => {
                if let Some((h, w)) = m.fixed_input() {
                    if h != w {
                        tracing::warn!("mô hình nhận ảnh {w}x{h} không vuông; dùng cạnh {h}");
                    }
                    if h != cfg.input_size {
                        tracing::warn!(
                            "mô hình có kích thước đầu vào cố định {h}, bỏ qua giá trị {}",
                            cfg.input_size
                        );
                    }
                    input_size = h;
                }
                tracing::info!(model = %cfg.model_path.display(), device = ?m.device(), input_size, "đã nạp mô hình");
            }
            Err(e) => tracing::error!("{e}"),
        }
        Self {
            cfg,
            matter,
            input_size,
        }
    }

    /// Side of the square image the model receives (read from the model when it is fixed).
    pub fn input_size(&self) -> u32 {
        self.input_size
    }

    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    pub fn status(&self) -> EngineStatus {
        EngineStatus {
            model_loaded: self.matter.is_ok(),
            device: self.matter.as_ref().ok().map(Matter::device),
            model_path: self.cfg.model_path.display().to_string(),
            input_size: self.input_size,
            decontaminate: self.cfg.decontaminate,
            error: self.matter.as_ref().err().cloned(),
        }
    }

    fn matter(&self) -> Result<&Matter> {
        self.matter
            .as_ref()
            .map_err(|e| Error::ModelUnavailable(e.clone()))
    }

    /// Encoded image file in, encoded PNG out (what the server and the CLI use).
    pub fn process(&self, bytes: &[u8], opts: &ProcessOptions) -> Result<Processed> {
        process_with(&self.cfg, self.input_size, bytes, opts, |input| {
            self.matter()?.predict(input)
        })
    }

    /// Full-resolution alpha matte (refined) of an already decoded RGB image, which may be a
    /// borrowed view ([`crate::RgbView`]): the Python binding passes NumPy memory here.
    pub fn alpha<C: Pixels>(&self, img: &ImageBuffer<Rgb<u8>, C>) -> Result<GrayImage> {
        let input = preprocess_in(img, self.input_size, self.cfg.space)?;
        let small = self.matter()?.predict(&input)?;
        drop(input);
        finish_alpha(&self.cfg, &small, img.width(), img.height())
    }

    /// The cut-out of an already decoded RGB image: RGBA on a transparent background, or RGB
    /// on a solid color.
    pub fn cutout<C: Pixels + Sync>(
        &self,
        img: &ImageBuffer<Rgb<u8>, C>,
        background: Background,
    ) -> Result<DynamicImage> {
        let alpha = self.alpha(img)?;
        Ok(cutout(&self.cfg, img, &alpha, background))
    }
}

/// Model mask -> full-resolution alpha: upscale, then snap with [`refine_alpha`].
pub fn finish_alpha<C: Pixels>(
    cfg: &EngineConfig,
    small: &ImageBuffer<Luma<u8>, C>,
    width: u32,
    height: u32,
) -> Result<GrayImage> {
    let mut alpha = upscale_alpha(small, width, height)?;
    refine_alpha(&mut alpha, cfg.alpha_low, cfg.alpha_high);
    Ok(alpha)
}

/// Image + full-resolution alpha -> cut-out: decontaminate the edge colors (when enabled),
/// then compose RGBA, or RGB over the background color.
pub fn cutout<I: Pixels + Sync, A: Pixels + Sync>(
    cfg: &EngineConfig,
    img: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
    background: Background,
) -> DynamicImage {
    if cfg.decontaminate {
        compose(
            &decontaminate_in(img, alpha, cfg.space),
            alpha,
            background,
            cfg.space,
        )
    } else {
        compose(img, alpha, background, cfg.space)
    }
}

fn compose<I: Pixels + Sync, A: Pixels + Sync>(
    fg: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
    background: Background,
    space: Space,
) -> DynamicImage {
    match background {
        Background::Transparent => DynamicImage::ImageRgba8(compose_rgba(fg, alpha)),
        Background::Color(c) => DynamicImage::ImageRgb8(compose_over_in(fg, alpha, c, space)),
    }
}

/// The whole pipeline with the model call supplied by the caller: decode, preprocess,
/// `predict`, upscale + refine the mask, decontaminate, compose and encode. `Engine::process`
/// passes the ONNX model; benchmarks pass a cheap stand-in to time the Rust stages alone.
pub fn process_with(
    cfg: &EngineConfig,
    input_size: u32,
    bytes: &[u8],
    opts: &ProcessOptions,
    predict: impl FnOnce(&ndarray::Array4<f32>) -> Result<GrayImage>,
) -> Result<Processed> {
    let all = Instant::now();
    let mut t = Timings::default();

    let start = Instant::now();
    let img = decode(bytes, &cfg.limits)?;
    t.decode_ms = ms(start);

    let start = Instant::now();
    let input = preprocess_in(&img, input_size, cfg.space)?;
    t.preprocess_ms = ms(start);

    let start = Instant::now();
    let small = predict(&input)?;
    drop(input);
    t.infer_ms = ms(start);

    let start = Instant::now();
    let alpha = finish_alpha(cfg, &small, img.width(), img.height())?;
    let out: DynamicImage = match opts.output {
        OutputKind::Mask => DynamicImage::ImageLuma8(alpha),
        OutputKind::Cutout => cutout(cfg, &img, &alpha, opts.background),
    };
    t.postprocess_ms = ms(start);

    let start = Instant::now();
    let png = encode_png(&out)?;
    t.encode_ms = ms(start);
    t.total_ms = ms(all);

    Ok(Processed {
        png,
        width: out.width(),
        height: out.height(),
        timings: t,
    })
}

pub fn encode_png(img: &DynamicImage) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    png::PngEncoder::new_with_quality(
        &mut buf,
        png::CompressionType::Fast,
        png::FilterType::Adaptive,
    )
    .write_image(
        img.as_bytes(),
        img.width(),
        img.height(),
        img.color().into(),
    )
    .map_err(Error::image)?;
    Ok(buf)
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::GenericImageView;

    #[test]
    fn parses_backgrounds() {
        assert_eq!(
            "transparent".parse::<Background>().unwrap(),
            Background::Transparent
        );
        assert_eq!("".parse::<Background>().unwrap(), Background::Transparent);
        assert_eq!(
            "WHITE".parse::<Background>().unwrap(),
            Background::Color([255, 255, 255])
        );
        assert_eq!(
            "#1e90ff".parse::<Background>().unwrap(),
            Background::Color([0x1e, 0x90, 0xff])
        );
        assert_eq!(
            "00ff00".parse::<Background>().unwrap(),
            Background::Color([0, 255, 0])
        );
        assert!("#12345".parse::<Background>().is_err());
        assert!("#gggggg".parse::<Background>().is_err());
    }

    #[test]
    fn engine_without_model_reports_status() {
        let engine = Engine::new(EngineConfig {
            model_path: "nope.onnx".into(),
            ..Default::default()
        });
        let st = engine.status();
        assert!(!st.model_loaded && st.error.is_some());
        let err = engine
            .process(b"x", &ProcessOptions::default())
            .err()
            .unwrap();
        // decoding happens first, so garbage input is reported as a decode error
        assert!(matches!(err, Error::Decode(_)));
    }

    /// Stand-in for the model: half of the image (by the normalized red channel) is subject.
    fn fake(x: &ndarray::Array4<f32>) -> Result<GrayImage> {
        let (h, w) = (x.shape()[2], x.shape()[3]);
        Ok(GrayImage::from_fn(w as u32, h as u32, |i, j| {
            image::Luma([if x[[0, 0, j as usize, i as usize]] > 0.0 {
                255
            } else {
                0
            }])
        }))
    }

    fn png_of(img: &image::RgbImage) -> Vec<u8> {
        encode_png(&DynamicImage::ImageRgb8(img.clone())).unwrap()
    }

    #[test]
    fn tiny_and_extreme_aspect_images_go_through() {
        let cfg = EngineConfig::default();
        for (w, h) in [(1, 1), (2, 3), (1, 2000), (3000, 2), (17, 5)] {
            let img = image::RgbImage::from_fn(w, h, |x, _| image::Rgb([(x % 256) as u8, 128, 64]));
            for output in [OutputKind::Cutout, OutputKind::Mask] {
                let opts = ProcessOptions {
                    background: Background::Transparent,
                    output,
                };
                let out = process_with(&cfg, 1024, &png_of(&img), &opts, fake).unwrap();
                assert_eq!((out.width, out.height), (w, h), "{w}x{h} {output:?}");
                let back = image::load_from_memory(&out.png).unwrap();
                assert_eq!(back.dimensions(), (w, h));
            }
        }
    }

    /// Borrowed views (how the Python binding passes NumPy memory) and owned images must give
    /// byte-identical cut-outs, with and without decontamination, on both backgrounds.
    #[test]
    fn borrowed_view_gives_the_same_cutout_as_owned_image() {
        let img = image::RgbImage::from_fn(97, 61, |x, y| {
            image::Rgb([
                (x * 7 % 256) as u8,
                (y * 11 % 256) as u8,
                ((x + y) % 256) as u8,
            ])
        });
        let alpha = GrayImage::from_fn(97, 61, |x, y| image::Luma([((x * 5 + y * 3) % 256) as u8]));
        let img_view = crate::RgbView::from_raw(97, 61, img.as_raw().as_slice()).unwrap();
        let alpha_view = crate::GrayView::from_raw(97, 61, alpha.as_raw().as_slice()).unwrap();
        for decontaminate in [true, false] {
            let cfg = EngineConfig {
                decontaminate,
                ..Default::default()
            };
            for bg in [Background::Transparent, Background::Color([10, 200, 30])] {
                let owned = cutout(&cfg, &img, &alpha, bg);
                let viewed = cutout(&cfg, &img_view, &alpha_view, bg);
                assert_eq!(
                    owned.as_bytes(),
                    viewed.as_bytes(),
                    "{decontaminate} {bg:?}"
                );
            }
        }
    }

    #[test]
    fn cutout_alpha_follows_the_mask() {
        // left half bright (subject for the fake model), right half dark
        let img = image::RgbImage::from_fn(64, 32, |x, _| {
            if x < 32 {
                image::Rgb([250, 250, 250])
            } else {
                image::Rgb([5, 5, 5])
            }
        });
        let opts = ProcessOptions {
            background: Background::Transparent,
            output: OutputKind::Cutout,
        };
        let out = process_with(&EngineConfig::default(), 1024, &png_of(&img), &opts, fake).unwrap();
        let rgba = image::load_from_memory(&out.png).unwrap().into_rgba8();
        assert_eq!(rgba.get_pixel(4, 16).0[3], 255);
        assert_eq!(rgba.get_pixel(60, 16).0[3], 0);
        let white = ProcessOptions {
            background: Background::Color([255, 255, 255]),
            output: OutputKind::Cutout,
        };
        let out =
            process_with(&EngineConfig::default(), 1024, &png_of(&img), &white, fake).unwrap();
        let rgb = image::load_from_memory(&out.png).unwrap().into_rgb8();
        assert_eq!(rgb.get_pixel(60, 16).0, [255, 255, 255]);
    }
}
