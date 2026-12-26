//! Decode uploaded bytes into an upright RGB image.
//!
//! Only JPEG, PNG and WebP are accepted, whatever the file extension says: the format is
//! sniffed from the bytes, so a renamed file cannot smuggle in another decoder.

use std::io::Cursor;

use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, RgbImage, metadata::Orientation};

use crate::{Error, Result};

#[derive(Debug, Clone, Copy)]
pub struct DecodeLimits {
    /// Largest accepted width * height.
    pub max_pixels: u64,
    /// Upper bound for the decoder's own allocations, in bytes.
    pub max_alloc: u64,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        // 64 MP covers 45 MP camera files with room to spare
        Self { max_pixels: 64_000_000, max_alloc: 1 << 30 }
    }
}

const ACCEPTED: [ImageFormat; 3] = [ImageFormat::Jpeg, ImageFormat::Png, ImageFormat::WebP];

/// Decode, rotate according to EXIF and convert to RGB8.
/// Images with an alpha channel are flattened onto white so that hidden colors in fully
/// transparent pixels do not leak into the model input.
pub fn decode(bytes: &[u8], limits: &DecodeLimits) -> Result<RgbImage> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| Error::Decode(e.to_string()))?;

    match reader.format() {
        Some(f) if ACCEPTED.contains(&f) => {}
        Some(f) => return Err(Error::Decode(format!("định dạng {f:?} không được hỗ trợ (chỉ JPEG, PNG, WebP)"))),
        None => return Err(Error::Decode("không nhận ra định dạng ảnh".into())),
    }

    let mut decoder_limits = Limits::default();
    decoder_limits.max_alloc = Some(limits.max_alloc);
    reader.limits(decoder_limits);

    let mut decoder = reader.into_decoder().map_err(|e| Error::Decode(e.to_string()))?;
    let (width, height) = decoder.dimensions();
    if width == 0 || height == 0 {
        return Err(Error::Decode("ảnh rỗng".into()));
    }
    if u64::from(width) * u64::from(height) > limits.max_pixels {
        return Err(Error::TooLarge { width, height, max_pixels: limits.max_pixels });
    }

    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(decoder).map_err(|e| Error::Decode(e.to_string()))?;
    img.apply_orientation(orientation);

    Ok(if img.color().has_alpha() { flatten_on_white(&img) } else { img.into_rgb8() })
}

fn flatten_on_white(img: &DynamicImage) -> RgbImage {
    let rgba = img.to_rgba8();
    let mut out = RgbImage::new(rgba.width(), rgba.height());
    for (dst, src) in out.pixels_mut().zip(rgba.pixels()) {
        let a = u16::from(src[3]);
        for c in 0..3 {
            dst[c] = ((u16::from(src[c]) * a + 255 * (255 - a) + 127) / 255) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageEncoder, Rgba, RgbaImage, codecs::png::PngEncoder};

    fn png_bytes(img: &RgbaImage) -> Vec<u8> {
        let mut buf = Vec::new();
        PngEncoder::new(&mut buf)
            .write_image(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgba8)
            .unwrap();
        buf
    }

    #[test]
    fn rejects_garbage() {
        assert!(matches!(decode(b"not an image at all", &DecodeLimits::default()), Err(Error::Decode(_))));
    }

    #[test]
    fn rejects_too_many_pixels() {
        let bytes = png_bytes(&RgbaImage::new(100, 100));
        let limits = DecodeLimits { max_pixels: 50 * 50, ..Default::default() };
        assert!(matches!(decode(&bytes, &limits), Err(Error::TooLarge { .. })));
    }

    #[test]
    fn transparent_pixels_become_white() {
        let mut img = RgbaImage::new(2, 1);
        img.put_pixel(0, 0, Rgba([10, 20, 30, 0]));
        img.put_pixel(1, 0, Rgba([10, 20, 30, 255]));
        let rgb = decode(&png_bytes(&img), &DecodeLimits::default()).unwrap();
        assert_eq!(rgb.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(rgb.get_pixel(1, 0).0, [10, 20, 30]);
    }
}
