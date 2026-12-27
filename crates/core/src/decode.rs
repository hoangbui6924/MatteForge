//! Decode uploaded bytes into an upright RGB image.
//!
//! Only JPEG, PNG and WebP are accepted, whatever the file extension says: the format is
//! sniffed from the bytes, so a renamed file cannot smuggle in another decoder. With the
//! `raw` feature, anything else is handed to the camera RAW decoder ([`crate::raw`]).

use std::io::Cursor;

use image::{
    DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, RgbImage, metadata::Orientation,
};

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
        Self {
            max_pixels: 64_000_000,
            max_alloc: 1 << 30,
        }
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
        // camera RAW files are TIFF containers (CR2, NEF, ARW, DNG) or formats of their own
        #[cfg(feature = "raw")]
        _ => return crate::raw::decode_raw(bytes, limits),
        #[cfg(not(feature = "raw"))]
        Some(f) => {
            return Err(Error::Decode(format!(
                "định dạng {f:?} không được hỗ trợ (chỉ JPEG, PNG, WebP)"
            )));
        }
        #[cfg(not(feature = "raw"))]
        None => return Err(Error::Decode("không nhận ra định dạng ảnh".into())),
    }

    let mut decoder_limits = Limits::default();
    decoder_limits.max_alloc = Some(limits.max_alloc);
    reader.limits(decoder_limits);

    let mut decoder = reader
        .into_decoder()
        .map_err(|e| Error::Decode(e.to_string()))?;
    let (width, height) = decoder.dimensions();
    if width == 0 || height == 0 {
        return Err(Error::Decode("ảnh rỗng".into()));
    }
    if u64::from(width) * u64::from(height) > limits.max_pixels {
        return Err(Error::TooLarge {
            width,
            height,
            max_pixels: limits.max_pixels,
        });
    }

    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(decoder).map_err(|e| Error::Decode(e.to_string()))?;
    img.apply_orientation(orientation);

    Ok(if img.color().has_alpha() {
        flatten_on_white(&img)
    } else {
        img.into_rgb8()
    })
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
            .write_image(
                img.as_raw(),
                img.width(),
                img.height(),
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
        buf
    }

    #[test]
    fn rejects_garbage() {
        assert!(matches!(
            decode(b"not an image at all", &DecodeLimits::default()),
            Err(Error::Decode(_))
        ));
    }

    #[test]
    fn rejects_too_many_pixels() {
        let bytes = png_bytes(&RgbaImage::new(100, 100));
        let limits = DecodeLimits {
            max_pixels: 50 * 50,
            ..Default::default()
        };
        assert!(matches!(
            decode(&bytes, &limits),
            Err(Error::TooLarge { .. })
        ));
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

    /// JPEG with an EXIF APP1 segment carrying only the Orientation tag.
    fn jpeg_with_orientation(img: &image::RgbImage, orientation: u8) -> Vec<u8> {
        let mut jpg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 95)
            .write_image(
                img.as_raw(),
                img.width(),
                img.height(),
                image::ExtendedColorType::Rgb8,
            )
            .unwrap();
        // big-endian TIFF header, one IFD entry: tag 0x0112 (Orientation), SHORT, count 1
        let mut tiff = b"MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0".to_vec();
        tiff.extend_from_slice(&[orientation, 0, 0, 0, 0, 0, 0]);
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);
        let len = (app1.len() + 2) as u16;
        let mut out = jpg[..2].to_vec(); // SOI
        out.extend_from_slice(&[0xFF, 0xE1]);
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&app1);
        out.extend_from_slice(&jpg[2..]);
        out
    }

    #[test]
    fn exif_orientation_is_applied() {
        // 32x16: left half red, right half blue
        let img = image::RgbImage::from_fn(32, 16, |x, _| {
            if x < 16 {
                image::Rgb([255, 0, 0])
            } else {
                image::Rgb([0, 0, 255])
            }
        });
        // orientation 6 = rotate 90 degrees clockwise for display: left half ends on top
        let rgb = decode(&jpeg_with_orientation(&img, 6), &DecodeLimits::default()).unwrap();
        assert_eq!(rgb.dimensions(), (16, 32));
        let top = rgb.get_pixel(8, 4).0;
        let bottom = rgb.get_pixel(8, 27).0;
        assert!(
            top[0] > 200 && top[2] < 60,
            "top should be red, got {top:?}"
        );
        assert!(
            bottom[2] > 200 && bottom[0] < 60,
            "bottom should be blue, got {bottom:?}"
        );
        // orientation 1 leaves the image as stored
        assert_eq!(
            decode(&jpeg_with_orientation(&img, 1), &DecodeLimits::default())
                .unwrap()
                .dimensions(),
            (32, 16)
        );
    }

    #[test]
    fn grayscale_becomes_rgb() {
        let gray = image::GrayImage::from_fn(4, 3, |x, y| image::Luma([(x * 60 + y) as u8]));
        let mut buf = Vec::new();
        PngEncoder::new(&mut buf)
            .write_image(gray.as_raw(), 4, 3, image::ExtendedColorType::L8)
            .unwrap();
        let rgb = decode(&buf, &DecodeLimits::default()).unwrap();
        assert_eq!(rgb.dimensions(), (4, 3));
        for (g, px) in gray.pixels().zip(rgb.pixels()) {
            assert_eq!(px.0, [g.0[0]; 3]);
        }
    }

    #[test]
    fn png_renamed_to_jpg_is_still_read() {
        // the format is sniffed from the bytes, never taken from the file name
        let bytes = png_bytes(&RgbaImage::from_pixel(3, 2, Rgba([1, 2, 3, 255])));
        assert_eq!(
            decode(&bytes, &DecodeLimits::default())
                .unwrap()
                .dimensions(),
            (3, 2)
        );
    }

    #[test]
    fn truncated_file_is_an_error_not_a_panic() {
        // noisy pixels, so the compressed data fills most of the file
        let img = RgbaImage::from_fn(64, 64, |x, y| {
            let v = (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503)) as u8;
            Rgba([v, v.rotate_left(3), v ^ 0x5a, 255])
        });
        let bytes = png_bytes(&img);
        // every cut must come back without a panic ...
        for cut in 0..bytes.len() {
            let _ = decode(&bytes[..cut], &DecodeLimits::default());
        }
        // ... and a cut inside the header or the pixel data is an error
        for cut in [0, 8, 40, bytes.len() / 2] {
            assert!(
                decode(&bytes[..cut], &DecodeLimits::default()).is_err(),
                "cut at {cut} of {}",
                bytes.len()
            );
        }
    }
}
