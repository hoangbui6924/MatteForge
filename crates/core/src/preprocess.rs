//! Shrink the image to the model's input size and turn it into a normalized NCHW tensor.

use fast_image_resize::{
    self as fr, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image, ImageRef},
};
use image::{GrayImage, ImageBuffer, Luma, Rgb, RgbImage};
use ndarray::Array4;

use crate::{Error, Pixels, Result};

/// ImageNet statistics, the normalization BiRefNet was trained with.
pub const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const STD: [f32; 3] = [0.229, 0.224, 0.225];

fn options() -> ResizeOptions {
    // Convolution filters adapt to the scale factor, so this is a proper area-aware downscale
    ResizeOptions::new().resize_alg(ResizeAlg::Convolution(fr::FilterType::Bilinear))
}

/// SIMD resize of an RGB8 image (AVX2 / SSE4.1 / NEON picked at runtime by fast_image_resize).
pub fn resize_rgb<C: Pixels>(
    img: &ImageBuffer<Rgb<u8>, C>,
    width: u32,
    height: u32,
) -> Result<RgbImage> {
    let src = ImageRef::new(img.width(), img.height(), img.as_raw(), PixelType::U8x3)
        .map_err(Error::image)?;
    let mut dst = Image::new(width, height, PixelType::U8x3);
    Resizer::new()
        .resize(&src, &mut dst, &options())
        .map_err(Error::image)?;
    RgbImage::from_raw(width, height, dst.into_vec())
        .ok_or_else(|| Error::Image("sai kích thước bộ đệm".into()))
}

/// Same as [`resize_rgb`] for a single-channel mask.
pub fn resize_gray<C: Pixels>(
    img: &ImageBuffer<Luma<u8>, C>,
    width: u32,
    height: u32,
) -> Result<GrayImage> {
    let src = ImageRef::new(img.width(), img.height(), img.as_raw(), PixelType::U8)
        .map_err(Error::image)?;
    let mut dst = Image::new(width, height, PixelType::U8);
    Resizer::new()
        .resize(&src, &mut dst, &options())
        .map_err(Error::image)?;
    GrayImage::from_raw(width, height, dst.into_vec())
        .ok_or_else(|| Error::Image("sai kích thước bộ đệm".into()))
}

/// RGB8 (already at model size) -> [1, 3, H, W] float tensor, normalized with [`MEAN`] / [`STD`].
pub fn to_tensor<C: Pixels>(img: &ImageBuffer<Rgb<u8>, C>) -> Array4<f32> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let plane = w * h;
    let mut tensor = Array4::<f32>::zeros((1, 3, h, w));
    let buf = tensor.as_slice_mut().expect("fresh array is contiguous");

    // per-channel scale/offset so the inner loop is a single multiply-add
    let scale: [f32; 3] = std::array::from_fn(|c| 1.0 / (255.0 * STD[c]));
    let offset: [f32; 3] = std::array::from_fn(|c| -MEAN[c] / STD[c]);

    let (r, rest) = buf.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    for (i, px) in img.as_raw().as_chunks::<3>().0.iter().enumerate() {
        r[i] = f32::from(px[0]) * scale[0] + offset[0];
        g[i] = f32::from(px[1]) * scale[1] + offset[1];
        b[i] = f32::from(px[2]) * scale[2] + offset[2];
    }
    tensor
}

/// Full preprocessing: resize to `size` x `size`, then [`to_tensor`].
pub fn preprocess<C: Pixels>(img: &ImageBuffer<Rgb<u8>, C>, size: u32) -> Result<Array4<f32>> {
    let small = resize_rgb(img, size, size)?;
    Ok(to_tensor(&small))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_shape_and_range() {
        let img = RgbImage::from_fn(640, 480, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let t = preprocess(&img, 256).unwrap();
        assert_eq!(t.shape(), &[1, 3, 256, 256]);
        let (lo, hi) = t
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        // (0 - 0.485) / 0.229 = -2.12 ... (1 - 0.406) / 0.225 = 2.64
        assert!(lo >= -2.2 && hi <= 2.7, "range {lo}..{hi}");
    }

    #[test]
    fn normalization_matches_formula() {
        let img = RgbImage::from_pixel(1, 1, image::Rgb([255, 0, 128]));
        let t = to_tensor(&img);
        let expect = |v: f32, c: usize| (v / 255.0 - MEAN[c]) / STD[c];
        assert!((t[[0, 0, 0, 0]] - expect(255.0, 0)).abs() < 1e-5);
        assert!((t[[0, 1, 0, 0]] - expect(0.0, 1)).abs() < 1e-5);
        assert!((t[[0, 2, 0, 0]] - expect(128.0, 2)).abs() < 1e-5);
    }

    #[test]
    fn resize_gray_keeps_flat_value() {
        let m = GrayImage::from_pixel(100, 50, image::Luma([200]));
        let up = resize_gray(&m, 400, 200).unwrap();
        assert_eq!(up.dimensions(), (400, 200));
        assert!(up.pixels().all(|p| p[0] == 200));
    }
}
