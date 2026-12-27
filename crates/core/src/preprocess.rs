//! Shrink the image to the model's input size and turn it into a normalized NCHW tensor.

use fast_image_resize::{
    self as fr, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image, ImageRef},
};
use image::{GrayImage, ImageBuffer, Luma, Rgb, RgbImage};
use ndarray::Array4;
use rayon::prelude::*;

use crate::{
    Error, Pixels, Result,
    color::{Space, TABLES},
};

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

/// [`resize_rgb`] in the chosen color [`Space`]. In linear light the image is first mapped to
/// 16-bit linear values (in parallel, through a 256-entry table), resized as U16x3, and
/// mapped back to 8-bit sRGB through a 65 536-entry table.
pub fn resize_rgb_in<C: Pixels>(
    img: &ImageBuffer<Rgb<u8>, C>,
    width: u32,
    height: u32,
    space: Space,
) -> Result<RgbImage> {
    if space == Space::Srgb {
        return resize_rgb(img, width, height);
    }
    let t = &*TABLES;
    let (w, h) = img.dimensions();
    let mut linear = Image::new(w, h, PixelType::U16x3);
    let row = w as usize * 3;
    if row > 0 {
        linear
            .buffer_mut()
            .par_chunks_mut(row * 2)
            .zip(img.as_raw().par_chunks(row))
            .for_each(|(dst, src)| {
                for (d, &s) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                    *d = t.to_linear16[usize::from(s)].to_ne_bytes();
                }
            });
    }
    let mut small = Image::new(width, height, PixelType::U16x3);
    Resizer::new()
        .resize(&linear, &mut small, &options())
        .map_err(Error::image)?;
    drop(linear);
    let out: Vec<u8> = small
        .buffer()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| t.to_srgb[usize::from(u16::from_ne_bytes(*b))])
        .collect();
    RgbImage::from_raw(width, height, out)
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
    preprocess_in(img, size, Space::Srgb)
}

/// [`preprocess`] with the resize done in the chosen color [`Space`]. The tensor itself is
/// always built from sRGB values, which is what the model was trained on.
pub fn preprocess_in<C: Pixels>(
    img: &ImageBuffer<Rgb<u8>, C>,
    size: u32,
    space: Space,
) -> Result<Array4<f32>> {
    let small = resize_rgb_in(img, size, size, space)?;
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
    fn linear_resize_keeps_flat_colors_and_brightens_fine_stripes() {
        let flat = RgbImage::from_pixel(64, 32, image::Rgb([200, 30, 90]));
        let small = resize_rgb_in(&flat, 16, 8, Space::Linear).unwrap();
        assert!(small.pixels().all(|p| p.0 == [200, 30, 90]));

        // one-pixel black / white stripes: half the light, which sRGB stores as 188, not 128
        let stripes = RgbImage::from_fn(64, 8, |x, _| {
            image::Rgb([if x % 2 == 0 { 0 } else { 255 }; 3])
        });
        let lin = resize_rgb_in(&stripes, 8, 1, Space::Linear).unwrap();
        let gam = resize_rgb_in(&stripes, 8, 1, Space::Srgb).unwrap();
        let mid = |img: &RgbImage| img.get_pixel(4, 0).0[0];
        assert!(mid(&lin).abs_diff(188) <= 2, "linear {}", mid(&lin));
        assert!(mid(&gam).abs_diff(128) <= 2, "srgb {}", mid(&gam));
    }

    #[test]
    fn resize_gray_keeps_flat_value() {
        let m = GrayImage::from_pixel(100, 50, image::Luma([200]));
        let up = resize_gray(&m, 400, 200).unwrap();
        assert_eq!(up.dimensions(), (400, 200));
        assert!(up.pixels().all(|p| p[0] == 200));
    }
}
