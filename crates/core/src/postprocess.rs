//! Turn the low-resolution model mask into a clean full-resolution cutout.
//!
//! 1. [`upscale_alpha`]: model mask -> original size.
//! 2. [`refine_alpha`]: snap near-black / near-white values to 0 / 255 to remove haze.
//! 3. [`estimate_foreground`]: color decontamination. Edge pixels are a mix of subject and
//!    old background; we estimate the pure subject color so the cutout carries no halo of
//!    the old background when placed on a new one. Method: "blur fusion" from
//!    Forte & Pitié, *Approximate Fast Foreground Colour Estimation* (ICIP 2021).
//! 4. [`compose_rgba`] / [`compose_over`]: final RGBA or RGB on a solid color.

use image::{GrayImage, ImageBuffer, Luma, Rgb, RgbImage, RgbaImage};
use rayon::prelude::*;

use crate::{Pixels, Result, preprocess::resize_gray};

pub fn upscale_alpha<C: Pixels>(
    mask: &ImageBuffer<Luma<u8>, C>,
    width: u32,
    height: u32,
) -> Result<GrayImage> {
    if mask.dimensions() == (width, height) {
        return Ok(GrayImage::from_vec(width, height, mask.as_raw().to_vec())
            .expect("same dimensions as the source"));
    }
    resize_gray(mask, width, height)
}

/// Values at or below `low` become 0 and at or above `high` become 255; the band in between
/// is stretched linearly so soft edges (hair) keep their gradient.
pub fn refine_alpha(alpha: &mut GrayImage, low: u8, high: u8) {
    if low >= high {
        return;
    }
    let lut: [u8; 256] = std::array::from_fn(|v| {
        let v = v as u8;
        if v <= low {
            0
        } else if v >= high {
            255
        } else {
            (((u32::from(v - low)) * 255 + u32::from(high - low) / 2) / u32::from(high - low)) as u8
        }
    });
    for p in alpha.iter_mut() {
        *p = lut[*p as usize];
    }
}

/// Estimate the pure foreground color for every pixel (blur fusion, two passes: a large
/// radius to reach far into the subject, then a small one for detail). Pixels with alpha 0
/// or 255 are not changed by the estimate's final formula in practice, so only the edge band
/// differs from the input.
pub fn estimate_foreground<I: Pixels, A: Pixels>(
    img: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
    large_radius: usize,
    small_radius: usize,
) -> RgbImage {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let a: Vec<f32> = alpha.iter().map(|&v| f32::from(v) / 255.0).collect();
    // blur(alpha) is the same for the three channels, and blur(1 - alpha) = 1 - blur(alpha)
    // because the box filter is normalized, so one blur per radius covers both weights
    let blur_a_large = box_blur(&a, w, h, large_radius);
    let blur_a_small = box_blur(&a, w, h, small_radius);

    let mut out = RgbImage::new(img.width(), img.height());
    // one channel at a time keeps peak memory at a handful of f32 planes
    for c in 0..3 {
        let i_c: Vec<f32> = img
            .as_raw()
            .iter()
            .skip(c)
            .step_by(3)
            .map(|&v| f32::from(v) / 255.0)
            .collect();
        let (f1, b1) = blur_fusion(&i_c, &i_c, &i_c, &a, &blur_a_large, w, h, large_radius);
        let (f2, _) = blur_fusion(&i_c, &f1, &b1, &a, &blur_a_small, w, h, small_radius);
        for (px, f) in out.as_mut().iter_mut().skip(c).step_by(3).zip(f2) {
            *px = (f * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// [`estimate_foreground`] with the radii the pipeline uses, scaled to the image: 1/40 and
/// 1/600 of the longer side (at least 8 and 2 pixels).
pub fn decontaminate<I: Pixels, A: Pixels>(
    img: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
) -> RgbImage {
    let side = img.width().max(img.height()) as usize;
    estimate_foreground(img, alpha, (side / 40).max(8), (side / 600).max(2))
}

/// One blur-fusion step: F' = F_blur + a (I - a F_blur - (1 - a) B_blur), where
/// F_blur = blur(F a) / blur(a) and B_blur = blur(B (1 - a)) / blur(1 - a).
#[allow(clippy::too_many_arguments)]
fn blur_fusion(
    i: &[f32],
    f: &[f32],
    b: &[f32],
    a: &[f32],
    blur_a: &[f32],
    w: usize,
    h: usize,
    r: usize,
) -> (Vec<f32>, Vec<f32>) {
    const EPS: f32 = 1e-5;
    let fa: Vec<f32> = f.par_iter().zip(a).map(|(f, a)| f * a).collect();
    let bi: Vec<f32> = b.par_iter().zip(a).map(|(b, a)| b * (1.0 - a)).collect();
    let blur_fa = box_blur(&fa, w, h, r);
    let blur_bi = box_blur(&bi, w, h, r);

    (0..i.len())
        .into_par_iter()
        .map(|k| {
            let ak = a[k];
            let fb = blur_fa[k] / (blur_a[k] + EPS);
            let bb = blur_bi[k] / (1.0 - blur_a[k] + EPS);
            let f_new = fb + ak * (i[k] - ak * fb - (1.0 - ak) * bb);
            (f_new.clamp(0.0, 1.0), bb.clamp(0.0, 1.0))
        })
        .unzip()
}

/// Separable mean filter with window (2r+1), edges normalized by the clipped window size.
/// Both passes are sliding sums (O(1) per pixel whatever the radius) over contiguous memory.
fn box_blur(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; src.len()];
    tmp.par_chunks_mut(w)
        .zip(src.par_chunks(w))
        .for_each(|(dst, row)| blur_row(row, dst, r));
    let mut out = vec![0.0f32; src.len()];
    blur_columns(&tmp, &mut out, w, h, r);
    out
}

fn blur_row(src: &[f32], dst: &mut [f32], r: usize) {
    let n = src.len();
    let (mut lo, mut hi, mut acc) = (0usize, 0usize, 0.0f64);
    for (x, out) in dst.iter_mut().enumerate() {
        let (want_lo, want_hi) = (x.saturating_sub(r), (x + r + 1).min(n));
        while hi < want_hi {
            acc += f64::from(src[hi]);
            hi += 1;
        }
        while lo < want_lo {
            acc -= f64::from(src[lo]);
            lo += 1;
        }
        *out = (acc / (hi - lo) as f64) as f32;
    }
}

/// Vertical pass: one running sum per column, updated a whole row at a time, so memory is
/// read row by row (no transpose) and the inner loops vectorize. Columns are cut into strips
/// that run on separate threads; each strip writes a small buffer that is copied back.
fn blur_columns(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    const STRIP: usize = 256;
    let strips: Vec<(usize, Vec<f32>)> = (0..w)
        .step_by(STRIP)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|x0| {
            let sw = STRIP.min(w - x0);
            let mut out = vec![0.0f32; sw * h];
            let mut acc = vec![0.0f64; sw];
            let (mut lo, mut hi) = (0usize, 0usize);
            for (y, out_row) in out.chunks_mut(sw).enumerate() {
                let (want_lo, want_hi) = (y.saturating_sub(r), (y + r + 1).min(h));
                while hi < want_hi {
                    for (s, v) in acc.iter_mut().zip(&src[hi * w + x0..hi * w + x0 + sw]) {
                        *s += f64::from(*v);
                    }
                    hi += 1;
                }
                while lo < want_lo {
                    for (s, v) in acc.iter_mut().zip(&src[lo * w + x0..lo * w + x0 + sw]) {
                        *s -= f64::from(*v);
                    }
                    lo += 1;
                }
                let inv = 1.0 / (hi - lo) as f64;
                for (o, s) in out_row.iter_mut().zip(&acc) {
                    *o = (s * inv) as f32;
                }
            }
            (x0, out)
        })
        .collect();

    dst.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x0, strip) in &strips {
            let sw = strip.len() / h;
            row[*x0..x0 + sw].copy_from_slice(&strip[y * sw..(y + 1) * sw]);
        }
    });
}

/// Foreground + alpha -> RGBA (transparent background). Rows run in parallel; the inner
/// loop is a plain interleave the compiler turns into shuffles.
pub fn compose_rgba<I: Pixels + Sync, A: Pixels + Sync>(
    fg: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
) -> RgbaImage {
    let w = fg.width() as usize;
    let mut out = RgbaImage::new(fg.width(), fg.height());
    if w == 0 {
        return out;
    }
    out.par_chunks_mut(w * 4)
        .zip(fg.par_chunks(w * 3))
        .zip(alpha.par_chunks(w))
        .for_each(|((dst, src), a)| {
            for ((d, s), &a) in dst
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<3>().0)
                .zip(a)
            {
                *d = [s[0], s[1], s[2], a];
            }
        });
    out
}

/// x / 255 rounded, exact for x <= 255 * 255, without a division (vectorizes).
#[inline]
fn div255(x: u32) -> u32 {
    let x = x + 128;
    (x + (x >> 8)) >> 8
}

/// Foreground over a solid color: out = fg * a + color * (1 - a), rows in parallel.
pub fn compose_over<I: Pixels + Sync, A: Pixels + Sync>(
    fg: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
    color: [u8; 3],
) -> RgbImage {
    let w = fg.width() as usize;
    let mut out = RgbImage::new(fg.width(), fg.height());
    if w == 0 {
        return out;
    }
    let color = color.map(u32::from);
    out.par_chunks_mut(w * 3)
        .zip(fg.par_chunks(w * 3))
        .zip(alpha.par_chunks(w))
        .for_each(|((dst, src), a)| {
            for ((d, s), &a) in dst
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<3>().0)
                .zip(a)
            {
                let a = u32::from(a);
                for c in 0..3 {
                    d[c] = div255(u32::from(s[c]) * a + color[c] * (255 - a)) as u8;
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    #[test]
    fn refine_snaps_extremes_and_keeps_gradient() {
        let mut a = GrayImage::from_raw(5, 1, vec![3, 10, 128, 245, 252]).unwrap();
        refine_alpha(&mut a, 5, 250);
        assert_eq!(a.as_raw()[0], 0);
        assert_eq!(a.as_raw()[4], 255);
        assert!(
            a.as_raw()[1] > 0 && a.as_raw()[1] < a.as_raw()[2] && a.as_raw()[2] < a.as_raw()[3]
        );
    }

    #[test]
    fn compose_over_blends() {
        let fg = RgbImage::from_pixel(3, 1, Rgb([200, 100, 0]));
        let alpha = GrayImage::from_raw(3, 1, vec![255, 0, 128]).unwrap();
        let out = compose_over(&fg, &alpha, [0, 0, 255]);
        assert_eq!(out.get_pixel(0, 0).0, [200, 100, 0]);
        assert_eq!(out.get_pixel(1, 0).0, [0, 0, 255]);
        assert_eq!(out.get_pixel(2, 0).0, [100, 50, 127]);
    }

    #[test]
    fn div255_is_exact_rounding() {
        for x in 0..=255 * 255 {
            assert_eq!(div255(x), (x + 127) / 255, "x = {x}");
        }
    }

    #[test]
    fn parallel_compose_matches_per_pixel_formula() {
        let fg = RgbImage::from_fn(37, 11, |x, y| {
            image::Rgb([(x * 7) as u8, (y * 23) as u8, (x * y) as u8])
        });
        let alpha = GrayImage::from_fn(37, 11, |x, y| {
            image::Luma([((x * 31 + y * 17) % 256) as u8])
        });
        let over = compose_over(&fg, &alpha, [10, 200, 90]);
        let rgba = compose_rgba(&fg, &alpha);
        for (x, y, px) in over.enumerate_pixels() {
            let (s, a) = (fg.get_pixel(x, y).0, u32::from(alpha.get_pixel(x, y).0[0]));
            let want: [u8; 3] = std::array::from_fn(|c| {
                ((u32::from(s[c]) * a + [10u32, 200, 90][c] * (255 - a) + 127) / 255) as u8
            });
            assert_eq!(px.0, want);
            assert_eq!(rgba.get_pixel(x, y).0, [s[0], s[1], s[2], a as u8]);
        }
    }

    #[test]
    fn compose_rgba_copies_alpha() {
        let fg = RgbImage::from_pixel(2, 1, Rgb([1, 2, 3]));
        let alpha = GrayImage::from_raw(2, 1, vec![7, 9]).unwrap();
        let out = compose_rgba(&fg, &alpha);
        assert_eq!(out.get_pixel(1, 0).0, [1, 2, 3, 9]);
    }

    #[test]
    fn box_blur_matches_naive() {
        let (w, h, r) = (13usize, 9usize, 3usize);
        let src: Vec<f32> = (0..w * h)
            .map(|i| ((i * 37 + 11) % 101) as f32 / 100.0)
            .collect();
        let fast = box_blur(&src, w, h, r);
        for y in 0..h {
            for x in 0..w {
                let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(h));
                let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(w));
                // separable normalized blur = mean of row means over the clipped window
                let mut sum = 0.0f64;
                for yy in y0..y1 {
                    let row: f64 = (x0..x1).map(|xx| f64::from(src[yy * w + xx])).sum();
                    sum += row / (x1 - x0) as f64;
                }
                let naive = sum / (y1 - y0) as f64;
                assert!(
                    (f64::from(fast[y * w + x]) - naive).abs() < 1e-5,
                    "({x},{y})"
                );
            }
        }
    }

    #[test]
    fn box_blur_flat_stays_flat() {
        let src = vec![0.5f32; 7 * 5];
        assert!(
            box_blur(&src, 7, 5, 2)
                .iter()
                .all(|v| (v - 0.5).abs() < 1e-6)
        );
    }

    #[test]
    fn decontamination_removes_old_background_tint() {
        // left half red subject, right half green background, a soft edge column in between
        let (w, h) = (40, 8);
        let alpha = GrayImage::from_fn(w, h, |x, _| {
            Luma([if x < 19 {
                255
            } else if x == 19 {
                128
            } else {
                0
            }])
        });
        let img = RgbImage::from_fn(w, h, |x, _| match x {
            0..19 => Rgb([220, 0, 0]),
            19 => Rgb([110, 110, 0]), // half red, half green
            _ => Rgb([0, 220, 0]),
        });
        let fg = estimate_foreground(&img, &alpha, 10, 2);
        let edge = fg.get_pixel(19, 4).0;
        assert!(edge[0] > 180 && edge[1] < 40, "edge still tinted: {edge:?}");
    }
}
