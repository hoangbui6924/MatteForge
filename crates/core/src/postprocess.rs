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

use crate::{
    Pixels, Result,
    color::{Space, TABLES},
    preprocess::resize_gray,
};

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
///
/// Each pass is one streaming sweep down the image ([`fusion_pass`]): the box blurs of
/// F·a, B·(1-a) and a, and the fusion formula, are computed together, row by row, so the
/// only full-size buffer is the 6 floats per pixel the first pass hands to the second. The
/// earlier version stored every blur as a separate float image (about 600 bytes of memory
/// traffic per pixel against about 100 now), and several calls at once then saturated the
/// memory bus instead of using the cores.
pub fn estimate_foreground<I: Pixels, A: Pixels>(
    img: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
    large_radius: usize,
    small_radius: usize,
) -> RgbImage {
    estimate_foreground_in(img, alpha, large_radius, small_radius, Space::Srgb)
}

/// [`estimate_foreground`] in the chosen color [`Space`]. In linear light the mixing model
/// I = a F + (1 - a) B is physically right (light adds up); the colors are read through the
/// sRGB -> linear table and the result is encoded back to sRGB.
pub fn estimate_foreground_in<I: Pixels, A: Pixels>(
    img: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
    large_radius: usize,
    small_radius: usize,
    space: Space,
) -> RgbImage {
    let t = &*TABLES;
    let lut = match space {
        Space::Srgb => &UNIT,
        Space::Linear => &t.to_linear,
    };
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return RgbImage::new(img.width(), img.height());
    }
    let (pixels, a) = (&img.as_raw()[..w * h * 3], &alpha.as_raw()[..w * h]);
    // pass 1 starts from F = B = I and keeps both estimates: [F r, F g, F b, B r, B g, B b],
    // left in its strips (the second pass reads them there: no full-size copy)
    let first = fusion_pass(
        &FromImage(pixels, lut),
        (pixels, lut),
        a,
        (w, h),
        large_radius,
        6,
        |o, f, b| {
            o[..3].copy_from_slice(&f);
            o[3..].copy_from_slice(&b);
        },
    );
    // pass 2 refines F only and writes the final 8-bit color
    let fg = fusion_pass(
        &first,
        (pixels, lut),
        a,
        (w, h),
        small_radius,
        3,
        |o, f, _| {
            for (o, f) in o.iter_mut().zip(f) {
                *o = match space {
                    Space::Srgb => (f * 255.0).round().clamp(0.0, 255.0) as u8,
                    Space::Linear => t.encode(f),
                };
            }
        },
    );
    RgbImage::from_raw(img.width(), img.height(), fg.into_image()).expect("w * h * 3 bytes")
}

/// [`estimate_foreground`] with the radii the pipeline uses, scaled to the image: 1/40 and
/// 1/600 of the longer side (at least 8 and 2 pixels).
pub fn decontaminate<I: Pixels, A: Pixels>(
    img: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
) -> RgbImage {
    decontaminate_in(img, alpha, Space::Srgb)
}

/// [`decontaminate`] in the chosen color [`Space`].
pub fn decontaminate_in<I: Pixels, A: Pixels>(
    img: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
    space: Space,
) -> RgbImage {
    let side = img.width().max(img.height()) as usize;
    estimate_foreground_in(img, alpha, (side / 40).max(8), (side / 600).max(2), space)
}

/// v / 255 for every byte value, so 8-bit pixels and alpha are read without a float division.
const UNIT: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = i as f32 / 255.0;
        i += 1;
    }
    t
};

/// Where a fusion pass reads the current foreground and background estimates of pixel
/// (`x`, `y`), whose row-major index is `k`; each channel in 0..=1.
trait Estimate: Sync {
    fn at(&self, y: usize, x: usize, k: usize) -> ([f32; 3], [f32; 3]);
}

/// First pass: both estimates are the image itself, read through a byte -> 0..=1 table.
struct FromImage<'a>(&'a [u8], &'a [f32; 256]);

impl Estimate for FromImage<'_> {
    #[inline]
    fn at(&self, _y: usize, _x: usize, k: usize) -> ([f32; 3], [f32; 3]) {
        let (p, lut) = (&self.0[k * 3..k * 3 + 3], self.1);
        let i = [lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize]];
        (i, i)
    }
}

/// Output of a fusion pass: `per_px` values per pixel, kept in the vertical strips that
/// computed them (strip `i` holds columns `i * width ..`, row-major inside the strip).
struct Strips<O> {
    width: usize,
    height: usize,
    per_px: usize,
    parts: Vec<Vec<O>>,
}

impl<O: Copy + Default + Send + Sync> Strips<O> {
    /// Row-major image (one strip: no copy).
    fn into_image(mut self) -> Vec<O> {
        if self.parts.len() == 1 {
            return self.parts.pop().unwrap_or_default();
        }
        let total: usize = self.parts.iter().map(Vec::len).sum();
        let row_len = total / self.height.max(1);
        let mut out = vec![O::default(); total];
        out.par_chunks_mut(row_len.max(1))
            .enumerate()
            .for_each(|(y, row)| {
                let mut at = 0;
                for part in &self.parts {
                    let len = part.len() / self.height;
                    row[at..at + len].copy_from_slice(&part[y * len..(y + 1) * len]);
                    at += len;
                }
            });
        out
    }
}

/// Second pass: the six floats per pixel the first pass wrote, read in its strips.
impl Estimate for Strips<f32> {
    #[inline]
    fn at(&self, y: usize, x: usize, _k: usize) -> ([f32; 3], [f32; 3]) {
        let s = x / self.width;
        let part = &self.parts[s];
        let w = part.len() / (self.height * self.per_px);
        let i = (y * w + x - s * self.width) * self.per_px;
        let p = &part[i..i + 6];
        ([p[0], p[1], p[2]], [p[3], p[4], p[5]])
    }
}

/// Channels blurred together: F·a (3), B·(1-a) (3) and a.
const CH: usize = 7;

/// One blur-fusion step over the whole image (`img`: the 8-bit pixels and the table that
/// turns a byte into the 0..=1 value the arithmetic uses):
/// F' = F_blur + a (I - a F_blur - (1 - a) B_blur), with F_blur = blur(F a) / blur(a) and
/// B_blur = blur(B (1 - a)) / blur(1 - a), where blur is a (2r+1)² mean filter whose window
/// is clipped at the borders. `emit` writes F' and B_blur (both clamped to 0..=1) into the
/// `per_px` output values of a pixel.
///
/// The image is cut into vertical strips, one per thread of the current rayon pool (a single
/// strip when the caller runs on a one-thread pool); the result stays in those strips.
#[allow(clippy::too_many_arguments)]
fn fusion_pass<E: Estimate, O: Copy + Default + Send + Sync>(
    est: &E,
    img: (&[u8], &[f32; 256]),
    alpha: &[u8],
    (w, h): (usize, usize),
    r: usize,
    per_px: usize,
    emit: impl Fn(&mut [O], [f32; 3], [f32; 3]) + Sync,
) -> Strips<O> {
    // strips narrower than 64 pixels would spend most of their time on the halo
    let n = rayon::current_num_threads().clamp(1, w.div_ceil(64));
    let sw = w.div_ceil(n);
    let parts: Vec<Vec<O>> = (0..w)
        .step_by(sw)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|x0| {
            let x1 = (x0 + sw).min(w);
            fusion_strip(est, img, alpha, (w, h), r, (x0, x1), per_px, &emit)
        })
        .collect();
    Strips {
        width: sw,
        height: h,
        per_px,
        parts,
    }
}

/// [`fusion_pass`] for the columns `x0..x1`. A running sum per column and channel moves down
/// the image: each row enters it once (when it comes within `r` rows) and leaves it once,
/// and its horizontal means are recomputed when it leaves rather than stored, so the working
/// set is a few rows wide.
#[allow(clippy::too_many_arguments)]
fn fusion_strip<E: Estimate, O: Copy + Default>(
    est: &E,
    (img, lut): (&[u8], &[f32; 256]),
    alpha: &[u8],
    (w, h): (usize, usize),
    r: usize,
    (x0, x1): (usize, usize),
    per_px: usize,
    emit: &impl Fn(&mut [O], [f32; 3], [f32; 3]),
) -> Vec<O> {
    const EPS: f32 = 1e-5;
    let sw = x1 - x0;
    let mut out = vec![O::default(); sw * h * per_px];
    let mut prefix = vec![0.0f64; CH * ((x1 + r).min(w) - x0.saturating_sub(r) + 1)];
    let mut means = vec![0.0f64; CH * sw];
    let mut cols = vec![0.0f64; CH * sw];
    let (mut lo, mut hi) = (0usize, 0usize);
    for y in 0..h {
        let (want_lo, want_hi) = (y.saturating_sub(r), (y + r + 1).min(h));
        while hi < want_hi {
            row_means(est, alpha, w, r, hi, (x0, x1), &mut prefix, &mut means);
            for (s, m) in cols.iter_mut().zip(&means) {
                *s += m;
            }
            hi += 1;
        }
        while lo < want_lo {
            row_means(est, alpha, w, r, lo, (x0, x1), &mut prefix, &mut means);
            for (s, m) in cols.iter_mut().zip(&means) {
                *s -= m;
            }
            lo += 1;
        }
        let inv = 1.0 / (hi - lo) as f64;
        let row = &mut out[y * sw * per_px..(y + 1) * sw * per_px];
        for (j, (o, m)) in row
            .chunks_exact_mut(per_px)
            .zip(cols.as_chunks::<CH>().0)
            .enumerate()
        {
            let k = y * w + x0 + j;
            let ak = UNIT[alpha[k] as usize];
            let blur_a = (m[6] * inv) as f32;
            let mut f = [0.0f32; 3];
            let mut b = [0.0f32; 3];
            for c in 0..3 {
                let i = lut[img[k * 3 + c] as usize];
                let fb = (m[c] * inv) as f32 / (blur_a + EPS);
                let bb = (m[3 + c] * inv) as f32 / (1.0 - blur_a + EPS);
                f[c] = (fb + ak * (i - ak * fb - (1.0 - ak) * bb)).clamp(0.0, 1.0);
                b[c] = bb.clamp(0.0, 1.0);
            }
            emit(o, f, b);
        }
    }
    out
}

/// Horizontal (2r+1) means of the [`CH`] blurred channels of row `y`, for the columns
/// `x0..x1`, through a prefix sum over `x0 - r .. x1 + r` (clipped to the image).
#[allow(clippy::too_many_arguments)]
fn row_means<E: Estimate>(
    est: &E,
    alpha: &[u8],
    w: usize,
    r: usize,
    y: usize,
    (x0, x1): (usize, usize),
    prefix: &mut [f64],
    means: &mut [f64],
) {
    let (xs, xe) = (x0.saturating_sub(r), (x1 + r).min(w));
    let mut acc = [0.0f64; CH];
    prefix[..CH].fill(0.0);
    for (dst, x) in prefix[CH..].as_chunks_mut::<CH>().0.iter_mut().zip(xs..xe) {
        let k = y * w + x;
        let a = UNIT[alpha[k] as usize];
        let (f, b) = est.at(y, x, k);
        let v = [
            f[0] * a,
            f[1] * a,
            f[2] * a,
            b[0] * (1.0 - a),
            b[1] * (1.0 - a),
            b[2] * (1.0 - a),
            a,
        ];
        for (s, v) in acc.iter_mut().zip(v) {
            *s += f64::from(v);
        }
        *dst = acc;
    }
    for (m, x) in means.as_chunks_mut::<CH>().0.iter_mut().zip(x0..x1) {
        let (lo, hi) = (x.saturating_sub(r), (x + r + 1).min(w));
        let inv = 1.0 / (hi - lo) as f64;
        let (pl, ph) = ((lo - xs) * CH, (hi - xs) * CH);
        for c in 0..CH {
            m[c] = (prefix[ph + c] - prefix[pl + c]) * inv;
        }
    }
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
    compose_over_in(fg, alpha, color, Space::Srgb)
}

/// [`compose_over`] in the chosen color [`Space`]. In linear light each channel goes through
/// the 8-bit -> 16-bit linear table, is mixed in integers and comes back through the 64 KiB
/// linear -> sRGB table: no floating point and no power function per pixel.
pub fn compose_over_in<I: Pixels + Sync, A: Pixels + Sync>(
    fg: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
    color: [u8; 3],
    space: Space,
) -> RgbImage {
    if space == Space::Linear {
        return compose_over_linear(fg, alpha, color);
    }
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

fn compose_over_linear<I: Pixels + Sync, A: Pixels + Sync>(
    fg: &ImageBuffer<Rgb<u8>, I>,
    alpha: &ImageBuffer<Luma<u8>, A>,
    color: [u8; 3],
) -> RgbImage {
    let t = &*TABLES;
    let w = fg.width() as usize;
    let mut out = RgbImage::new(fg.width(), fg.height());
    if w == 0 {
        return out;
    }
    let bg = color.map(|c| u32::from(t.to_linear16[usize::from(c)]));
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
                    let lin = u32::from(t.to_linear16[usize::from(s[c])]);
                    // (65535 * 255 + 127) / 255 <= 65535, so the index stays in the table
                    d[c] = t.to_srgb[((lin * a + bg[c] * (255 - a) + 127) / 255) as usize];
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
    fn linear_compose_mixes_light() {
        let fg = RgbImage::from_pixel(3, 1, Rgb([255, 255, 0]));
        let alpha = GrayImage::from_raw(3, 1, vec![255, 0, 128]).unwrap();
        let out = compose_over_in(&fg, &alpha, [0, 0, 0], Space::Linear);
        assert_eq!(out.get_pixel(0, 0).0, [255, 255, 0]);
        assert_eq!(out.get_pixel(1, 0).0, [0, 0, 0]);
        // half of white's light over black is sRGB 188 (gamma blending gives 128)
        let mid = out.get_pixel(2, 0).0;
        assert!(mid[0].abs_diff(188) <= 1 && mid[2] == 0, "{mid:?}");
    }

    #[test]
    fn linear_decontamination_also_removes_the_tint() {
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
        // the edge pixel mixes red and green light half and half
        let img = RgbImage::from_fn(w, h, |x, _| match x {
            0..19 => Rgb([220, 0, 0]),
            19 => Rgb([162, 162, 0]),
            _ => Rgb([0, 220, 0]),
        });
        let fg = estimate_foreground_in(&img, &alpha, 10, 2, Space::Linear);
        let edge = fg.get_pixel(19, 4).0;
        assert!(edge[0] > 180 && edge[1] < 40, "edge still tinted: {edge:?}");
        // flat areas come back unchanged through the two tables
        assert_eq!(fg.get_pixel(2, 4).0, [220, 0, 0]);
    }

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

    /// Straight transcription of the blur-fusion formulas (per channel, a naive clipped box
    /// blur per pixel), to check the fused streaming version against.
    fn naive_foreground(img: &RgbImage, alpha: &GrayImage, r1: usize, r2: usize) -> RgbImage {
        let (w, h) = (img.width() as usize, img.height() as usize);
        let blur = |src: &[f32], r: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(h));
                    let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(w));
                    let mut s = 0.0f64;
                    for yy in y0..y1 {
                        for xx in x0..x1 {
                            s += f64::from(src[yy * w + xx]);
                        }
                    }
                    out[y * w + x] = (s / ((y1 - y0) * (x1 - x0)) as f64) as f32;
                }
            }
            out
        };
        let a: Vec<f32> = alpha.iter().map(|&v| f32::from(v) / 255.0).collect();
        let step = |i: &[f32], f: &[f32], b: &[f32], r: usize| -> (Vec<f32>, Vec<f32>) {
            let ba = blur(&a, r);
            let fa: Vec<f32> = f.iter().zip(&a).map(|(f, a)| f * a).collect();
            let bi: Vec<f32> = b.iter().zip(&a).map(|(b, a)| b * (1.0 - a)).collect();
            let (bfa, bbi) = (blur(&fa, r), blur(&bi, r));
            (0..w * h)
                .map(|k| {
                    let fb = bfa[k] / (ba[k] + 1e-5);
                    let bb = bbi[k] / (1.0 - ba[k] + 1e-5);
                    let f = fb + a[k] * (i[k] - a[k] * fb - (1.0 - a[k]) * bb);
                    (f.clamp(0.0, 1.0), bb.clamp(0.0, 1.0))
                })
                .unzip()
        };
        let mut out = RgbImage::new(img.width(), img.height());
        for c in 0..3 {
            let i: Vec<f32> = img.pixels().map(|p| f32::from(p[c]) / 255.0).collect();
            let (f1, b1) = step(&i, &i, &i, r1);
            let (f2, _) = step(&i, &f1, &b1, r2);
            for (p, f) in out.pixels_mut().zip(f2) {
                p[c] = (f * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        out
    }

    fn noisy_scene(w: u32, h: u32) -> (RgbImage, GrayImage) {
        let img = RgbImage::from_fn(w, h, |x, y| {
            Rgb([(x * 7 + y * 3) as u8, (y * 11) as u8, ((x * y) % 251) as u8])
        });
        let alpha = GrayImage::from_fn(w, h, |x, y| {
            let d = (x as i32 - w as i32 / 2).pow(2) + (y as i32 - h as i32 / 2).pow(2);
            Luma([(255 - (d / 3).min(255) + ((x * 31 + y * 17) % 7) as i32).clamp(0, 255) as u8])
        });
        (img, alpha)
    }

    #[test]
    fn fused_foreground_matches_naive_formula() {
        let (img, alpha) = noisy_scene(300, 37); // wide enough for four 75-pixel strips
        let want = naive_foreground(&img, &alpha, 9, 2);
        // one strip (single-thread pool) and several strips (four threads) give the same image
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let got = pool.install(|| estimate_foreground(&img, &alpha, 9, 2));
            for (g, n) in got.as_raw().iter().zip(want.as_raw()) {
                assert!(g.abs_diff(*n) <= 1, "{threads} threads: {g} vs {n}");
            }
        }
    }

    #[test]
    fn radius_larger_than_the_image_is_fine() {
        let (img, alpha) = noisy_scene(9, 5);
        let want = naive_foreground(&img, &alpha, 40, 12);
        let got = estimate_foreground(&img, &alpha, 40, 12);
        for (g, n) in got.as_raw().iter().zip(want.as_raw()) {
            assert!(g.abs_diff(*n) <= 1);
        }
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
