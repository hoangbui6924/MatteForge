//! Camera RAW files (feature `raw`): CR2, NEF, ARW, DNG, PEF, ORF, RW2, RAF and the other
//! formats rawloader reads.
//!
//! rawloader returns the sensor data as it is: one value per photosite behind a color filter
//! array (CFA), with the camera's black and white levels, white balance and color matrix.
//! [`develop`] turns that into an 8-bit sRGB image in one parallel pass over bands of rows:
//!
//! 1. levels: (v - black) / (white - black) for the photosite's color, times the white
//!    balance (normalized to green), clipped to 1 so blown highlights stay white;
//! 2. demosaic: each missing color is the mean of the 3 x 3 neighbors of that color
//!    (bilinear for a Bayer pattern; works for any CFA, X-Trans included);
//! 3. color: camera RGB -> linear sRGB through the camera's matrix (rawloader's
//!    `xyz_to_cam`, composed with sRGB -> XYZ, rows normalized so white stays white);
//! 4. sRGB encoding through the table of [`crate::color`], then the EXIF orientation.
//!
//! This is a straightforward development, enough to feed the model and to cut out the
//! subject at full resolution; it has no noise reduction, lens correction or tone curve.

use std::{
    io::Cursor,
    panic::{AssertUnwindSafe, catch_unwind},
};

use image::{DynamicImage, RgbImage, metadata::Orientation as ExifOrientation};
use rawloader::{Orientation, RawImage, RawImageData, RawLoaderError};
use rayon::prelude::*;

use crate::{Error, Result, color::TABLES, decode::DecodeLimits};

/// File extensions of the RAW formats rawloader knows (lower case).
pub const EXTENSIONS: [&str; 22] = [
    "3fr", "ari", "arw", "cr2", "crw", "dcr", "dcs", "dng", "erf", "iiq", "kdc", "mef", "mos",
    "mrw", "nef", "nrw", "orf", "pef", "raf", "rw2", "srw", "x3f",
];

/// rawloader parses untrusted files and may panic on a malformed one: turn both its errors
/// and its panics into [`Error::Decode`].
fn guarded<T>(f: impl FnOnce() -> std::result::Result<T, RawLoaderError>) -> Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(Error::Decode(format!("RAW: {e}"))),
        Err(_) => Err(Error::Decode("tệp RAW hỏng hoặc không đọc được".into())),
    }
}

/// Decode a RAW file into an upright 8-bit sRGB image. The header is read first (without the
/// pixel data) so an oversized sensor is refused before anything large is allocated.
pub fn decode_raw(bytes: &[u8], limits: &DecodeLimits) -> Result<RgbImage> {
    let head = guarded(|| rawloader::decode_dummy(&mut Cursor::new(bytes)))?;
    let (width, height) = (head.width as u64, head.height as u64);
    if width == 0 || height == 0 {
        return Err(Error::Decode("ảnh RAW rỗng".into()));
    }
    if width * height > limits.max_pixels {
        return Err(Error::TooLarge {
            width: width as u32,
            height: height as u32,
            max_pixels: limits.max_pixels,
        });
    }
    let raw = guarded(|| rawloader::decode(&mut Cursor::new(bytes)))?;
    develop(&raw)
}

/// sRGB (D65) -> XYZ.
const SRGB_TO_XYZ: [[f32; 3]; 3] = [
    [0.412_453, 0.357_580, 0.180_423],
    [0.212_671, 0.715_160, 0.072_169],
    [0.019_334, 0.119_193, 0.950_227],
];

/// Camera RGB -> linear sRGB, 3 x 3 (CFA colors 0, 1, 2 = red, green, blue). Identity when
/// the camera has no matrix.
fn camera_to_srgb(raw: &RawImage) -> [[f32; 3]; 3] {
    let cam = raw.xyz_to_cam;
    if cam.iter().take(3).flatten().all(|&v| v == 0.0) {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    // camera <- sRGB, each row normalized to sum 1: a white-balanced white (1, 1, 1) on the
    // sensor then maps to sRGB white
    let mut cam_from_srgb = [[0.0f32; 3]; 4];
    for (row, cam_row) in cam_from_srgb.iter_mut().zip(&cam) {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| cam_row[k] * SRGB_TO_XYZ[k][j]).sum();
        }
        let sum: f32 = row.iter().sum();
        if sum != 0.0 {
            row.iter_mut().for_each(|v| *v /= sum);
        }
    }
    let inv = RawImage::pseudoinverse(cam_from_srgb);
    std::array::from_fn(|c| [inv[c][0], inv[c][1], inv[c][2]])
}

/// Sensor data -> upright 8-bit sRGB image (see the module documentation).
pub fn develop(raw: &RawImage) -> Result<RgbImage> {
    let bad = |what: &str| Error::Decode(format!("RAW: {what}"));
    let [top, right, bottom, left] = raw.crops;
    let w = raw
        .width
        .checked_sub(left + right)
        .filter(|&w| w > 0)
        .ok_or_else(|| bad("vùng cắt lớn hơn ảnh"))?;
    let h = raw
        .height
        .checked_sub(top + bottom)
        .filter(|&h| h > 0)
        .ok_or_else(|| bad("vùng cắt lớn hơn ảnh"))?;
    let cpp = raw.cpp;
    let expected = raw.width * raw.height * cpp;
    let len = match &raw.data {
        RawImageData::Integer(d) => d.len(),
        RawImageData::Float(d) => d.len(),
    };
    if !(cpp == 1 || cpp == 3) || len < expected {
        return Err(bad("dữ liệu điểm ảnh không khớp kích thước"));
    }

    // per CFA color: offset and scale of the levels, times the white balance
    let mut wb = raw.wb_coeffs;
    if wb.iter().take(3).any(|v| !v.is_finite() || *v <= 0.0) {
        wb = raw.neutralwb();
    }
    let gain: [f32; 4] = std::array::from_fn(|c| {
        let range = f32::from(raw.whitelevels[c]) - f32::from(raw.blacklevels[c]);
        let balance = if c == 3 { 1.0 } else { wb[c] / wb[1] };
        if range > 0.0 { balance / range } else { 0.0 }
    });
    let black = raw.blacklevels.map(f32::from);

    // CFA pattern of the cropped image, colors 3 (second green / emerald) folded into green
    let cfa = raw.cropped_cfa();
    let mono = cpp == 1 && !cfa.is_valid();
    let (pw, ph) = (cfa.width.max(1), cfa.height.max(1));
    let pattern: Vec<usize> = (0..ph * pw)
        .map(|i| match cfa.color_at(i / pw, i % pw) {
            c @ 0..=2 => c,
            _ => 1,
        })
        .collect();
    let color_at = |y: usize, x: usize| pattern[(y % ph) * pw + x % pw];

    let to_srgb = camera_to_srgb(raw);
    let t = &*TABLES;
    let stride = raw.width * cpp;
    // photosite value of the cropped image at (y, x), channel k, after levels and balance
    let level = |y: usize, x: usize, k: usize, color: usize| -> f32 {
        let i = (y + top) * stride + (x + left) * cpp + k;
        let v = match &raw.data {
            RawImageData::Integer(d) => f32::from(d[i]),
            RawImageData::Float(d) => d[i],
        };
        ((v - black[color]) * gain[color]).clamp(0.0, 1.0)
    };

    let mut out = vec![0u8; w * h * 3];
    const BAND: usize = 32;
    out.par_chunks_mut(w * 3 * BAND)
        .enumerate()
        .for_each(|(band, rows)| {
            let y0 = band * BAND;
            let y1 = (y0 + BAND).min(h);
            // leveled sensor rows y0-1 ..= y1 (clamped at the image edges) for the 3 x 3
            // neighborhoods; a single channel per photosite unless the data is already RGB
            let (r0, r1) = (y0.saturating_sub(1), (y1 + 1).min(h));
            let planes = if cpp == 3 { 3 } else { 1 };
            let mut lv = vec![0.0f32; (r1 - r0) * w * planes];
            for (dy, row) in lv.chunks_mut(w * planes).enumerate() {
                let y = r0 + dy;
                for x in 0..w {
                    for k in 0..planes {
                        let color = if cpp == 3 {
                            k
                        } else if mono {
                            1
                        } else {
                            color_at(y, x)
                        };
                        row[x * planes + k] = level(y, x, k, color);
                    }
                }
            }
            for (dy, line) in rows.chunks_mut(w * 3).enumerate() {
                let y = y0 + dy;
                for x in 0..w {
                    let rgb_cam: [f32; 3] = if cpp == 3 {
                        let p = ((y - r0) * w + x) * 3;
                        [lv[p], lv[p + 1], lv[p + 2]]
                    } else if mono {
                        [lv[(y - r0) * w + x]; 3]
                    } else {
                        let mut sum = [0.0f32; 3];
                        let mut n = [0u32; 3];
                        for yy in y.saturating_sub(1)..(y + 2).min(h) {
                            for xx in x.saturating_sub(1)..(x + 2).min(w) {
                                let c = color_at(yy, xx);
                                sum[c] += lv[(yy - r0) * w + xx];
                                n[c] += 1;
                            }
                        }
                        let own = color_at(y, x);
                        std::array::from_fn(|c| {
                            if c == own {
                                lv[(y - r0) * w + x]
                            } else if n[c] > 0 {
                                sum[c] / n[c] as f32
                            } else {
                                0.0
                            }
                        })
                    };
                    let px = &mut line[x * 3..x * 3 + 3];
                    for (c, o) in px.iter_mut().enumerate() {
                        let m = &to_srgb[c];
                        let lin = if mono {
                            rgb_cam[0]
                        } else {
                            m[0] * rgb_cam[0] + m[1] * rgb_cam[1] + m[2] * rgb_cam[2]
                        };
                        *o = t.encode(lin);
                    }
                }
            }
        });

    let img = RgbImage::from_raw(w as u32, h as u32, out).expect("w * h * 3 bytes");
    let mut img = DynamicImage::ImageRgb8(img);
    img.apply_orientation(match raw.orientation {
        Orientation::HorizontalFlip => ExifOrientation::FlipHorizontal,
        Orientation::Rotate180 => ExifOrientation::Rotate180,
        Orientation::VerticalFlip => ExifOrientation::FlipVertical,
        Orientation::Transpose => ExifOrientation::Rotate90FlipH,
        Orientation::Rotate90 => ExifOrientation::Rotate90,
        Orientation::Transverse => ExifOrientation::Rotate270FlipH,
        Orientation::Rotate270 => ExifOrientation::Rotate270,
        Orientation::Normal | Orientation::Unknown => ExifOrientation::NoTransforms,
    });
    Ok(img.into_rgb8())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn garbage_is_an_error_not_a_panic() {
        let limits = DecodeLimits::default();
        for bytes in [&b""[..], b"II*\0garbage garbage garbage", &[0xffu8; 4096]] {
            assert!(matches!(decode_raw(bytes, &limits), Err(Error::Decode(_))));
        }
    }

    /// The sample files (raw.pixls.us, CC0) are not in the repository: put them in
    /// ../data/raw (or set MATTEFORGE_RAW_DIR) to run this test.
    #[test]
    fn develops_the_sample_files() {
        let dir = std::env::var("MATTEFORGE_RAW_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../data/raw")
            });
        let Ok(entries) = std::fs::read_dir(&dir) else {
            eprintln!("bỏ qua: không có thư mục {}", dir.display());
            return;
        };
        let mut seen = 0;
        for e in entries.flatten() {
            let p = e.path();
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !EXTENSIONS.contains(&ext.as_str()) {
                continue;
            }
            let img = decode_raw(&std::fs::read(&p).unwrap(), &DecodeLimits::default())
                .unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            let n = img.pixels().len() as f64;
            let mean: f64 = img
                .pixels()
                .map(|p| f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2]))
                .sum::<f64>()
                / (3.0 * n);
            // a real photo: megapixels, not black, not blown out
            assert!(img.width() * img.height() > 4_000_000, "{}", p.display());
            assert!(
                (10.0..245.0).contains(&mean),
                "{}: mean {mean}",
                p.display()
            );
            seen += 1;
        }
        eprintln!("{seen} tệp RAW");
    }
}
