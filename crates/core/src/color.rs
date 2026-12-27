//! sRGB <-> linear light.
//!
//! 8-bit image files store sRGB values: the numbers follow a gamma curve, not the amount of
//! light. Averaging them (what a resize does) or mixing them with alpha (what compositing
//! does) is then only an approximation: a 50 % mix of black and white comes out as 128,
//! which is about 22 % of the light instead of 50 %, so thin bright strands (hair against a
//! dark background) come out too dark when shrunk or blended. Doing the arithmetic in
//! linear light avoids that.
//!
//! [`Space::Linear`] does exactly that, through tables built once: 8-bit sRGB -> 16-bit
//! linear (256 entries) and 16-bit linear -> 8-bit sRGB (65 536 entries, 64 KiB, stays in
//! the L2 cache). [`Space::Srgb`] (the default) keeps the arithmetic on the stored values,
//! like Pillow and most tools; it is also what the model was trained with.

use std::sync::LazyLock;

/// Where the pixel arithmetic (resize, blend, color decontamination) happens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Space {
    /// On the stored sRGB values (fast, the usual behavior of image libraries).
    #[default]
    Srgb,
    /// In linear light: values are converted in and back out around each step.
    Linear,
}

impl Space {
    pub fn linear(on: bool) -> Self {
        if on { Self::Linear } else { Self::Srgb }
    }
}

/// IEC 61966-2-1 sRGB decoding of a value in 0..=1.
pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// IEC 61966-2-1 sRGB encoding of a value in 0..=1.
pub fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

pub struct Tables {
    /// 8-bit sRGB -> linear 0..=1.
    pub to_linear: [f32; 256],
    /// 8-bit sRGB -> linear 0..=65535.
    pub to_linear16: [u16; 256],
    /// linear 0..=65535 -> 8-bit sRGB (rounded).
    pub to_srgb: Box<[u8; 65536]>,
}

pub static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let to_linear: [f32; 256] = std::array::from_fn(|v| srgb_to_linear(v as f32 / 255.0));
    let to_linear16 = to_linear.map(|l| (l * 65535.0).round() as u16);
    let mut to_srgb = Box::new([0u8; 65536]);
    for (i, out) in to_srgb.iter_mut().enumerate() {
        *out = (linear_to_srgb(i as f32 / 65535.0) * 255.0).round() as u8;
    }
    Tables {
        to_linear,
        to_linear16,
        to_srgb,
    }
});

impl Tables {
    /// Linear value in 0..=1 (clamped) -> 8-bit sRGB.
    #[inline]
    pub fn encode(&self, linear: f32) -> u8 {
        self.to_srgb[(linear.clamp(0.0, 1.0) * 65535.0 + 0.5) as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_byte_survives_the_round_trip() {
        let t = &*TABLES;
        for v in 0..=255u8 {
            assert_eq!(t.to_srgb[usize::from(t.to_linear16[usize::from(v)])], v);
            assert_eq!(t.encode(t.to_linear[usize::from(v)]), v);
        }
    }

    #[test]
    fn known_values() {
        // sRGB 128 is about 21.6 % of the light; a 50 % light level is stored as 188
        assert!((srgb_to_linear(128.0 / 255.0) - 0.2158).abs() < 1e-3);
        assert_eq!(TABLES.encode(0.5), 188);
        assert_eq!(TABLES.encode(0.0), 0);
        assert_eq!(TABLES.encode(1.0), 255);
    }
}
