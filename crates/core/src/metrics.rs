//! Mask quality metrics used to compare against the PyTorch reference and DIS5K ground truth.

use image::GrayImage;

use crate::{Error, Result};

fn same_size(a: &GrayImage, b: &GrayImage) -> Result<()> {
    if a.dimensions() != b.dimensions() {
        return Err(Error::Image(format!(
            "kích thước mặt nạ khác nhau: {:?} và {:?}",
            a.dimensions(),
            b.dimensions()
        )));
    }
    Ok(())
}

/// Intersection over union after thresholding both masks at `threshold` (value >= threshold
/// counts as foreground). Two empty masks count as a perfect match.
pub fn iou(pred: &GrayImage, gt: &GrayImage, threshold: u8) -> Result<f64> {
    same_size(pred, gt)?;
    let (mut inter, mut union) = (0u64, 0u64);
    for (&p, &g) in pred.iter().zip(gt.iter()) {
        let (p, g) = (p >= threshold, g >= threshold);
        inter += u64::from(p && g);
        union += u64::from(p || g);
    }
    Ok(if union == 0 {
        1.0
    } else {
        inter as f64 / union as f64
    })
}

/// Mean absolute error on the [0, 1] scale (the usual MAE of the DIS / SOD papers).
pub fn mae(pred: &GrayImage, gt: &GrayImage) -> Result<f64> {
    same_size(pred, gt)?;
    let sum: u64 = pred
        .iter()
        .zip(gt.iter())
        .map(|(&p, &g)| u64::from(p.abs_diff(g)))
        .sum();
    Ok(sum as f64 / (pred.len() as f64 * 255.0))
}

/// Per-image histograms of predicted values, split by ground-truth class (gt >= 128 is
/// foreground). They give precision and recall at every threshold in one pass, which is how
/// the DIS / salient-object papers compute the F-measure curve.
#[derive(Debug, Clone)]
pub struct PrHist {
    fg: [u64; 256],
    bg: [u64; 256],
}

impl PrHist {
    pub fn new(pred: &GrayImage, gt: &GrayImage) -> Result<Self> {
        same_size(pred, gt)?;
        let mut h = Self {
            fg: [0; 256],
            bg: [0; 256],
        };
        for (&p, &g) in pred.iter().zip(gt.iter()) {
            if g >= 128 {
                h.fg[p as usize] += 1;
            } else {
                h.bg[p as usize] += 1;
            }
        }
        Ok(h)
    }

    /// F-measure for thresholds 0..=255 (prediction >= t is foreground),
    /// F = (1 + b2) P R / (b2 P + R); the papers use b2 = 0.3 to weight precision.
    pub fn f_curve(&self, beta2: f64) -> [f64; 256] {
        let positives: u64 = self.fg.iter().sum();
        let mut curve = [0.0; 256];
        let (mut tp, mut fp) = (0u64, 0u64);
        for t in (0..256).rev() {
            tp += self.fg[t];
            fp += self.bg[t];
            let precision = if tp + fp == 0 {
                0.0
            } else {
                tp as f64 / (tp + fp) as f64
            };
            let recall = if positives == 0 {
                0.0
            } else {
                tp as f64 / positives as f64
            };
            let denom = beta2 * precision + recall;
            curve[t] = if denom == 0.0 {
                0.0
            } else {
                (1.0 + beta2) * precision * recall / denom
            };
        }
        curve
    }
}

/// Dataset max F-measure: average the per-image F curves, then take the best threshold.
pub fn max_f(curves: &[[f64; 256]]) -> f64 {
    if curves.is_empty() {
        return 0.0;
    }
    (0..256)
        .map(|t| curves.iter().map(|c| c[t]).sum::<f64>() / curves.len() as f64)
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(v: &[u8]) -> GrayImage {
        GrayImage::from_raw(v.len() as u32, 1, v.to_vec()).unwrap()
    }

    #[test]
    fn iou_cases() {
        assert_eq!(
            iou(&m(&[255, 255, 0, 0]), &m(&[255, 255, 0, 0]), 128).unwrap(),
            1.0
        );
        assert_eq!(
            iou(&m(&[255, 0, 0, 0]), &m(&[255, 255, 0, 0]), 128).unwrap(),
            0.5
        );
        assert_eq!(iou(&m(&[0, 0]), &m(&[0, 0]), 128).unwrap(), 1.0);
        assert_eq!(iou(&m(&[255, 0]), &m(&[0, 255]), 128).unwrap(), 0.0);
    }

    #[test]
    fn mae_cases() {
        assert_eq!(mae(&m(&[0, 255]), &m(&[0, 255])).unwrap(), 0.0);
        assert_eq!(mae(&m(&[255, 255]), &m(&[0, 255])).unwrap(), 0.5);
    }

    #[test]
    fn f_measure_cases() {
        // perfect prediction: F = 1 at every threshold above 0
        let c = PrHist::new(&m(&[255, 255, 0, 0]), &m(&[255, 255, 0, 0]))
            .unwrap()
            .f_curve(0.3);
        assert!((c[128] - 1.0).abs() < 1e-12);
        // half the foreground found, nothing wrong: P = 1, R = 0.5 -> 1.3*0.5/(0.3+0.5)
        let c = PrHist::new(&m(&[255, 0, 0, 0]), &m(&[255, 255, 0, 0]))
            .unwrap()
            .f_curve(0.3);
        assert!((c[128] - 0.8125).abs() < 1e-12);
        assert!((max_f(&[c]) - 0.8125).abs() < 1e-12);
    }

    #[test]
    fn size_mismatch_is_error() {
        assert!(iou(&m(&[0]), &m(&[0, 0]), 1).is_err());
    }
}
