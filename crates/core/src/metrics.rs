//! Mask quality metrics used to compare against the PyTorch reference and DIS5K ground truth.

use image::GrayImage;

use crate::{Error, Result};

fn same_size(a: &GrayImage, b: &GrayImage) -> Result<()> {
    if a.dimensions() != b.dimensions() {
        return Err(Error::Image(format!("kích thước mặt nạ khác nhau: {:?} và {:?}", a.dimensions(), b.dimensions())));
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
    Ok(if union == 0 { 1.0 } else { inter as f64 / union as f64 })
}

/// Mean absolute error on the [0, 1] scale (the usual MAE of the DIS / SOD papers).
pub fn mae(pred: &GrayImage, gt: &GrayImage) -> Result<f64> {
    same_size(pred, gt)?;
    let sum: u64 = pred.iter().zip(gt.iter()).map(|(&p, &g)| u64::from(p.abs_diff(g))).sum();
    Ok(sum as f64 / (pred.len() as f64 * 255.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(v: &[u8]) -> GrayImage {
        GrayImage::from_raw(v.len() as u32, 1, v.to_vec()).unwrap()
    }

    #[test]
    fn iou_cases() {
        assert_eq!(iou(&m(&[255, 255, 0, 0]), &m(&[255, 255, 0, 0]), 128).unwrap(), 1.0);
        assert_eq!(iou(&m(&[255, 0, 0, 0]), &m(&[255, 255, 0, 0]), 128).unwrap(), 0.5);
        assert_eq!(iou(&m(&[0, 0]), &m(&[0, 0]), 128).unwrap(), 1.0);
        assert_eq!(iou(&m(&[255, 0]), &m(&[0, 255]), 128).unwrap(), 0.0);
    }

    #[test]
    fn mae_cases() {
        assert_eq!(mae(&m(&[0, 255]), &m(&[0, 255])).unwrap(), 0.0);
        assert_eq!(mae(&m(&[255, 255]), &m(&[0, 255])).unwrap(), 0.5);
    }

    #[test]
    fn size_mismatch_is_error() {
        assert!(iou(&m(&[0]), &m(&[0, 0]), 1).is_err());
    }
}
