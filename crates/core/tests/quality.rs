//! Tests with the real model. They skip themselves (with a message) when the model or the
//! reference images are not on this machine, e.g. in CI: the model (180 MB) and DIS5K
//! (licence forbids redistribution) are not in the repository.
//!
//!   MATTEFORGE_MODEL        model file (default: models/BiRefNet_lite.onnx)
//!   MATTEFORGE_QUALITY_DIR  folder with im/ (images) and torch/ (PyTorch reference masks),
//!                           as written by `scripts/experiments.sh fidelity`
//!
//! Run them with: cargo test --release -p matteforge-core --test quality -- --nocapture

use std::path::{Path, PathBuf};

use matteforge_core::{
    Background, Engine, EngineConfig, OutputKind, ProcessOptions, image, metrics,
    preprocess::resize_gray,
};

fn model() -> Option<PathBuf> {
    let p = std::env::var_os("MATTEFORGE_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/BiRefNet_lite.onnx")
        });
    if p.is_file() {
        Some(p)
    } else {
        eprintln!("bỏ qua: không có mô hình {}", p.display());
        None
    }
}

fn engine(model: PathBuf) -> Engine {
    Engine::new(EngineConfig {
        model_path: model,
        ..Default::default()
    })
}

const MASK: ProcessOptions = ProcessOptions {
    background: Background::Transparent,
    output: OutputKind::Mask,
};

/// Rust masks must match the original PyTorch model: mean IoU >= 0.99, mean MAE <= 0.005.
#[test]
fn masks_match_pytorch_reference() {
    let Some(model) = model() else { return };
    let dir = std::env::var_os("MATTEFORGE_QUALITY_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("matteforge-work/exp/sets/vd30")
        });
    let Ok(entries) = std::fs::read_dir(dir.join("im")) else {
        eprintln!(
            "bỏ qua: không có thư mục ảnh mẫu {}",
            dir.join("im").display()
        );
        return;
    };
    let mut images: Vec<PathBuf> = entries.filter_map(|e| Some(e.ok()?.path())).collect();
    images.sort();
    images.truncate(5);

    let engine = engine(model);
    let (mut iou, mut mae, mut n) = (0.0, 0.0, 0.0);
    for path in &images {
        let stem = path.file_stem().unwrap().to_string_lossy();
        let reference = dir.join("torch").join(format!("{stem}.png"));
        let Ok(reference) = image::open(&reference) else {
            continue;
        };
        let reference = reference.into_luma8();
        let out = engine
            .process(&std::fs::read(path).unwrap(), &MASK)
            .unwrap();
        let mut ours = image::load_from_memory(&out.png).unwrap().into_luma8();
        if ours.dimensions() != reference.dimensions() {
            ours = resize_gray(&ours, reference.width(), reference.height()).unwrap();
        }
        let (i, m) = (
            metrics::iou(&ours, &reference, 128).unwrap(),
            metrics::mae(&ours, &reference).unwrap(),
        );
        eprintln!("{stem}: IoU {i:.4}, MAE {m:.4}");
        iou += i;
        mae += m;
        n += 1.0;
    }
    if n == 0.0 {
        eprintln!(
            "bỏ qua: không có mặt nạ PyTorch tham chiếu trong {}",
            dir.join("torch").display()
        );
        return;
    }
    let (iou, mae) = (iou / n, mae / n);
    eprintln!("trung bình trên {n} ảnh: IoU {iou:.4}, MAE {mae:.4}");
    assert!(iou >= 0.99, "IoU so với PyTorch quá thấp: {iou}");
    assert!(mae <= 0.005, "MAE so với PyTorch quá cao: {mae}");
}

/// A picture with no clear subject (flat colour, or noise) must still give a valid result.
#[test]
fn image_without_subject_does_not_fail() {
    let Some(model) = model() else { return };
    let engine = engine(model);
    let flat = image::RgbImage::from_pixel(640, 480, image::Rgb([128, 128, 128]));
    let noise = image::RgbImage::from_fn(640, 480, |x, y| {
        let v = (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503)) as u8;
        image::Rgb([v, v.wrapping_mul(3), v.wrapping_mul(7)])
    });
    for (name, img) in [("phẳng", flat), ("nhiễu", noise)] {
        let png =
            matteforge_core::pipeline::encode_png(&image::DynamicImage::ImageRgb8(img)).unwrap();
        let out = engine.process(&png, &MASK).unwrap();
        let mask = image::load_from_memory(&out.png).unwrap().into_luma8();
        assert_eq!(mask.dimensions(), (640, 480));
        let mean = mask.iter().map(|&v| f64::from(v)).sum::<f64>() / mask.len() as f64 / 255.0;
        eprintln!("ảnh {name}: tỉ lệ alpha trung bình {mean:.3}");
    }
}

/// The server swaps models at run time: a model loaded after another one was dropped must
/// work (ONNX Runtime allows a single environment per process, so it has to be shared).
#[test]
fn model_can_be_swapped_at_run_time() {
    let Some(model) = model() else { return };
    let png = matteforge_core::pipeline::encode_png(&image::DynamicImage::ImageRgb8(
        image::RgbImage::from_pixel(64, 48, image::Rgb([200, 30, 30])),
    ))
    .unwrap();
    for round in 0..3 {
        let engine = engine(model.clone());
        let out = engine.process(&png, &MASK);
        assert!(out.is_ok(), "lần nạp {round}: {:?}", out.err());
        drop(engine);
    }
}

/// `Engine::alpha` on a borrowed view (the Python binding's path) must give exactly the mask
/// that `Engine::process` writes for the same image file.
#[test]
fn alpha_of_a_view_matches_the_file_pipeline() {
    let Some(model) = model() else { return };
    let e = engine(model);
    let img = image::RgbImage::from_fn(160, 120, |x, y| {
        let inside = (x as i32 - 80).pow(2) + (y as i32 - 60).pow(2) < 40 * 40;
        if inside {
            image::Rgb([220, 40, 40])
        } else {
            image::Rgb([(x % 64) as u8 + 100, 180, (y % 32) as u8 + 150])
        }
    });
    let png = matteforge_core::pipeline::encode_png(&image::DynamicImage::ImageRgb8(img.clone()))
        .unwrap();
    let from_file = image::load_from_memory(&e.process(&png, &MASK).unwrap().png)
        .unwrap()
        .into_luma8();
    let view = matteforge_core::RgbView::from_raw(160, 120, img.as_raw().as_slice()).unwrap();
    let from_view = e.alpha(&view).unwrap();
    assert_eq!(from_view.as_raw(), from_file.as_raw());
}
