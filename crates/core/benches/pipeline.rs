//! Benchmarks of the steps that do not need the model (compare with tools/bench_pil.py).
//! Run: cargo bench -p matteforge-core

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use image::{GrayImage, Luma, Rgb, RgbImage};
use matteforge_core::{
    Space,
    postprocess::{
        compose_over, compose_over_in, compose_rgba, estimate_foreground, estimate_foreground_in,
        upscale_alpha,
    },
    preprocess::{preprocess, resize_rgb, resize_rgb_in},
};

// 4896 x 3264 = 16 MP, the size used in the project KPI
const W: u32 = 4896;
const H: u32 = 3264;

fn synthetic() -> (RgbImage, GrayImage) {
    let img = RgbImage::from_fn(W, H, |x, y| {
        Rgb([(x % 251) as u8, (y % 241) as u8, ((x + y) % 239) as u8])
    });
    let cx = W as f32 / 2.0;
    let cy = H as f32 / 2.0;
    let alpha = GrayImage::from_fn(W, H, |x, y| {
        let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
        Luma([(255.0 * (1.0 - ((d - 1200.0) / 40.0).clamp(0.0, 1.0))) as u8])
    });
    (img, alpha)
}

fn bench(c: &mut Criterion) {
    let (img, alpha) = synthetic();
    let small_mask = GrayImage::from_pixel(1024, 1024, Luma([200]));

    let mut g = c.benchmark_group("16MP");
    g.sample_size(10);
    g.bench_function("resize_to_1024", |b| {
        b.iter(|| resize_rgb(black_box(&img), 1024, 1024).unwrap())
    });
    g.bench_function("preprocess_tensor", |b| {
        b.iter(|| preprocess(black_box(&img), 1024).unwrap())
    });
    g.bench_function("upscale_mask", |b| {
        b.iter(|| upscale_alpha(black_box(&small_mask), W, H).unwrap())
    });
    g.bench_function("compose_rgba", |b| {
        b.iter(|| compose_rgba(black_box(&img), black_box(&alpha)))
    });
    g.bench_function("compose_over_white", |b| {
        b.iter(|| compose_over(black_box(&img), black_box(&alpha), [255; 3]))
    });
    g.bench_function("decontaminate", |b| {
        b.iter(|| estimate_foreground(black_box(&img), black_box(&alpha), 122, 8))
    });
    // the same steps with the arithmetic in linear light
    g.bench_function("resize_to_1024_linear", |b| {
        b.iter(|| resize_rgb_in(black_box(&img), 1024, 1024, Space::Linear).unwrap())
    });
    g.bench_function("compose_over_white_linear", |b| {
        b.iter(|| compose_over_in(black_box(&img), black_box(&alpha), [255; 3], Space::Linear))
    });
    g.bench_function("decontaminate_linear", |b| {
        b.iter(|| estimate_foreground_in(black_box(&img), black_box(&alpha), 122, 8, Space::Linear))
    });
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
