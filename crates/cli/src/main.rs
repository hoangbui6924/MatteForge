//! `matteforge` command line.
//!
//!   matteforge run   <input dir or file> <output dir> [--bg white] [--mask] [--jobs 4]
//!   matteforge eval  <predicted mask dir> <ground truth dir> [--csv per_image.csv] [--json summary.json]
//!   matteforge scaling <image dir> [--threads 1,2,4,8]   (Rust stages only, model replaced)
//!   matteforge info

use std::{
    collections::HashMap,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, bail};
use clap::{Args, Parser, Subcommand};
use matteforge_core::{
    Background, Engine, EngineConfig, OutputKind, ProcessOptions,
    batch::{BatchItem, output_name, process_batch},
    image::{self, GrayImage},
    metrics::{self, PrHist},
    pipeline::process_with,
    preprocess::resize_gray,
};
use rayon::prelude::*;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "matteforge",
    version,
    about = "MatteForge-RS: tách nền ảnh hàng loạt"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Remove the background of every image in a folder (or one file).
    Run {
        input: PathBuf,
        output: PathBuf,
        /// transparent, white, black or #rrggbb
        #[arg(long, default_value = "transparent")]
        bg: String,
        /// Write the black/white mask instead of the cutout.
        #[arg(long)]
        mask: bool,
        /// Also look inside sub folders.
        #[arg(long, short)]
        recursive: bool,
        /// Images processed at the same time.
        #[arg(long, short, default_value_t = 2)]
        jobs: usize,
        /// Write per-image timings (ms) to this CSV file.
        #[arg(long)]
        csv: Option<PathBuf>,
        #[command(flatten)]
        engine: EngineArgs,
    },
    /// Compare predicted masks with ground truth masks (matched by file stem):
    /// IoU, MAE, F-measure at the threshold and max F-measure (beta^2 = 0.3).
    Eval {
        pred: PathBuf,
        gt: PathBuf,
        /// Foreground threshold (0-255) used for IoU and F.
        #[arg(long, default_value_t = 128)]
        threshold: u8,
        /// Write per-image scores to this CSV file.
        #[arg(long)]
        csv: Option<PathBuf>,
        /// Write the summary to this JSON file.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Throughput of the Rust stages (decode, resize, upscale, decontaminate, compose, PNG)
    /// with 1, 2, 4, 8 threads. The model is replaced by a cheap threshold so only the Rust
    /// code is measured.
    Scaling {
        input: PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "1,2,4,8")]
        threads: Vec<usize>,
        /// Use at most this many images.
        #[arg(long, default_value_t = 16)]
        limit: usize,
        /// Write the results to this JSON file.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Load the model and print the engine status.
    Info {
        #[command(flatten)]
        engine: EngineArgs,
    },
}

#[derive(Args)]
struct EngineArgs {
    #[arg(long, default_value = "models/BiRefNet_lite.onnx")]
    model: PathBuf,
    #[arg(long, default_value_t = 1024)]
    size: u32,
    /// Try CUDA first (build with --features cuda).
    #[arg(long)]
    gpu: bool,
    /// Skip color decontamination.
    #[arg(long)]
    no_decontaminate: bool,
    /// Resize, decontaminate and blend in linear light instead of on the sRGB values.
    #[arg(long)]
    linear: bool,
    /// Keep ONNX Runtime's CPU memory arena (slightly faster, about 1 GB more RAM).
    #[arg(long)]
    arena: bool,
    /// ONNX Runtime intra-op threads (0 = all cores).
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

impl EngineArgs {
    fn engine(&self) -> Engine {
        Engine::new(EngineConfig {
            model_path: self.model.clone(),
            input_size: self.size,
            prefer_gpu: self.gpu,
            decontaminate: !self.no_decontaminate,
            space: matteforge_core::Space::linear(self.linear),
            low_memory: !self.arena,
            intra_threads: self.threads,
            ..Default::default()
        })
    }
}

const IMAGE_EXT: [&str; 4] = ["jpg", "jpeg", "png", "webp"];

/// Files picked up from a directory: the usual formats, plus camera RAW with the `raw` feature.
fn is_image_ext(ext: &str) -> bool {
    #[cfg(feature = "raw")]
    if matteforge_core::raw::EXTENSIONS.contains(&ext) {
        return true;
    }
    IMAGE_EXT.contains(&ext)
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,ort=warn".into()),
        )
        .with_target(false)
        .init();

    match Cli::parse().cmd {
        Cmd::Run {
            input,
            output,
            bg,
            mask,
            recursive,
            jobs,
            csv,
            engine,
        } => {
            let opts = ProcessOptions {
                background: bg.parse::<Background>()?,
                output: if mask {
                    OutputKind::Mask
                } else {
                    OutputKind::Cutout
                },
            };
            run(
                &input,
                &output,
                &opts,
                recursive,
                jobs,
                csv.as_deref(),
                &engine.engine(),
            )
        }
        Cmd::Eval {
            pred,
            gt,
            threshold,
            csv,
            json,
        } => eval(&pred, &gt, threshold, csv.as_deref(), json.as_deref()),
        Cmd::Scaling {
            input,
            threads,
            limit,
            json,
        } => scaling(&input, &threads, limit, json.as_deref()),
        Cmd::Info { engine } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&engine.engine().status())?
            );
            Ok(())
        }
    }
}

fn list_images(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) -> anyhow::Result<()> {
    for entry in
        fs::read_dir(dir).with_context(|| format!("không đọc được thư mục {}", dir.display()))?
    {
        let path = entry?.path();
        if path.is_dir() {
            if recursive {
                list_images(&path, true, out)?;
            }
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| is_image_ext(&e.to_ascii_lowercase()))
        {
            out.push(path);
        }
    }
    Ok(())
}

fn run(
    input: &Path,
    output: &Path,
    opts: &ProcessOptions,
    recursive: bool,
    jobs: usize,
    csv: Option<&Path>,
    engine: &Engine,
) -> anyhow::Result<()> {
    if let Some(e) = engine.status().error {
        bail!("{e}");
    }
    let mut files = Vec::new();
    if input.is_file() {
        files.push(input.to_path_buf());
    } else {
        list_images(input, recursive, &mut files)?;
    }
    files.sort();
    if files.is_empty() {
        bail!("không có ảnh JPEG/PNG/WebP nào trong {}", input.display());
    }
    fs::create_dir_all(output)?;

    let jobs = jobs.max(1);
    let started = Instant::now();
    let (mut ok, mut failed, mut totals) = (0usize, 0usize, Vec::new());
    let mut rows = String::from(
        "name,width,height,decode_ms,preprocess_ms,infer_ms,postprocess_ms,encode_ms,total_ms\n",
    );
    // read files a few at a time so memory stays bounded however large the folder is
    for chunk in files.chunks(jobs * 2) {
        let items = chunk
            .iter()
            .map(|p| {
                Ok(BatchItem {
                    name: p
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                    bytes: fs::read(p)?,
                })
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        for r in process_batch(engine, items, opts, jobs) {
            match r.result {
                Ok(p) => {
                    fs::write(output.join(output_name(&r.name, opts.output)), &p.png)?;
                    let t = p.timings;
                    println!(
                        "✓ {:<40} {:>5}x{:<5} {:>7.0} ms (suy luận {:.0} ms, hậu xử lý {:.0} ms)",
                        r.name, p.width, p.height, t.total_ms, t.infer_ms, t.postprocess_ms
                    );
                    totals.push(t.total_ms);
                    let _ = writeln!(
                        rows,
                        "{},{},{},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1}",
                        csv_field(&r.name),
                        p.width,
                        p.height,
                        t.decode_ms,
                        t.preprocess_ms,
                        t.infer_ms,
                        t.postprocess_ms,
                        t.encode_ms,
                        t.total_ms
                    );
                    ok += 1;
                }
                Err(e) => {
                    eprintln!("✗ {}: {e}", r.name);
                    failed += 1;
                }
            }
        }
    }

    if let Some(path) = csv {
        fs::write(path, rows)?;
    }
    totals.sort_by(f64::total_cmp);
    let median = totals.get(totals.len() / 2).copied().unwrap_or(0.0);
    println!(
        "\nXong {ok} ảnh, lỗi {failed}. Tổng {:.1} s, trung vị {median:.0} ms/ảnh. Kết quả: {}",
        started.elapsed().as_secs_f64(),
        output.display()
    );
    Ok(())
}

fn load_mask(path: &Path) -> anyhow::Result<GrayImage> {
    Ok(image::open(path)
        .with_context(|| format!("không mở được {}", path.display()))?
        .into_luma8())
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

struct Score {
    name: String,
    iou: f64,
    mae: f64,
    f: f64,
    curve: [f64; 256],
}

fn eval(
    pred_dir: &Path,
    gt_dir: &Path,
    threshold: u8,
    csv: Option<&Path>,
    json: Option<&Path>,
) -> anyhow::Result<()> {
    let mut gts = Vec::new();
    list_images(gt_dir, false, &mut gts)?;
    let mut preds = Vec::new();
    list_images(pred_dir, false, &mut preds)?;

    // prediction "x.mask.png" or "x.png" matches ground truth "x.png"
    let key = |p: &Path| -> String {
        let stem = p.file_stem().unwrap_or_default().to_string_lossy();
        stem.strip_suffix(".mask").unwrap_or(&stem).to_string()
    };
    let by_key: HashMap<String, &PathBuf> = preds.iter().map(|p| (key(p), p)).collect();
    let pairs: Vec<(PathBuf, PathBuf)> = gts
        .iter()
        .filter_map(|g| by_key.get(&key(g)).map(|p| ((*p).clone(), g.clone())))
        .collect();
    if pairs.is_empty() {
        bail!(
            "không có cặp ảnh nào trùng tên giữa {} và {}",
            pred_dir.display(),
            gt_dir.display()
        );
    }

    let mut scores: Vec<Score> = pairs
        .par_iter()
        .map(|(p, g)| -> anyhow::Result<Score> {
            let gt = load_mask(g)?;
            let mut pred = load_mask(p)?;
            if pred.dimensions() != gt.dimensions() {
                pred = resize_gray(&pred, gt.width(), gt.height())?;
            }
            let curve = PrHist::new(&pred, &gt)?.f_curve(0.3);
            Ok(Score {
                name: key(g),
                iou: metrics::iou(&pred, &gt, threshold)?,
                mae: metrics::mae(&pred, &gt)?,
                f: curve[threshold as usize],
                curve,
            })
        })
        .collect::<anyhow::Result<_>>()?;
    scores.sort_by(|a, b| a.name.cmp(&b.name));

    let n = scores.len() as f64;
    let mean = |f: fn(&Score) -> f64| scores.iter().map(f).sum::<f64>() / n;
    let (iou, mae, f) = (mean(|s| s.iou), mean(|s| s.mae), mean(|s| s.f));
    let curves: Vec<[f64; 256]> = scores.iter().map(|s| s.curve).collect();
    let max_f = metrics::max_f(&curves);

    println!(
        "Số cặp: {}  (bỏ qua {} ảnh gt không có dự đoán)",
        scores.len(),
        gts.len() - scores.len()
    );
    println!("IoU trung bình: {iou:.4}");
    println!("MAE trung bình: {mae:.4}");
    println!("F-beta tại ngưỡng {threshold}: {f:.4}");
    println!("max F-beta: {max_f:.4}");

    if let Some(path) = csv {
        let mut out = String::from("name,iou,mae,f\n");
        for s in &scores {
            let _ = writeln!(
                out,
                "{},{:.5},{:.5},{:.5}",
                csv_field(&s.name),
                s.iou,
                s.mae,
                s.f
            );
        }
        fs::write(path, out)?;
    }
    if let Some(path) = json {
        let summary = serde_json::json!({ "n": scores.len(), "iou": iou, "mae": mae, "f": f, "max_f": max_f, "threshold": threshold });
        fs::write(path, serde_json::to_string_pretty(&summary)?)?;
    }
    Ok(())
}

fn scaling(
    input: &Path,
    threads: &[usize],
    limit: usize,
    json: Option<&Path>,
) -> anyhow::Result<()> {
    let mut files = Vec::new();
    list_images(input, false, &mut files)?;
    files.sort();
    files.truncate(limit.max(1));
    let images: Vec<Vec<u8>> = files.iter().map(fs::read).collect::<std::io::Result<_>>()?;
    let megapixels: f64 = images
        .iter()
        .filter_map(|b| {
            image::ImageReader::new(std::io::Cursor::new(b))
                .with_guessed_format()
                .ok()?
                .into_dimensions()
                .ok()
        })
        .map(|(w, h)| f64::from(w) * f64::from(h) / 1e6)
        .sum();
    let cfg = EngineConfig::default();
    let opts = ProcessOptions::default();
    // stand-in for the model: foreground where the normalized red channel is above its mean
    let fake = |x: &ndarray_view::Tensor| -> matteforge_core::Result<GrayImage> {
        let (h, w) = (x.shape()[2], x.shape()[3]);
        Ok(GrayImage::from_fn(w as u32, h as u32, |i, j| {
            image::Luma([if x[[0, 0, j as usize, i as usize]] > 0.0 {
                255
            } else {
                0
            }])
        }))
    };
    println!(
        "{} ảnh, {megapixels:.1} MP tổng; mỗi ảnh: giải mã, thu nhỏ, (bỏ mô hình), phóng mặt nạ, khử viền màu, ghép, PNG",
        images.len()
    );
    let mut rows = Vec::new();
    let mut base = None;
    for &n in threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n.max(1))
            .build()?;
        // warm-up so page faults and lazy init are not counted
        pool.install(|| process_with(&cfg, 1024, &images[0], &opts, fake))?;
        let start = Instant::now();
        pool.install(|| {
            images
                .par_iter()
                .map(|b| process_with(&cfg, 1024, b, &opts, fake).map(|_| ()))
                .collect::<matteforge_core::Result<Vec<()>>>()
        })?;
        let secs = start.elapsed().as_secs_f64();
        let per_s = images.len() as f64 / secs;
        let speedup = per_s / *base.get_or_insert(per_s);
        println!("{n:>2} luồng: {secs:>7.2} s, {per_s:>6.2} ảnh/s, tăng tốc x{speedup:.2}");
        rows.push(serde_json::json!({ "threads": n, "seconds": secs, "images_per_s": per_s, "speedup": speedup }));
    }
    if let Some(path) = json {
        let out =
            serde_json::json!({ "images": images.len(), "megapixels": megapixels, "runs": rows });
        fs::write(path, serde_json::to_string_pretty(&out)?)?;
    }
    Ok(())
}

mod ndarray_view {
    pub type Tensor = matteforge_core::ndarray::Array4<f32>;
}
