//! `matteforge` command line.
//!
//!   matteforge run   <input dir or file> <output dir> [--bg white] [--mask] [--jobs 4]
//!   matteforge eval  <predicted mask dir> <ground truth dir>
//!   matteforge info

use std::{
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
    metrics,
    preprocess::resize_gray,
};
use rayon::prelude::*;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(name = "matteforge", version, about = "MatteForge-RS: tách nền ảnh hàng loạt")]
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
        #[command(flatten)]
        engine: EngineArgs,
    },
    /// Compare predicted masks with ground truth masks (matched by file stem): IoU and MAE.
    Eval {
        pred: PathBuf,
        gt: PathBuf,
        /// Foreground threshold (0-255) used for IoU.
        #[arg(long, default_value_t = 128)]
        threshold: u8,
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
    /// Keep ONNX Runtime's CPU memory arena (slightly faster, about 1 GB more RAM).
    #[arg(long)]
    arena: bool,
}

impl EngineArgs {
    fn engine(&self) -> Engine {
        Engine::new(EngineConfig {
            model_path: self.model.clone(),
            input_size: self.size,
            prefer_gpu: self.gpu,
            decontaminate: !self.no_decontaminate,
            low_memory: !self.arena,
            ..Default::default()
        })
    }
}

const IMAGE_EXT: [&str; 4] = ["jpg", "jpeg", "png", "webp"];

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,ort=warn".into()))
        .with_target(false)
        .init();

    match Cli::parse().cmd {
        Cmd::Run { input, output, bg, mask, recursive, jobs, engine } => {
            let opts = ProcessOptions {
                background: bg.parse::<Background>()?,
                output: if mask { OutputKind::Mask } else { OutputKind::Cutout },
            };
            run(&input, &output, &opts, recursive, jobs, &engine.engine())
        }
        Cmd::Eval { pred, gt, threshold } => eval(&pred, &gt, threshold),
        Cmd::Info { engine } => {
            println!("{}", serde_json::to_string_pretty(&engine.engine().status())?);
            Ok(())
        }
    }
}

fn list_images(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) -> anyhow::Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("không đọc được thư mục {}", dir.display()))? {
        let path = entry?.path();
        if path.is_dir() {
            if recursive {
                list_images(&path, true, out)?;
            }
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| IMAGE_EXT.contains(&e.to_ascii_lowercase().as_str()))
        {
            out.push(path);
        }
    }
    Ok(())
}

fn run(input: &Path, output: &Path, opts: &ProcessOptions, recursive: bool, jobs: usize, engine: &Engine) -> anyhow::Result<()> {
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
    // read files a few at a time so memory stays bounded however large the folder is
    for chunk in files.chunks(jobs * 2) {
        let items = chunk
            .iter()
            .map(|p| Ok(BatchItem { name: p.file_name().unwrap_or_default().to_string_lossy().into_owned(), bytes: fs::read(p)? }))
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
                    ok += 1;
                }
                Err(e) => {
                    eprintln!("✗ {}: {e}", r.name);
                    failed += 1;
                }
            }
        }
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
    Ok(image::open(path).with_context(|| format!("không mở được {}", path.display()))?.into_luma8())
}

fn eval(pred_dir: &Path, gt_dir: &Path, threshold: u8) -> anyhow::Result<()> {
    let mut gts = Vec::new();
    list_images(gt_dir, false, &mut gts)?;
    let mut preds = Vec::new();
    list_images(pred_dir, false, &mut preds)?;

    // prediction "x.mask.png" or "x.png" matches ground truth "x.png"
    let key = |p: &Path| -> String {
        let stem = p.file_stem().unwrap_or_default().to_string_lossy();
        stem.strip_suffix(".mask").unwrap_or(&stem).to_string()
    };
    let pairs: Vec<(PathBuf, PathBuf)> = gts
        .iter()
        .filter_map(|g| preds.iter().find(|p| key(p) == key(g)).map(|p| (p.clone(), g.clone())))
        .collect();
    if pairs.is_empty() {
        bail!("không có cặp ảnh nào trùng tên giữa {} và {}", pred_dir.display(), gt_dir.display());
    }

    let scores: Vec<(f64, f64)> = pairs
        .par_iter()
        .map(|(p, g)| -> anyhow::Result<(f64, f64)> {
            let gt = load_mask(g)?;
            let mut pred = load_mask(p)?;
            if pred.dimensions() != gt.dimensions() {
                pred = resize_gray(&pred, gt.width(), gt.height())?;
            }
            Ok((metrics::iou(&pred, &gt, threshold)?, metrics::mae(&pred, &gt)?))
        })
        .collect::<anyhow::Result<_>>()?;

    let n = scores.len() as f64;
    let iou = scores.iter().map(|s| s.0).sum::<f64>() / n;
    let mae = scores.iter().map(|s| s.1).sum::<f64>() / n;
    println!("Số cặp: {}  (bỏ qua {} ảnh gt không có dự đoán)", scores.len(), gts.len() - scores.len());
    println!("IoU trung bình: {iou:.4}");
    println!("MAE trung bình: {mae:.4}");
    Ok(())
}
