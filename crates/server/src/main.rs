//! matteforge-server: one binary serving the API and the embedded web UI.

mod models;
mod routes;

use std::{net::SocketAddr, path::PathBuf, sync::Arc};

use anyhow::Context;
use clap::Parser;
use matteforge_core::{EngineConfig, decode::DecodeLimits};
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(version, about = "MatteForge-RS: máy chủ web tách nền ảnh")]
struct Args {
    /// Address to bind. Keep 127.0.0.1 so photos never leave this machine.
    #[arg(long, env = "MATTEFORGE_HOST", default_value = "127.0.0.1")]
    host: String,

    #[arg(long, env = "MATTEFORGE_PORT", default_value_t = 8080)]
    port: u16,

    /// Path to the BiRefNet ONNX model.
    #[arg(
        long,
        env = "MATTEFORGE_MODEL",
        default_value = "models/BiRefNet_lite.onnx"
    )]
    model: PathBuf,

    /// Faster model offered in the UI as "fast" when the file exists (512 input, ~4x faster).
    #[arg(
        long,
        env = "MATTEFORGE_FAST_MODEL",
        default_value = "models/BiRefNet_lite-512.onnx"
    )]
    fast_model: PathBuf,

    /// Square model input size (1024 = full quality, 512 = about 4x faster).
    #[arg(long, env = "MATTEFORGE_SIZE", default_value_t = 1024)]
    size: u32,

    /// Try the GPU (CUDA) first; falls back to CPU. Needs a build with `--features cuda`.
    #[arg(long, env = "MATTEFORGE_GPU")]
    gpu: bool,

    /// Skip color decontamination (faster, edges may keep a tint of the old background).
    #[arg(long)]
    no_decontaminate: bool,
    /// Resize, decontaminate and blend in linear light instead of on the sRGB values.
    #[arg(long)]
    linear: bool,

    /// Keep ONNX Runtime's CPU memory arena (slightly faster, about 1 GB more RAM).
    #[arg(long)]
    arena: bool,

    /// Maximum upload size for one image, in MB.
    #[arg(long, env = "MATTEFORGE_MAX_UPLOAD_MB", default_value_t = 50)]
    max_upload_mb: usize,

    /// Maximum total upload for /api/batch, in MB.
    #[arg(long, env = "MATTEFORGE_MAX_BATCH_MB", default_value_t = 1024)]
    max_batch_mb: usize,

    /// Maximum number of files in one batch.
    #[arg(long, default_value_t = 200)]
    max_batch_files: usize,

    /// Images processed at the same time (bounds RAM). Default: half the CPU threads, at most 4.
    #[arg(long, env = "MATTEFORGE_JOBS")]
    jobs: Option<usize>,

    /// Largest accepted image, in megapixels.
    #[arg(long, default_value_t = 64)]
    max_megapixels: u64,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,ort=warn".into()),
        )
        .init();

    let args = Args::parse();
    let jobs = args.jobs.unwrap_or_else(|| {
        (std::thread::available_parallelism().map_or(2, |n| n.get()) / 2).clamp(1, 4)
    });

    let cfg = EngineConfig {
        model_path: args.model.clone(),
        input_size: args.size,
        prefer_gpu: args.gpu,
        decontaminate: !args.no_decontaminate,
        space: matteforge_core::Space::linear(args.linear),
        low_memory: !args.arena,
        limits: DecodeLimits {
            max_pixels: args.max_megapixels * 1_000_000,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut choices = vec![models::ModelChoice {
        id: "quality".into(),
        label: "Chất lượng cao (1024)".into(),
        path: args.model.clone(),
    }];
    if args.fast_model.is_file() && args.fast_model != args.model {
        choices.push(models::ModelChoice {
            id: "fast".into(),
            label: "Nhanh (512)".into(),
            path: args.fast_model.clone(),
        });
    }
    let models = Arc::new(models::Models::new(cfg, choices));
    // loading takes a few seconds; do it off the async runtime
    let m = models.clone();
    tokio::task::spawn_blocking(move || m.get(None).map(|_| ()))
        .await?
        .map_err(anyhow::Error::msg)?;

    let state = routes::AppState {
        models,
        permits: Arc::new(tokio::sync::Semaphore::new(jobs)),
        jobs,
        max_batch_files: args.max_batch_files,
    };
    let app = routes::router(state, args.max_upload_mb << 20, args.max_batch_mb << 20);

    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .context("địa chỉ host/port không hợp lệ")?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("không mở được cổng {addr}"))?;
    tracing::info!("MatteForge đang chạy: http://{addr}  (xử lý đồng thời {jobs} ảnh)");

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("đang dừng...");
        })
        .await?;
    Ok(())
}
