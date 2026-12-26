//! HTTP API and embedded UI.
//!
//! | Method | Path          | Body (multipart)                     | Response              |
//! |--------|---------------|--------------------------------------|-----------------------|
//! | GET    | /api/health   |                                      | JSON engine status    |
//! | POST   | /api/remove   | `image` + optional `bg`, `model`     | PNG cutout            |
//! | POST   | /api/mask     | `image` + optional `model`           | PNG black/white mask  |
//! | POST   | /api/batch    | several `images` + `bg` + `output` + `model` | zip           |
//!
//! `model` is `quality` (default, 1024 input) or `fast` (512 input) when that file exists.
//!
//! Images are processed in memory and never written to disk.

use std::{io::Cursor, sync::Arc};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State, multipart::MultipartError},
    http::{HeaderMap, HeaderValue, StatusCode, Uri, header},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use matteforge_core::{
    Background, Engine, Error as CoreError, OutputKind, ProcessOptions,
    batch::{BatchItem, output_name, process_batch, write_zip},
};
use rust_embed::RustEmbed;
use serde::Serialize;
use tokio::sync::Semaphore;
use tower_http::trace::TraceLayer;

#[derive(Clone)]
pub struct AppState {
    pub models: Arc<crate::models::Models>,
    /// One permit per image being processed; bounds CPU and RAM use across all requests.
    pub permits: Arc<Semaphore>,
    pub jobs: usize,
    pub max_batch_files: usize,
}

pub fn router(state: AppState, single_limit: usize, batch_limit: usize) -> Router {
    Router::new()
        .route("/api/health", get(health))
        .route(
            "/api/remove",
            post(remove).layer(DefaultBodyLimit::max(single_limit)),
        )
        .route(
            "/api/mask",
            post(mask).layer(DefaultBodyLimit::max(single_limit)),
        )
        .route(
            "/api/batch",
            post(batch).layer(DefaultBodyLimit::max(batch_limit)),
        )
        .fallback(static_files)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

// ---------- errors ----------

#[derive(Debug)]
pub struct ApiError(StatusCode, String);

impl ApiError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, msg.into())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        #[derive(Serialize)]
        struct Body {
            error: String,
        }
        (self.0, Json(Body { error: self.1 })).into_response()
    }
}

impl From<CoreError> for ApiError {
    fn from(e: CoreError) -> Self {
        let status = match &e {
            CoreError::Decode(_) => StatusCode::UNPROCESSABLE_ENTITY,
            CoreError::TooLarge { .. } => StatusCode::PAYLOAD_TOO_LARGE,
            CoreError::ModelUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            CoreError::Image(_) | CoreError::Inference(_) | CoreError::Io(_) => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        };
        Self(status, e.to_string())
    }
}

impl From<MultipartError> for ApiError {
    fn from(e: MultipartError) -> Self {
        let status = e.status();
        let msg = if status == StatusCode::PAYLOAD_TOO_LARGE {
            "file tải lên vượt giới hạn dung lượng".to_string()
        } else {
            format!("dữ liệu multipart không hợp lệ: {}", e.body_text())
        };
        Self(status, msg)
    }
}

impl From<tokio::task::JoinError> for ApiError {
    fn from(e: tokio::task::JoinError) -> Self {
        Self(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("tác vụ xử lý bị dừng: {e}"),
        )
    }
}

// ---------- form parsing ----------

struct UploadedFile {
    name: String,
    bytes: Vec<u8>,
}

struct Form {
    files: Vec<UploadedFile>,
    background: Background,
    output: OutputKind,
    model: Option<String>,
}

async fn read_form(mut mp: Multipart, max_files: usize) -> Result<Form, ApiError> {
    let mut form = Form {
        files: Vec::new(),
        background: Background::Transparent,
        output: OutputKind::Cutout,
        model: None,
    };
    while let Some(field) = mp.next_field().await? {
        match field.name().unwrap_or_default() {
            "image" | "images" | "file" | "files" => {
                if form.files.len() >= max_files {
                    return Err(ApiError::bad_request(format!(
                        "tối đa {max_files} ảnh mỗi lần"
                    )));
                }
                let name = field
                    .file_name()
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("image-{}", form.files.len() + 1));
                let bytes = field.bytes().await?.to_vec();
                form.files.push(UploadedFile { name, bytes });
            }
            "bg" | "background" => {
                form.background = field
                    .text()
                    .await?
                    .parse()
                    .map_err(|e: CoreError| ApiError::bad_request(e.to_string()))?;
            }
            "output" => {
                form.output = match field.text().await?.trim() {
                    "mask" => OutputKind::Mask,
                    "" | "cutout" => OutputKind::Cutout,
                    other => {
                        return Err(ApiError::bad_request(format!(
                            "output không hợp lệ: {other} (cutout hoặc mask)"
                        )));
                    }
                };
            }
            "model" => form.model = Some(field.text().await?),
            _ => {} // ignore unknown fields
        }
    }
    if form.files.is_empty() {
        return Err(ApiError::bad_request("thiếu file ảnh (trường `image`)"));
    }
    Ok(form)
}

// ---------- handlers ----------

async fn health(State(st): State<AppState>) -> impl IntoResponse {
    #[derive(Serialize)]
    struct Health {
        status: &'static str,
        version: &'static str,
        jobs: usize,
        /// models the UI can offer, the first one is the default
        models: Vec<crate::models::ModelChoice>,
        /// id of the model in memory
        model: Option<String>,
        #[serde(flatten)]
        engine: Option<matteforge_core::EngineStatus>,
    }
    let current = st.models.current();
    let engine = current.as_ref().map(|(_, e)| e.status());
    Json(Health {
        status: if engine.as_ref().is_some_and(|e| e.model_loaded) {
            "ok"
        } else {
            "degraded"
        },
        version: env!("CARGO_PKG_VERSION"),
        jobs: st.jobs,
        models: st.models.choices().to_vec(),
        model: current.map(|(id, _)| id),
        engine,
    })
}

/// Engine for the requested model; loading (or switching) happens off the async runtime.
async fn engine_for(st: &AppState, model: Option<String>) -> Result<Arc<Engine>, ApiError> {
    let models = st.models.clone();
    tokio::task::spawn_blocking(move || models.get(model.as_deref()))
        .await?
        .map_err(ApiError::bad_request)
}

async fn remove(State(st): State<AppState>, mp: Multipart) -> Result<Response, ApiError> {
    single(st, mp, OutputKind::Cutout).await
}

async fn mask(State(st): State<AppState>, mp: Multipart) -> Result<Response, ApiError> {
    single(st, mp, OutputKind::Mask).await
}

async fn single(st: AppState, mp: Multipart, output: OutputKind) -> Result<Response, ApiError> {
    let form = read_form(mp, 1).await?;
    let file = form
        .files
        .into_iter()
        .next()
        .expect("read_form guarantees one file");
    let opts = ProcessOptions {
        background: form.background,
        output,
    };

    let _permit = st
        .permits
        .acquire()
        .await
        .expect("semaphore is never closed");
    let engine = engine_for(&st, form.model).await?;
    let bytes = file.bytes;
    let out = tokio::task::spawn_blocking(move || engine.process(&bytes, &opts)).await??;

    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
    headers.insert(
        header::CONTENT_DISPOSITION,
        content_disposition(&output_name(&file.name, output)),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if let Ok(v) = HeaderValue::from_str(&serde_json::to_string(&out.timings).unwrap_or_default()) {
        headers.insert("x-matteforge-timings", v);
    }
    tracing::info!(file = %file.name, w = out.width, h = out.height, ms = out.timings.total_ms as u64, "xong");
    Ok((headers, out.png).into_response())
}

async fn batch(State(st): State<AppState>, mp: Multipart) -> Result<Response, ApiError> {
    let form = read_form(mp, st.max_batch_files).await?;
    let count = form.files.len();
    let opts = ProcessOptions {
        background: form.background,
        output: form.output,
    };
    let model = form.model;
    let items: Vec<BatchItem> = form
        .files
        .into_iter()
        .map(|f| BatchItem {
            name: f.name,
            bytes: f.bytes,
        })
        .collect();

    // a batch takes every permit: single requests wait instead of doubling RAM use
    let _permits = st
        .permits
        .acquire_many(st.jobs as u32)
        .await
        .expect("semaphore is never closed");
    let engine = engine_for(&st, model).await?;
    let jobs = st.jobs;
    let (zip, summary) = tokio::task::spawn_blocking(move || {
        let results = process_batch(&engine, items, &opts, jobs);
        // the model being absent fails every item; report that as one clear error
        if let Some(Err(e @ CoreError::ModelUnavailable(_))) = results.first().map(|r| &r.result) {
            return Err(ApiError::from(CoreError::ModelUnavailable(e.to_string())));
        }
        let mut buf = Cursor::new(Vec::new());
        let summary = write_zip(&mut buf, &results, opts.output)?;
        Ok((buf.into_inner(), summary))
    })
    .await??;

    tracing::info!(
        files = count,
        ok = summary.ok,
        failed = summary.failed,
        "xong lô ảnh"
    );
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/zip"),
    );
    headers.insert(
        header::CONTENT_DISPOSITION,
        content_disposition("matteforge.zip"),
    );
    if let Ok(v) = HeaderValue::from_str(&serde_json::to_string(&summary).unwrap_or_default()) {
        headers.insert("x-matteforge-summary", v);
    }
    Ok((headers, zip).into_response())
}

/// `attachment` header that survives Vietnamese file names (RFC 6266 / 5987).
fn content_disposition(name: &str) -> HeaderValue {
    let ascii: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || ".-_".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    let encoded: String = name
        .bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b".-_".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect();
    HeaderValue::from_str(&format!(
        "attachment; filename=\"{ascii}\"; filename*=UTF-8''{encoded}"
    ))
    .unwrap_or_else(|_| HeaderValue::from_static("attachment"))
}

// ---------- embedded UI ----------

/// Built React app (`web/dist`). In debug builds files are read from disk at request time,
/// so `npm run build` is picked up without recompiling; release builds embed them.
#[derive(RustEmbed)]
#[folder = "../../web/dist/"]
#[allow_missing = true]
struct Assets;

const NO_UI: &str = r#"<!doctype html><meta charset="utf-8"><title>MatteForge</title>
<body style="font-family:system-ui;max-width:40rem;margin:4rem auto;line-height:1.6">
<h1>MatteForge-RS</h1><p>API đang chạy nhưng giao diện chưa được build.</p>
<pre>cd web
npm install
npm run build</pre><p>Hoặc chạy giao diện ở chế độ phát triển: <code>npm run dev</code> rồi mở http://localhost:5173.</p>
<p>Kiểm tra trạng thái: <a href="/api/health">/api/health</a></p></body>"#;

async fn static_files(uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    if path.starts_with("api/") {
        return ApiError(StatusCode::NOT_FOUND, "không có API này".into()).into_response();
    }
    let path = if path.is_empty() { "index.html" } else { path };
    if let Some(file) = Assets::get(path) {
        let mime = mime_guess::from_path(path).first_or_octet_stream();
        // Vite puts content hashes in asset names, so they can be cached forever
        let cache = if path.starts_with("assets/") {
            "public, max-age=31536000, immutable"
        } else {
            "no-cache"
        };
        return (
            [
                (header::CONTENT_TYPE, mime.as_ref().to_owned()),
                (header::CACHE_CONTROL, cache.to_owned()),
            ],
            file.data,
        )
            .into_response();
    }
    // client-side routes fall back to the SPA entry
    match Assets::get("index.html") {
        Some(file) => Html(file.data).into_response(),
        None => Html(NO_UI).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use http_body_util::BodyExt;
    use matteforge_core::{EngineConfig, image};
    use tower::ServiceExt;

    fn app() -> Router {
        let choice = crate::models::ModelChoice {
            id: "quality".into(),
            label: "Chất lượng cao".into(),
            path: "missing.onnx".into(),
        };
        let models = crate::models::Models::new(EngineConfig::default(), vec![choice]);
        models.get(None).unwrap();
        let state = AppState {
            models: Arc::new(models),
            permits: Arc::new(Semaphore::new(2)),
            jobs: 2,
            max_batch_files: 3,
        };
        router(state, 1 << 20, 4 << 20)
    }

    fn multipart(parts: &[(&str, Option<&str>, &[u8])]) -> Request {
        let boundary = "XBOUNDARYX";
        let mut body = Vec::new();
        for (name, filename, data) in parts {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            match filename {
                Some(f) => body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"; filename=\"{f}\"\r\nContent-Type: application/octet-stream\r\n\r\n").as_bytes(),
                ),
                None => body.extend_from_slice(format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes()),
            }
            body.extend_from_slice(data);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        axum::http::Request::post("/api/remove")
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .unwrap()
    }

    type Request = axum::http::Request<Body>;

    fn png() -> Vec<u8> {
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::new(8, 8));
        matteforge_core::pipeline::encode_png(&img).unwrap()
    }

    async fn json(res: Response) -> serde_json::Value {
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap()
    }

    #[tokio::test]
    async fn health_reports_missing_model() {
        let res = app()
            .oneshot(
                axum::http::Request::get("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let v = json(res).await;
        assert_eq!(v["status"], "degraded");
        assert_eq!(v["model_loaded"], false);
        assert_eq!(v["model"], "quality");
        assert_eq!(v["models"][0]["id"], "quality");
    }

    #[tokio::test]
    async fn remove_without_file_is_400() {
        let res = app()
            .oneshot(multipart(&[("bg", None, b"white")]))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn bad_color_is_400() {
        let img = png();
        let res = app()
            .oneshot(multipart(&[
                ("image", Some("a.png"), &img),
                ("bg", None, b"#zzzzzz"),
            ]))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn corrupt_file_is_422() {
        let res = app()
            .oneshot(multipart(&[(
                "image",
                Some("giả mạo.jpg"),
                b"this is not a jpeg",
            )]))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn valid_image_without_model_is_503() {
        let img = png();
        let res = app()
            .oneshot(multipart(&[("image", Some("ảnh thẻ.png"), &img)]))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn oversized_upload_is_413() {
        let big = vec![0u8; 2 << 20];
        let res = app()
            .oneshot(multipart(&[("image", Some("big.png"), &big)]))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn unknown_api_is_404_json() {
        let res = app()
            .oneshot(
                axum::http::Request::get("/api/nope")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn disposition_encodes_vietnamese() {
        let v = content_disposition("ảnh.png");
        let s = v.to_str().unwrap();
        assert!(s.contains("filename*=UTF-8''%E1%BA%A3nh.png"), "{s}");
    }
}
