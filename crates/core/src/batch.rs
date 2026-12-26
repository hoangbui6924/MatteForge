//! Many images at once: parallel processing with a cap on concurrency (RAM), and zip output.

use std::{
    collections::HashSet,
    io::{Seek, Write},
    path::Path,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

use crate::{Engine, Error, ProcessOptions, Processed, Result, pipeline::OutputKind};

pub struct BatchItem {
    pub name: String,
    pub bytes: Vec<u8>,
}

pub struct BatchResult {
    pub name: String,
    pub result: Result<Processed>,
}

/// Process `items` with at most `max_parallel` images in flight. Each in-flight 16 MP image
/// needs a few hundred MB during postprocessing, so this bound is what keeps RAM flat.
///
/// The bound is kept by `max_parallel` plain worker threads, not by a small rayon pool: the
/// per-image steps (resize, decontamination, compose) use rayon themselves and must run on the
/// global pool with every core. Inside a `max_parallel`-thread pool they ran on that many
/// threads only, which made post-processing ~3x slower with one image in flight.
pub fn process_batch(
    engine: &Engine,
    items: Vec<BatchItem>,
    opts: &ProcessOptions,
    max_parallel: usize,
) -> Vec<BatchResult> {
    let n = items.len();
    // each slot gives its input up when taken (the bytes are freed as soon as it is done)
    // and receives the result, so results come back in input order
    let inputs: Vec<Mutex<Option<BatchItem>>> =
        items.into_iter().map(|i| Mutex::new(Some(i))).collect();
    let outputs: Vec<Mutex<Option<BatchResult>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..max_parallel.clamp(1, n.max(1)) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let item = lock(&inputs[i]).take().expect("each slot is taken once");
                    let result = engine.process(&item.bytes, opts);
                    *lock(&outputs[i]) = Some(BatchResult {
                        name: item.name,
                        result,
                    });
                }
            });
        }
    });
    outputs
        .into_iter()
        .map(|m| {
            m.into_inner()
                .unwrap_or_else(PoisonError::into_inner)
                .expect("every slot is filled")
        })
        .collect()
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Output file name for an input name: `photo.jpg` -> `photo.png` (`photo.mask.png` for masks).
pub fn output_name(input: &str, output: OutputKind) -> String {
    let stem = Path::new(input)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("image");
    match output {
        OutputKind::Cutout => format!("{stem}.png"),
        OutputKind::Mask => format!("{stem}.mask.png"),
    }
}

#[derive(Debug, Default, serde::Serialize)]
pub struct ZipSummary {
    pub ok: usize,
    pub failed: usize,
}

/// Write successful results as PNG entries (stored, PNG is already compressed). Failures are
/// listed in `loi.txt` so one bad file never sinks the whole batch.
pub fn write_zip<W: Write + Seek>(
    writer: W,
    results: &[BatchResult],
    output: OutputKind,
) -> Result<ZipSummary> {
    let mut zip = ZipWriter::new(writer);
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let mut used = HashSet::new();
    let mut summary = ZipSummary::default();
    let mut errors = String::new();

    for r in results {
        match &r.result {
            Ok(p) => {
                let name = unique(output_name(&r.name, output), &mut used);
                zip.start_file(name, stored).map_err(zip_err)?;
                zip.write_all(&p.png)?;
                summary.ok += 1;
            }
            Err(e) => {
                errors.push_str(&format!("{}: {e}\n", r.name));
                summary.failed += 1;
            }
        }
    }
    if !errors.is_empty() {
        zip.start_file("loi.txt", SimpleFileOptions::default())
            .map_err(zip_err)?;
        zip.write_all(errors.as_bytes())?;
    }
    zip.finish().map_err(zip_err)?;
    Ok(summary)
}

fn unique(name: String, used: &mut HashSet<String>) -> String {
    if used.insert(name.clone()) {
        return name;
    }
    let (stem, ext) = name.rsplit_once('.').unwrap_or((&name, "png"));
    (2..)
        .map(|i| format!("{stem}-{i}.{ext}"))
        .find(|n| used.insert(n.clone()))
        .expect("infinite range")
}

fn zip_err(e: zip::result::ZipError) -> Error {
    Error::Image(format!("lỗi tạo zip: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Timings;
    use std::io::Cursor;

    fn ok(name: &str) -> BatchResult {
        BatchResult {
            name: name.into(),
            result: Ok(Processed {
                png: vec![1, 2, 3],
                width: 1,
                height: 1,
                timings: Timings::default(),
            }),
        }
    }

    #[test]
    fn names() {
        assert_eq!(
            output_name("ảnh sản phẩm.JPG", OutputKind::Cutout),
            "ảnh sản phẩm.png"
        );
        assert_eq!(output_name("a.b.webp", OutputKind::Mask), "a.b.mask.png");
        assert_eq!(output_name("", OutputKind::Cutout), "image.png");
    }

    #[test]
    fn batch_keeps_input_order_and_reports_each_failure() {
        // no model file: every image fails, which is enough to check the bookkeeping
        let engine = Engine::new(crate::EngineConfig {
            model_path: "missing.onnx".into(),
            ..Default::default()
        });
        let items: Vec<BatchItem> = (0..7)
            .map(|i| BatchItem {
                name: format!("{i}.jpg"),
                bytes: vec![0; 8],
            })
            .collect();
        for jobs in [1, 3, 16] {
            let out = process_batch(
                &engine,
                items_clone(&items),
                &ProcessOptions::default(),
                jobs,
            );
            let names: Vec<&str> = out.iter().map(|r| r.name.as_str()).collect();
            assert_eq!(
                names,
                [
                    "0.jpg", "1.jpg", "2.jpg", "3.jpg", "4.jpg", "5.jpg", "6.jpg"
                ]
            );
            assert!(out.iter().all(|r| r.result.is_err()));
        }
        assert!(process_batch(&engine, Vec::new(), &ProcessOptions::default(), 4).is_empty());
    }

    fn items_clone(items: &[BatchItem]) -> Vec<BatchItem> {
        items
            .iter()
            .map(|i| BatchItem {
                name: i.name.clone(),
                bytes: i.bytes.clone(),
            })
            .collect()
    }

    #[test]
    fn zip_dedupes_and_lists_errors() {
        let results = vec![
            ok("x.jpg"),
            ok("x.png"),
            BatchResult {
                name: "bad.jpg".into(),
                result: Err(Error::Decode("hỏng".into())),
            },
        ];
        let mut buf = Cursor::new(Vec::new());
        let s = write_zip(&mut buf, &results, OutputKind::Cutout).unwrap();
        assert_eq!((s.ok, s.failed), (2, 1));

        let archive = zip::ZipArchive::new(Cursor::new(buf.into_inner())).unwrap();
        let mut names: Vec<String> = archive
            .file_names()
            .map(|n| n.unwrap().to_string())
            .collect();
        names.sort();
        assert_eq!(names, ["loi.txt", "x-2.png", "x.png"]);
    }
}
