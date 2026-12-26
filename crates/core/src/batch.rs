//! Many images at once: parallel processing with a cap on concurrency (RAM), and zip output.

use std::{
    collections::HashSet,
    io::{Seek, Write},
    path::Path,
};

use rayon::prelude::*;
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
pub fn process_batch(
    engine: &Engine,
    items: Vec<BatchItem>,
    opts: &ProcessOptions,
    max_parallel: usize,
) -> Vec<BatchResult> {
    let run = || {
        items
            .into_par_iter()
            .map(|item| BatchResult {
                result: engine.process(&item.bytes, opts),
                name: item.name,
            })
            .collect()
    };
    match rayon::ThreadPoolBuilder::new()
        .num_threads(max_parallel.max(1))
        .build()
    {
        Ok(pool) => pool.install(run),
        Err(_) => run(),
    }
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
