"""Camera RAW decoding: matteforge.decode (rawloader + parallel development in Rust) against
rawpy (LibRaw, C++), the usual way to read RAW files from Python.

  python tools/bench_raw.py DIR [--json out.json] [--reps 3]

Both read the file and produce an 8-bit sRGB image with the camera white balance and a
bilinear demosaic (rawpy: demosaic_algorithm=LINEAR, no auto-brightening), so the work is
comparable; LibRaw also handles highlights and lens data our simple development skips.
The sample files come from https://raw.pixls.us (released CC0 by their uploaders).
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

import matteforge as mf

try:
    import rawpy
except ImportError:  # optional baseline
    rawpy = None

EXT = {".cr2", ".nef", ".arw", ".dng", ".pef", ".orf", ".rw2", ".raf"}


def timed(fn, reps):
    fn()
    out = []
    for _ in range(reps):
        s = time.perf_counter()
        fn()
        out.append((time.perf_counter() - s) * 1000.0)
    return statistics.median(out)


def with_rawpy(path):
    with rawpy.imread(str(path)) as raw:
        return raw.postprocess(
            demosaic_algorithm=rawpy.DemosaicAlgorithm.LINEAR,
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=8,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--json")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    files = sorted(p for p in Path(args.dir).iterdir() if p.suffix.lower() in EXT)
    rows = []
    for f in files:
        rust = timed(lambda: mf.decode(f.read_bytes()), args.reps)
        img = mf.decode(f.read_bytes())
        row = {"file": f.name, "megapixels": img.shape[0] * img.shape[1] / 1e6, "rust_ms": rust}
        if rawpy is not None:
            row["rawpy_ms"] = timed(lambda: with_rawpy(f), args.reps)
            row["speedup"] = row["rawpy_ms"] / rust
            ref = with_rawpy(f)
            row["rawpy_shape"] = list(ref.shape)
            row["mean_rgb"] = {"rust": img.reshape(-1, 3).mean(0).round(1).tolist(), "rawpy": ref.reshape(-1, 3).mean(0).round(1).tolist()}
        rows.append(row)
        extra = f"   rawpy {row['rawpy_ms']:7.0f} ms   x{row['speedup']:4.1f}" if rawpy else ""
        print(f"{f.name:<34} {row['megapixels']:5.1f} MP   matteforge {rust:6.0f} ms{extra}", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"rawpy": getattr(rawpy, "__version__", None), "files": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
