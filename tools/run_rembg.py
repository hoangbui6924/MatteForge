"""Run rembg (the reference Python tool named in the project brief) on a folder, with timings.

rembg's "birefnet-general-lite" session is the same BiRefNet_lite network. By default it
downloads the official ONNX file; rembg reuses any file already at
$U2NET_HOME/birefnet-general-lite.onnx without a checksum, so scripts/experiments.sh points
U2NET_HOME at a folder holding a link to our own export to compare like with like.

With its defaults (memory arena on) rembg ran out of the 7.6 GB of the test machine after
one image of the official model; --no-arena turns the arena off, as the Rust engine does.

  python run_rembg.py <in dir> <out dir> [--mask] [--no-arena] [--csv times.csv]
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--mask", action="store_true", help="write the mask instead of the cutout")
    ap.add_argument("--no-arena", action="store_true", help="turn off the CPU memory arena")
    ap.add_argument("--csv")
    args = ap.parse_args()

    import onnxruntime as ort
    from rembg import new_session, remove

    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = not args.no_arena
    session = new_session("birefnet-general-lite", sess_opts=so, providers=["CPUExecutionProvider"])
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(args.input).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    rows = []
    for p in files:
        data = p.read_bytes()
        s = time.perf_counter()
        png = remove(data, session=session, only_mask=args.mask)
        ms = (time.perf_counter() - s) * 1000.0
        (out_dir / (p.stem + (".mask.png" if args.mask else ".png"))).write_bytes(png)
        rows.append((p.name, ms))
        print(f"{p.name:<45} {ms:>7.0f} ms", flush=True)
    print(f"\n{len(rows)} images, median {statistics.median(r[1] for r in rows):.0f} ms/image")
    if args.csv:
        with open(args.csv, "w", encoding="utf-8") as fh:
            fh.write("name,total_ms\n")
            fh.writelines(f"{n},{ms:.1f}\n" for n, ms in rows)


if __name__ == "__main__":
    main()
