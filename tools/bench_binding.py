"""Benchmarks of the Python binding (crates/py), against the NumPy/Pillow reference in
tools/py_pipeline.py doing the same work.

  python tools/bench_binding.py micro   --json out.json   # 16 MP steps called from Python
  python tools/bench_binding.py threads --json out.json   # ThreadPoolExecutor scaling
  python tools/bench_binding.py engine DIR --model M --json out.json   # whole cut-out per image

`micro` also times the same steps in linear light (`linear=True`) and the assignment's KPI
step, resize + color mapping + alpha compositing of one 16 MP image, both ways.

`threads` runs everything after the model (upscale + refine the mask, decontaminate, compose
on white) for a batch of images, 1..16 Python threads, with `mf.set_parallel(False)` so each
Rust call stays on its thread's core: any speed-up comes from Python threads running at the
same time, which only happens if the call releases the GIL (or there is no GIL: python3.15t).
`--parallel` keeps the default instead (every call spreads over all cores).
"""

import argparse
import json
import os
import platform
import statistics
import sys
import sysconfig
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import py_pipeline as ref  # noqa: E402

import matteforge as mf  # noqa: E402


def ms(since):
    return (time.perf_counter() - since) * 1000.0


def median_ms(fn, reps):
    fn()
    times = []
    for _ in range(reps):
        s = time.perf_counter()
        fn()
        times.append(ms(s))
    return statistics.median(times)


def runtime():
    return {
        "python": platform.python_version(),
        "free_threaded": bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
        "gil_enabled": sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True,
        "cpus": os.cpu_count(),
    }


def synthetic(w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([(xx * 255 // w), (yy * 255 // h), ((xx + yy) % 256)], axis=-1).astype(np.uint8)


def py_post(rgb, small):
    """Reference: everything after the model, on white (same steps as mf.postprocess)."""
    h, w = rgb.shape[:2]
    a = ref.refine_alpha(ref.upscale_alpha(small, w, h))
    side = max(w, h)
    fg = ref.estimate_foreground(rgb, a, max(side // 40, 8), max(side // 600, 2))
    return ref.compose_over(fg, a)


def cmd_micro(args):
    w, h = 4896, 3264
    rgb = synthetic(w, h)
    img = Image.fromarray(rgb, "RGB")
    small = np.asarray(ref.resize_to(img, 1024).convert("L"))
    alpha = ref.refine_alpha(ref.upscale_alpha(small, w, h))
    side = max(w, h)
    cases = {
        "resize_to_1024": (lambda: ref.resize_to(img, 1024), lambda: mf.resize(rgb, 1024, 1024)),
        "upscale_mask": (
            lambda: ref.refine_alpha(ref.upscale_alpha(small, w, h)),
            lambda: mf.upscale_alpha(small, w, h),
        ),
        "compose_rgba": (lambda: ref.compose_rgba(rgb, alpha), lambda: mf.compose(rgb, alpha)),
        "compose_over_white": (lambda: ref.compose_over(rgb, alpha), lambda: mf.compose(rgb, alpha, "white")),
        "decontaminate": (
            lambda: ref.estimate_foreground(rgb, alpha, side // 40, side // 600),
            lambda: mf.decontaminate(rgb, alpha),
        ),
        "postprocess_white": (lambda: py_post(rgb, small), lambda: mf.postprocess(rgb, small, "white")),
        # the same steps with the arithmetic in linear light (sRGB -> linear -> ... -> sRGB)
        "resize_to_1024_linear": (
            lambda: ref.resize_linear(rgb, 1024, 1024),
            lambda: mf.resize(rgb, 1024, 1024, linear=True),
        ),
        "compose_over_white_linear": (
            lambda: ref.compose_over_linear(rgb, alpha),
            lambda: mf.compose(rgb, alpha, "white", linear=True),
        ),
        "decontaminate_linear": (
            lambda: ref.estimate_foreground(rgb, alpha, side // 40, side // 600, linear=True),
            lambda: mf.decontaminate(rgb, alpha, linear=True),
        ),
        # the KPI of the assignment: resize + color mapping + alpha compositing of one 16 MP
        # image (shrink for the model, mask back to full size, blend over a color)
        "kpi_srgb": (
            lambda: (ref.resize_to(img, 1024), ref.compose_over(rgb, ref.refine_alpha(ref.upscale_alpha(small, w, h)))),
            lambda: (mf.resize(rgb, 1024, 1024), mf.compose(rgb, mf.upscale_alpha(small, w, h), "white")),
        ),
        "kpi_linear": (
            lambda: (
                ref.resize_linear(rgb, 1024, 1024),
                ref.compose_over_linear(rgb, ref.refine_alpha(ref.upscale_alpha(small, w, h))),
            ),
            lambda: (
                mf.resize(rgb, 1024, 1024, linear=True),
                mf.compose(rgb, mf.upscale_alpha(small, w, h), "white", linear=True),
            ),
        ),
    }
    only = set(args.only or cases)
    out = {"runtime": runtime(), "steps": {}}
    for name, (py_fn, rs_fn) in cases.items():
        if name not in only:
            continue
        slow = name.startswith(("decontaminate", "postprocess"))
        p = median_ms(py_fn, 3 if slow else 10)
        r = median_ms(rs_fn, 5 if slow else 20)
        out["steps"][name] = {"python_ms": p, "rust_ms": r, "speedup": p / r}
        print(f"{name:<20} Python {p:>9.1f} ms   Rust (từ Python) {r:>8.1f} ms   x{p / r:5.1f}", flush=True)
    # cost of crossing the boundary: a call that does almost nothing
    one, one_a = np.zeros((1, 1, 3), np.uint8), np.zeros((1, 1), np.uint8)
    n = 20000
    s = time.perf_counter()
    for _ in range(n):
        mf.compose(one, one_a)
    out["call_overhead_us"] = ms(s) * 1000.0 / n
    print(f"chi phí một lời gọi (ảnh 1x1): {out['call_overhead_us']:.2f} µs")
    write(args.json, out)


def cmd_threads(args):
    w, h, n = args.width, args.height, args.images
    mf.set_parallel(args.parallel)
    rng = np.random.default_rng(0)
    base = synthetic(w, h)
    imgs = [np.ascontiguousarray(np.roll(base, i * 37, axis=1)) for i in range(n)]
    yy, xx = np.mgrid[0:1024, 0:1024]
    small = (((xx - 512) ** 2 + (yy - 512) ** 2 < 380**2) * 255).astype(np.uint8)
    small = np.clip(small.astype(int) + rng.integers(-20, 20, small.shape), 0, 255).astype(np.uint8)
    impls = {"rust": lambda im: mf.postprocess(im, small, "white"), "python": lambda im: py_post(im, small)}
    out = {"runtime": runtime(), "parallel_calls": args.parallel, "images": n, "size": [w, h], "results": {}}
    for name in args.impl:
        fn = impls[name]
        fn(imgs[0])
        rows = []
        for t in args.threads:
            s = time.perf_counter()
            with ThreadPoolExecutor(t) as pool:
                list(pool.map(fn, imgs))
            sec = ms(s) / 1000.0
            rows.append({"threads": t, "seconds": sec, "images_per_s": n / sec})
            print(f"{name:<6} {t:>2} luồng: {sec:7.2f} s  {n / sec:6.2f} ảnh/s  x{rows[0]['seconds'] / sec:4.2f}", flush=True)
        out["results"][name] = rows
    write(args.json, out)


def cmd_engine(args):
    files = sorted(p for p in Path(args.dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    files = files[: args.limit]
    eng = mf.Engine(args.model, gpu=args.gpu)
    print(eng)
    eng.remove(np.asarray(Image.open(files[0]).convert("RGB")))  # warm-up (CUDA kernels, arenas)
    rows = []
    for f in files:
        s = time.perf_counter()
        img = np.asarray(Image.open(f).convert("RGB"))
        dec = ms(s)
        s = time.perf_counter()
        eng.remove(img)
        rows.append({"file": f.name, "megapixels": img.shape[0] * img.shape[1] / 1e6, "decode_ms": dec, "remove_ms": ms(s)})
    med = statistics.median(r["remove_ms"] for r in rows)
    print(f"{len(rows)} ảnh, Engine.remove trung vị {med:.0f} ms (chưa gồm giải mã)")
    write(args.json, {"runtime": runtime(), "device": eng.device, "model": Path(args.model).name, "median_remove_ms": med, "images": rows})


def write(path, data):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("micro")
    m.add_argument("--json")
    m.add_argument("--only", nargs="+", help="run only these steps")
    t = sub.add_parser("threads")
    t.add_argument("--json")
    t.add_argument("--images", type=int, default=32)
    t.add_argument("--width", type=int, default=2048)
    t.add_argument("--height", type=int, default=1536)
    t.add_argument("--threads", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2, 4, 8, 16])
    t.add_argument("--parallel", action="store_true", help="keep each Rust call spread over all cores")
    t.add_argument("--impl", nargs="+", default=["rust", "python"], choices=["rust", "python"])
    e = sub.add_parser("engine")
    e.add_argument("dir")
    e.add_argument("--model", required=True)
    e.add_argument("--gpu", action="store_true")
    e.add_argument("--limit", type=int, default=20)
    e.add_argument("--json")
    args = ap.parse_args()
    {"micro": cmd_micro, "threads": cmd_threads, "engine": cmd_engine}[args.cmd](args)


if __name__ == "__main__":
    main()
