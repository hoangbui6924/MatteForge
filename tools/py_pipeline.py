"""MatteForge pipeline re-written in Python (Pillow + NumPy + onnxruntime), for comparison.

Same steps and parameters as the Rust code, so speed differences come from the
implementation, not from doing different work:

  decode (Pillow, EXIF rotation, alpha flattened onto white)
  -> resize to 1024 (bilinear) -> normalize to an NCHW float tensor
  -> ONNX model (same .onnx file, onnxruntime CPU)
  -> resize mask back (bilinear) -> snap 8/247 to 0/255
  -> blur-fusion color decontamination (radii side/40 and side/600)
  -> RGBA -> PNG (zlib level 1, like the Rust "Fast" setting)

The NumPy code is vectorized (box blur through cumulative sums), not pixel loops: this is
how a careful Python programmer would write it.

  python py_pipeline.py run <in dir> <out dir> [--mask] [--csv t.csv] [--model m.onnx]
  python py_pipeline.py micro [--json out.json]     # 16 MP stage timings, like cargo bench
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ALPHA_LOW, ALPHA_HIGH = 8, 247


# ---------------------------------------------------------------- stages


def decode(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def resize_to(img: Image.Image, size: int) -> Image.Image:
    return img.resize((size, size), Image.Resampling.BILINEAR)


# sRGB <-> linear light through tables, as crates/core/src/color.rs does: 8-bit -> float
# linear (256 entries) and 16-bit linear -> 8-bit sRGB (65 536 entries)
def _srgb_to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(v):
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


TO_LINEAR = _srgb_to_linear(np.arange(256, dtype=np.float64) / 255.0).astype(np.float32)
TO_SRGB = np.rint(_linear_to_srgb(np.arange(65536, dtype=np.float64) / 65535.0) * 255.0).astype(np.uint8)


def encode_linear(lin: np.ndarray) -> np.ndarray:
    """Linear 0..1 (float) -> 8-bit sRGB through the 16-bit table."""
    return TO_SRGB[(np.clip(lin, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)]


def resize_linear(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear resize in linear light: Pillow has no such mode for 8-bit images, so each
    channel is mapped to float linear values and resized as a 32-bit float ("F") image."""
    lin = TO_LINEAR[rgb]
    chans = [
        np.asarray(Image.fromarray(np.ascontiguousarray(lin[:, :, c]), "F").resize((width, height), Image.Resampling.BILINEAR))
        for c in range(3)
    ]
    return encode_linear(np.stack(chans, axis=-1))


def to_tensor(img: Image.Image) -> np.ndarray:
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def to_mask(out: np.ndarray) -> np.ndarray:
    plane = out.reshape(out.shape[-2], out.shape[-1])
    if plane.min() < 0.0 or plane.max() > 1.0:
        plane = 1.0 / (1.0 + np.exp(-plane))
    return np.clip(np.rint(plane * 255.0), 0, 255).astype(np.uint8)


def upscale_alpha(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.asarray(Image.fromarray(mask, "L").resize((width, height), Image.Resampling.BILINEAR))


_v = np.arange(256)
REFINE_LUT = np.where(
    _v <= ALPHA_LOW,
    0,
    np.where(
        _v >= ALPHA_HIGH,
        255,
        ((_v - ALPHA_LOW) * 255 + (ALPHA_HIGH - ALPHA_LOW) // 2) // (ALPHA_HIGH - ALPHA_LOW),
    ),
).astype(np.uint8)


def refine_alpha(alpha: np.ndarray) -> np.ndarray:
    return REFINE_LUT[alpha]


def _blur_axis(x: np.ndarray, r: int, axis: int) -> np.ndarray:
    n = x.shape[axis]
    c = np.cumsum(x, axis=axis, dtype=np.float64)
    pad = [(0, 0), (0, 0)]
    pad[axis] = (1, 0)
    c = np.pad(c, pad)
    idx = np.arange(n)
    lo, hi = np.maximum(idx - r, 0), np.minimum(idx + r + 1, n)
    count = (hi - lo).astype(np.float64)
    if axis == 1:
        return ((c[:, hi] - c[:, lo]) / count).astype(np.float32)
    return ((c[hi, :] - c[lo, :]) / count[:, None]).astype(np.float32)


def box_blur(x: np.ndarray, r: int) -> np.ndarray:
    """Mean filter of window 2r+1, edges normalized by the clipped window (same as Rust)."""
    return _blur_axis(_blur_axis(x, r, 1), r, 0)


def _blur_fusion(i, f, b, a, blur_a, r):
    eps = 1e-5
    fb = box_blur(f * a, r) / (blur_a + eps)
    bb = box_blur(b * (1.0 - a), r) / (1.0 - blur_a + eps)
    f_new = fb + a * (i - a * fb - (1.0 - a) * bb)
    return np.clip(f_new, 0.0, 1.0), np.clip(bb, 0.0, 1.0)


def estimate_foreground(
    img: np.ndarray, alpha: np.ndarray, large_r: int, small_r: int, linear: bool = False
) -> np.ndarray:
    a = alpha.astype(np.float32) / 255.0
    blur_large = box_blur(a, large_r)
    blur_small = box_blur(a, small_r)
    out = np.empty_like(img)
    for c in range(3):
        ic = TO_LINEAR[img[:, :, c]] if linear else img[:, :, c].astype(np.float32) / 255.0
        f1, b1 = _blur_fusion(ic, ic, ic, a, blur_large, large_r)
        f2, _ = _blur_fusion(ic, f1, b1, a, blur_small, small_r)
        out[:, :, c] = encode_linear(f2) if linear else np.clip(np.rint(f2 * 255.0), 0, 255).astype(np.uint8)
    return out


def compose_rgba(fg: np.ndarray, alpha: np.ndarray) -> Image.Image:
    return Image.fromarray(np.dstack([fg, alpha]), "RGBA")


def compose_over(fg: np.ndarray, alpha: np.ndarray, color=(255, 255, 255)) -> np.ndarray:
    a = alpha.astype(np.uint16)[:, :, None]
    bg = np.array(color, dtype=np.uint16)
    return ((fg.astype(np.uint16) * a + bg * (255 - a) + 127) // 255).astype(np.uint8)


def compose_over_linear(fg: np.ndarray, alpha: np.ndarray, color=(255, 255, 255)) -> np.ndarray:
    """Blend in linear light: decode through the table, mix, encode through the table."""
    a = alpha.astype(np.float32)[:, :, None] * np.float32(1 / 255)
    bg = TO_LINEAR[np.array(color)]
    return encode_linear(TO_LINEAR[fg] * a + bg * (1.0 - a))


def encode_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG", compress_level=1)
    return buf.getvalue()


# ---------------------------------------------------------------- whole pipeline


class Pipeline:
    def __init__(self, model: str, threads: int = 0, decontaminate: bool = True):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = threads
        # same low-memory setting as the Rust engine
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        self.session = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = inp.shape[2] if isinstance(inp.shape[2], int) else 1024
        self.decontaminate = decontaminate

    def process(self, data: bytes, mask_only: bool = False):
        t = {}
        t0 = s = time.perf_counter()
        img = decode(data)
        t["decode_ms"] = _ms(s)

        s = time.perf_counter()
        x = to_tensor(resize_to(img, self.size))
        t["preprocess_ms"] = _ms(s)

        s = time.perf_counter()
        out = self.session.run(None, {self.input_name: x})[0]
        t["infer_ms"] = _ms(s)

        s = time.perf_counter()
        alpha = refine_alpha(upscale_alpha(to_mask(out), img.width, img.height))
        if mask_only:
            result = Image.fromarray(alpha, "L")
        else:
            rgb = np.asarray(img)
            if self.decontaminate:
                side = max(img.width, img.height)
                rgb = estimate_foreground(rgb, alpha, max(side // 40, 8), max(side // 600, 2))
            result = compose_rgba(rgb, alpha)
        t["postprocess_ms"] = _ms(s)

        s = time.perf_counter()
        png = encode_png(result)
        t["encode_ms"] = _ms(s)
        t["total_ms"] = _ms(t0)
        return png, img.size, t


def _ms(since: float) -> float:
    return (time.perf_counter() - since) * 1000.0


def cmd_run(args):
    pipe = Pipeline(args.model, args.threads, not args.no_decontaminate)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(args.input).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    rows, totals = [], []
    for p in files:
        png, (w, h), t = pipe.process(p.read_bytes(), args.mask)
        name = p.stem + (".mask.png" if args.mask else ".png")
        (out_dir / name).write_bytes(png)
        totals.append(t["total_ms"])
        rows.append((p.name, w, h, t))
        print(f"{p.name:<45} {w:>5}x{h:<5} {t['total_ms']:>7.0f} ms (infer {t['infer_ms']:.0f} ms)", flush=True)
    print(f"\n{len(files)} images, median {statistics.median(totals):.0f} ms/image")
    if args.csv:
        keys = ["decode_ms", "preprocess_ms", "infer_ms", "postprocess_ms", "encode_ms", "total_ms"]
        with open(args.csv, "w", encoding="utf-8") as fh:
            fh.write("name,width,height," + ",".join(keys) + "\n")
            for name, w, h, t in rows:
                fh.write(f"{name},{w},{h}," + ",".join(f"{t[k]:.1f}" for k in keys) + "\n")


# ---------------------------------------------------------------- micro benchmark


def cmd_micro(args):
    """Same inputs as crates/core/benches/pipeline.rs: a synthetic 4896x3264 (16 MP) image."""
    w, h = 4896, 3264
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.stack([(xx * 255 // w), (yy * 255 // h), ((xx + yy) % 256)], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, "RGB")
    small = np.asarray(resize_to(img, 1024).convert("L"))
    alpha = refine_alpha(upscale_alpha(small, w, h))
    side = max(w, h)

    cases = {
        "resize_to_1024": lambda: resize_to(img, 1024),
        "preprocess_tensor": lambda: to_tensor(resize_to(img, 1024)),
        "upscale_mask": lambda: upscale_alpha(small, w, h),
        "compose_rgba": lambda: compose_rgba(rgb, alpha),
        "compose_over_white": lambda: compose_over(rgb, alpha),
        "decontaminate": lambda: estimate_foreground(rgb, alpha, side // 40, side // 600),
    }
    results = {}
    for name, fn in cases.items():
        fn()  # warm-up
        reps = 3 if name == "decontaminate" else 10
        times = []
        for _ in range(reps):
            s = time.perf_counter()
            fn()
            times.append(_ms(s))
        results[name] = statistics.median(times)
        print(f"{name:<20} {results[name]:>9.1f} ms (median of {reps})", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("input")
    r.add_argument("output")
    r.add_argument("--model", default="models/BiRefNet_lite.onnx")
    r.add_argument("--mask", action="store_true")
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--no-decontaminate", action="store_true")
    r.add_argument("--csv")
    m = sub.add_parser("micro")
    m.add_argument("--json")
    args = ap.parse_args()
    {"run": cmd_run, "micro": cmd_micro}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
