"""PyTorch side of MatteForge: export BiRefNet_lite to ONNX at any input size, and make
reference masks with the original PyTorch model (to check the Rust pipeline against it).

Runs in WSL (Smart App Control blocks the PyTorch DLLs on this Windows machine):

    python3 -m venv ~/torch
    ~/torch/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    ~/torch/bin/pip install -r tools/requirements-torch.txt

    # ONNX with a 512x512 input (about 4x less compute than 1024)
    ~/torch/bin/python tools/birefnet_torch.py export --size 512 models/BiRefNet_lite-512.onnx

    # reference masks at the original image size, from PyTorch at 1024x1024
    ~/torch/bin/python tools/birefnet_torch.py reference <image dir> <mask dir> --limit 10

Weights: Hugging Face `ZhengPeng7/BiRefNet_lite` (MIT). Loading uses the author's model code from
that repository (`trust_remote_code`), pinned to REVISION below.
"""

import argparse
import pathlib
import time

import numpy as np
import torch
from PIL import Image, ImageOps

REPO = "ZhengPeng7/BiRefNet_lite"
REVISION = "main"  # pin a commit hash here once a version is validated
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def load_model() -> torch.nn.Module:
    from transformers import AutoModelForImageSegmentation

    t = time.perf_counter()
    model = AutoModelForImageSegmentation.from_pretrained(REPO, revision=REVISION, trust_remote_code=True)
    model.eval()
    print(f"loaded {REPO}@{REVISION} in {time.perf_counter() - t:.1f} s")
    return model


class FinalMask(torch.nn.Module):
    """BiRefNet returns a list of predictions; keep only the last (full resolution) one, as logits."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        return out[-1] if isinstance(out, (list, tuple)) else out


def preprocess(img: Image.Image, size: int) -> torch.Tensor:
    """Same steps as crates/core/src/preprocess.rs: resize, /255, ImageNet mean/std, NCHW."""
    small = img.resize((size, size), Image.BILINEAR)
    arr = (np.asarray(small, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


def deform_conv2d_grid_sample(input, offset, weight, bias=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1), mask=None):
    """Drop-in for torchvision.ops.deform_conv2d (groups=1) built from grid_sample + matmul.

    torchvision's op has no ONNX export; written this way the standard exporter emits one
    GridSample per layer, which ONNX Runtime runs with a native kernel, instead of the long
    Transpose/Mul/Sum/GatherND chains of the official BiRefNet ONNX files.
    Bilinear sampling with zero padding and align_corners=True matches torchvision exactly,
    including samples that fall outside the image.
    """
    import torch.nn.functional as F

    pair = lambda v: tuple(v) if isinstance(v, (tuple, list)) else (v, v)  # noqa: E731
    (sh, sw), (ph, pw), (dh, dw) = pair(stride), pair(padding), pair(dilation)
    n, c, h, w = input.shape
    cout, cin, kh, kw = weight.shape
    if cin != c:
        raise NotImplementedError("grouped deformable convolution is not supported")
    k = kh * kw
    ho, wo = offset.shape[-2:]
    g = offset.shape[1] // (2 * k)  # offset groups
    dt = input.dtype

    ys = torch.arange(ho, dtype=dt) * sh - ph
    xs = torch.arange(wo, dtype=dt) * sw - pw
    ky = (torch.arange(kh, dtype=dt) * dh).repeat_interleave(kw)  # kernel rows, row-major
    kx = (torch.arange(kw, dtype=dt) * dw).repeat(kh)
    off = offset.reshape(n, g, k, 2, ho, wo)  # torchvision layout: (dy, dx) per kernel tap
    py = ys.view(1, 1, 1, ho, 1) + ky.view(1, 1, k, 1, 1) + off[:, :, :, 0]
    px = xs.view(1, 1, 1, 1, wo) + kx.view(1, 1, k, 1, 1) + off[:, :, :, 1]
    gx = px * (2.0 / max(w - 1, 1)) - 1.0
    gy = py * (2.0 / max(h - 1, 1)) - 1.0
    grid = torch.stack([gx, gy], dim=-1).reshape(n * g, k * ho, wo, 2)

    sampled = F.grid_sample(input.reshape(n * g, c // g, h, w), grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    sampled = sampled.reshape(n, g, c // g, k, ho, wo)
    if mask is not None:
        sampled = sampled * mask.reshape(n, g, 1, k, ho, wo)
    out = torch.matmul(weight.reshape(cout, c * k), sampled.reshape(n, c * k, ho * wo)).reshape(n, cout, ho, wo)
    return out if bias is None else out + bias.view(1, -1, 1, 1)


def check_deform_replacement() -> None:
    """Compare against torchvision on random data, with offsets that reach outside the image."""
    from torchvision.ops import deform_conv2d

    gen = torch.Generator().manual_seed(0)
    for kh, kw, pad, stride in [(3, 3, 1, 1), (7, 7, 3, 1), (1, 1, 0, 1), (3, 3, 1, 2)]:
        x = torch.randn(2, 6, 11, 13, generator=gen)
        wgt = torch.randn(5, 6, kh, kw, generator=gen)
        b = torch.randn(5, generator=gen)
        ho = (11 + 2 * pad - kh) // stride + 1
        wo = (13 + 2 * pad - kw) // stride + 1
        off = torch.randn(2, 2 * kh * kw, ho, wo, generator=gen) * 4
        m = torch.rand(2, kh * kw, ho, wo, generator=gen) * 2
        ref = deform_conv2d(x, off, wgt, b, stride=stride, padding=pad, mask=m)
        got = deform_conv2d_grid_sample(x, off, wgt, b, stride=(stride, stride), padding=pad, mask=m)
        err = (ref - got).abs().max().item()
        assert err < 1e-4, f"kernel {kh}x{kw}: max error {err}"
    print("deform_conv2d replacement matches torchvision")


def patch_deform_conv(model: torch.nn.Module) -> int:
    """Point every model-code module that imported deform_conv2d at the grid_sample version."""
    import sys

    patched = 0
    for name, mod in list(sys.modules.items()):
        if "transformers_modules" in name and hasattr(mod, "deform_conv2d"):
            mod.deform_conv2d = deform_conv2d_grid_sample
            patched += 1
    return patched


def cmd_export(args: argparse.Namespace) -> None:
    check_deform_replacement()
    model = load_model()
    net = FinalMask(model)
    dummy = torch.randn(1, 3, args.size, args.size, generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        ref = net(dummy).numpy()  # original model, torchvision deform_conv2d

    print(f"patched deform_conv2d in {patch_deform_conv(model)} module(s)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with torch.inference_mode():
        torch.onnx.export(
            net,
            (dummy,),
            str(args.out),
            input_names=["input_image"],
            output_names=["output_image"],
            opset_version=args.opset,
            dynamo=False,
            do_constant_folding=True,
        )
    print(f"exported {args.out} ({args.out.stat().st_size / 2**20:.0f} MB) in {time.perf_counter() - t:.0f} s")

    if not args.no_check:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(str(args.out), so, providers=["CPUExecutionProvider"])
        t = time.perf_counter()
        got = sess.run(None, {"input_image": dummy.numpy()})[0]
        run_s = time.perf_counter() - t
        sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
        diff = np.abs(sig(got) - sig(ref)).max()
        print(f"ONNX Runtime vs original PyTorch: max |prob diff| = {diff:.2e}, shape {got.shape}, run {run_s:.2f} s")


def cmd_reference(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads or torch.get_num_threads())
    net = FinalMask(load_model())
    files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_EXT)[: args.limit or None]
    args.output.mkdir(parents=True, exist_ok=True)
    for p in files:
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        t = time.perf_counter()
        with torch.inference_mode():
            prob = net(preprocess(img, args.size)).sigmoid()[0, 0].numpy()
        mask = Image.fromarray((prob * 255).round().astype(np.uint8)).resize(img.size, Image.BILINEAR)
        mask.save(args.output / f"{p.stem}.png")
        print(f"{p.name}  {img.size[0]}x{img.size[1]}  {time.perf_counter() - t:.1f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("export", help="export ONNX with a fixed square input size")
    e.add_argument("out", type=pathlib.Path)
    e.add_argument("--size", type=int, default=1024)
    e.add_argument("--opset", type=int, default=17)
    e.add_argument("--no-check", action="store_true", help="skip the ONNX vs PyTorch comparison")
    e.set_defaults(func=cmd_export)

    r = sub.add_parser("reference", help="PyTorch masks at the original image size")
    r.add_argument("input", type=pathlib.Path)
    r.add_argument("output", type=pathlib.Path)
    r.add_argument("--size", type=int, default=1024)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--threads", type=int, default=0)
    r.set_defaults(func=cmd_reference)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
