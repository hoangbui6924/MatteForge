"""Make an INT8 (dynamic quantization) copy of the BiRefNet ONNX model for faster CPU inference.

Weights of MatMul/Gemm (the Swin transformer backbone) are stored as int8; activations stay
float and are quantized on the fly. Convolutions are left in float: dynamic ConvInteger is
often slower than the float kernels on x86.

    pip install -r tools/requirements.txt
    python tools/quantize_int8.py models/BiRefNet_lite.onnx models/BiRefNet_lite.int8.onnx

Then measure speed and quality before adopting it:
    matteforge run <imgs> <out> --mask --model models/BiRefNet_lite.int8.onnx
    matteforge eval <out> <gt>
"""

import argparse
import pathlib
import time

from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=pathlib.Path)
    ap.add_argument("dst", type=pathlib.Path)
    ap.add_argument("--ops", default="MatMul,Gemm", help="op types to quantize (comma separated)")
    ap.add_argument("--skip-preprocess", action="store_true", help="skip shape inference / graph cleanup")
    args = ap.parse_args()

    t = time.perf_counter()
    src = args.src
    if not args.skip_preprocess:
        # shape inference + constant folding makes more nodes quantizable
        pre = args.dst.with_suffix(".pre.onnx")
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        src = pre

    quantize_dynamic(
        str(src),
        str(args.dst),
        op_types_to_quantize=[o.strip() for o in args.ops.split(",") if o.strip()],
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    if src != args.src:
        src.unlink(missing_ok=True)

    mb = lambda p: p.stat().st_size / 2**20  # noqa: E731
    print(f"{args.src} ({mb(args.src):.0f} MB) -> {args.dst} ({mb(args.dst):.0f} MB) in {time.perf_counter() - t:.0f} s")


if __name__ == "__main__":
    main()
