"""Convert the BiRefNet_lite ONNX model to FP16 weights and activations (for the GPU).

Inputs and outputs stay float32 (keep_io_types), so the Rust code does not change. The CPU
gains nothing from FP16 (most CPU kernels are float32 only); on an RTX GPU it halves the
memory traffic and can use tensor cores.

  python convert_fp16.py models/BiRefNet_lite.onnx models/BiRefNet_lite-fp16.onnx
"""

import sys

import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16


def main():
    src, dst = sys.argv[1], sys.argv[2]
    model = onnx.load(src)
    # onnxruntime's converter handles Cast nodes correctly (onnxconverter-common leaves Cast
    # outputs typed float32 and the model no longer loads). Resize, GridSample and Range stay float32:
    # their coordinates lose too much precision in half floats.
    fp16 = convert_float_to_float16(model, keep_io_types=True, op_block_list=["Resize", "GridSample", "Range"])
    onnx.save(fp16, dst)
    print(f"{src} -> {dst}")


if __name__ == "__main__":
    main()
