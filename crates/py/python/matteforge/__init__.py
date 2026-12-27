"""MatteForge: tách nền ảnh (BiRefNet_lite) trên mảng NumPy, lõi viết bằng Rust.

    import numpy as np
    from PIL import Image
    import matteforge

    engine = matteforge.Engine("models/BiRefNet_lite.onnx")       # gpu=True nếu có CUDA
    img = np.asarray(Image.open("anh.jpg").convert("RGB"))         # (H, W, 3) uint8
    # hoặc: img = matteforge.decode(open("anh.NEF", "rb").read())  # đọc được cả ảnh RAW
    rgba = engine.remove(img)                                      # (H, W, 4) uint8
    Image.fromarray(rgba).save("anh.png")

Mọi lời gọi nhả GIL trong lúc Rust làm việc, nên nhiều luồng Python (ThreadPoolExecutor) xử lý
nhiều ảnh song song; khi đó gọi `matteforge.set_parallel(False)` để mỗi lời gọi chạy trên một
lõi riêng thay vì cùng chia nhau mọi lõi. Module khai báo an toàn khi không có GIL: trên CPython free-threaded
(3.14t, 3.15t) import nó không bật lại GIL.

Mảng vào C-contiguous được đọc tại chỗ, không sao chép; mảng kết quả dùng luôn bộ nhớ Rust đã
cấp. Trong lúc một lời gọi đang chạy, không ghi vào mảng đầu vào từ luồng khác.
"""

from ._native import (
    Engine,
    __version__,
    compose,
    decode,
    decontaminate,
    postprocess,
    resize,
    set_parallel,
    supports_raw,
    upscale_alpha,
)

__all__ = [
    "Engine",
    "__version__",
    "compose",
    "decode",
    "decontaminate",
    "postprocess",
    "resize",
    "set_parallel",
    "supports_raw",
    "upscale_alpha",
]
