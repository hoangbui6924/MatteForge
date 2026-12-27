# matteforge (Python)

Thư viện Python của MatteForge-RS: tách nền ảnh bằng BiRefNet_lite (ONNX Runtime) trên mảng
NumPy, lõi viết bằng Rust (PyO3 + maturin).

```python
import numpy as np
from PIL import Image
import matteforge

engine = matteforge.Engine("models/BiRefNet_lite.onnx")          # gpu=True nếu có CUDA
img = np.asarray(Image.open("anh.jpg").convert("RGB"))            # (H, W, 3) uint8
Image.fromarray(engine.remove(img)).save("anh.png")               # (H, W, 4) RGBA
Image.fromarray(engine.remove(img, "white")).save("anh_trang.jpg")
mask = engine.alpha(img)                                          # (H, W) uint8
```

- Mảng vào C-contiguous được đọc tại chỗ (không sao chép); mảng ra dùng luôn bộ nhớ Rust.
- Mọi lời gọi nhả GIL, nên `ThreadPoolExecutor` xử lý nhiều ảnh song song (khi đó gọi
  `matteforge.set_parallel(False)` để mỗi lời gọi ở trên một lõi riêng). Module khai báo
  `gil_used = false`: trên CPython free-threaded (3.14t, 3.15t) GIL vẫn tắt sau khi import.
- Một wheel `abi3` cho mọi CPython ≥ 3.10 có GIL; một wheel `abi3t` (PEP 803) cho CPython ≥ 3.15,
  kể cả bản free-threaded.
- Các bước không cần mô hình: `resize`, `upscale_alpha`, `decontaminate`, `compose`,
  `postprocess`.

## Build

```bash
pip install maturin
cd crates/py
maturin develop --release          # cài vào virtualenv đang dùng
maturin build --release            # tạo wheel trong target/wheels
pytest tests
```

GPU: build với `--no-default-features --features cuda,load-dynamic` và đặt `ORT_DYLIB_PATH`
như `scripts/wsl.sh` (xem README gốc của kho).
