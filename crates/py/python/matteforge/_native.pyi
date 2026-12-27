"""Kiểu cho phần mở rộng Rust (crates/py/src/lib.rs)."""

from os import PathLike

import numpy as np
import numpy.typing as npt

__version__: str

RGB = npt.NDArray[np.uint8]
"""(H, W, 3) RGB, hoặc (H, W, 4) RGBA (kênh alpha bị bỏ qua), uint8."""
Gray = npt.NDArray[np.uint8]
"""(H, W) uint8."""

class Engine:
    """Mô hình BiRefNet nạp một lần, dùng chung được cho nhiều luồng Python."""

    def __init__(
        self,
        model: str | PathLike[str],
        *,
        gpu: bool = False,
        input_size: int = 1024,
        decontaminate: bool = True,
        threads: int = 0,
        linear: bool = False,
    ) -> None:
        """Nạp mô hình ONNX. `gpu=True` thử CUDA trước, không được thì chạy CPU.
        `threads`: số luồng ONNX Runtime (0: tự chọn). `linear=True`: thu phóng, khử viền và
        ghép nền trong không gian sáng tuyến tính. Lỗi nạp mô hình: RuntimeError."""

    @property
    def device(self) -> str:
        """"cpu", "cuda" hoặc "directml": nơi mô hình thực sự chạy."""

    @property
    def input_size(self) -> int:
        """Cạnh ảnh vuông đưa vào mô hình."""

    @property
    def model(self) -> str: ...
    def alpha(self, image: RGB) -> Gray:
        """Mặt nạ alpha (H, W) đúng độ phân giải ảnh gốc."""

    def remove(self, image: RGB, background: str = "transparent") -> npt.NDArray[np.uint8]:
        """Ảnh đã tách nền: (H, W, 4) RGBA khi background="transparent", ngược lại
        (H, W, 3) RGB trên màu nền ("white", "black", "#rrggbb")."""

def resize(image: RGB, width: int, height: int, *, linear: bool = False) -> npt.NDArray[np.uint8]:
    """Thu phóng SIMD (fast_image_resize), trả (height, width, 3). `linear=True`: lấy trung
    bình trong không gian sáng tuyến tính (sRGB -> tuyến tính -> thu phóng -> sRGB)."""

def upscale_alpha(
    mask: Gray, width: int, height: int, low: int = 8, high: int = 247
) -> Gray:
    """Phóng mặt nạ của mô hình về width x height, rồi đưa giá trị <= low về 0, >= high về 255."""

def decontaminate(image: RGB, alpha: Gray, *, linear: bool = False) -> npt.NDArray[np.uint8]:
    """Khử viền màu nền cũ (blur fusion), trả (H, W, 3)."""

def compose(
    image: RGB, alpha: Gray, background: str = "transparent", *, linear: bool = False
) -> npt.NDArray[np.uint8]:
    """Ghép alpha: (H, W, 4) RGBA hoặc (H, W, 3) trên màu nền (trộn trong không gian tuyến
    tính khi linear=True). Không khử viền."""

def postprocess(
    image: RGB,
    mask: Gray,
    background: str = "transparent",
    decontaminate: bool = True,
    *,
    linear: bool = False,
) -> npt.NDArray[np.uint8]:
    """Toàn bộ các bước sau mô hình như Engine.remove: phóng + chỉnh mặt nạ (kích thước bất
    kỳ) về cỡ ảnh, khử viền (tùy chọn), ghép."""

def decode(data: bytes, *, max_megapixels: int = 64) -> npt.NDArray[np.uint8]:
    """Giải mã tệp ảnh (bytes) thành (H, W, 3) RGB đã xoay đúng chiều: JPEG, PNG, WebP và ảnh
    RAW của máy ảnh (CR2, NEF, ARW, DNG, ...) khi bản dựng có tính năng `raw` (mặc định).
    Ảnh lớn hơn `max_megapixels` bị từ chối (ValueError) trước khi giải mã điểm ảnh."""

def supports_raw() -> bool:
    """True khi bản dựng này đọc được ảnh RAW."""

def set_parallel(enabled: bool) -> None:
    """Song song bên trong mỗi lời gọi (mặc định True). Đặt False khi chính Python đã chạy nhiều
    ảnh trên nhiều luồng (ThreadPoolExecutor): mỗi lời gọi khi đó ở trên một lõi riêng.
    Không đổi số luồng ONNX Runtime (xem Engine(threads=...))."""

def _input_address(image: RGB) -> int: ...
