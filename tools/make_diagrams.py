"""Architecture diagram for the report (docs/figures/architecture.png).

  python tools/make_diagrams.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TEXT, TEXT2, EDGE = "#191919", "#666666", "#9c9c9c"
BLUE, BLUE_SOFT = "#257de0", "#e3effc"
ORANGE_SOFT = "#fde9de"
AQUA_SOFT = "#d9f4ee"
GRAY_SOFT = "#f2f2f2"


def box(ax, x, y, w, h, title, lines=(), fill=GRAY_SOFT, edge=EDGE, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=9.5, color=TEXT, weight="bold" if bold else "normal")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.55 - i * 0.27, line, ha="center", va="top", fontsize=8, color=TEXT2)


def arrow(ax, a, b, label=None, color=TEXT2, rad=0.0, at=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3, connectionstyle=f"arc3,rad={rad}"))
    if label:
        x, y = at or ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.15)
        ax.text(x, y, label, ha="center", va="bottom", fontsize=7.5, color=TEXT2)


fig, ax = plt.subplots(figsize=(11.5, 6.4))
ax.set_xlim(0, 18)
ax.set_ylim(0, 10)
ax.axis("off")

# users
box(ax, 0.2, 7.4, 3.4, 2.1, "Trình duyệt", ["React + Vite + Tailwind", "kéo thả, so sánh trước/sau", "chọn nền, chọn mô hình"], fill=ORANGE_SOFT)
box(ax, 0.2, 5.0, 3.4, 1.5, "Dòng lệnh", ["matteforge run / eval", "scaling / info (clap)"], fill=ORANGE_SOFT)
box(ax, 0.2, 3.35, 3.4, 1.35, "Chương trình Python", ["mảng NumPy", "ThreadPoolExecutor"], fill=ORANGE_SOFT)

# server
box(ax, 5.0, 6.9, 3.9, 2.9, "crates/server (axum)", ["/api/remove  /api/mask", "/api/batch (zip)  /api/health", "chọn mô hình: quality / fast", "giới hạn tải lên, semaphore", "rust-embed: nhúng giao diện"], fill=BLUE_SOFT, edge=BLUE)
box(ax, 5.0, 5.0, 3.9, 1.5, "crates/cli", ["đọc thư mục theo nhóm", "CSV thời gian, chỉ số"], fill=BLUE_SOFT, edge=BLUE)
box(ax, 5.0, 3.35, 3.9, 1.35, "crates/py (PyO3)", ["không sao chép, nhả GIL", "wheel abi3 / abi3t"], fill=BLUE_SOFT, edge=BLUE)

# core pipeline
ax.add_patch(FancyBboxPatch((10.2, 0.4), 7.6, 9.4, boxstyle="round,pad=0.02,rounding_size=0.2", fc="white", ec=BLUE, lw=1.4))
ax.text(14.0, 9.6, "crates/core (thư viện)", ha="center", va="top", fontsize=10, weight="bold", color=TEXT)
steps = [
    ("decode", ["image: JPEG/PNG/WebP, xoay EXIF, giới hạn 64 MP"]),
    ("preprocess", ["fast_image_resize (SIMD) -> 1024², tensor NCHW"]),
    ("infer", ["ort: BiRefNet_lite ONNX, CUDA hoặc CPU"]),
    ("postprocess", ["phóng mặt nạ, tinh chỉnh, khử viền màu (rayon)"]),
    ("compose + encode", ["RGBA hoặc nền màu, PNG"]),
]
y = 8.2
centers = []
for name, lines in steps:
    fill = AQUA_SOFT if name == "infer" else GRAY_SOFT
    box(ax, 10.6, y, 6.8, 0.95, name, lines, fill=fill)
    centers.append(y)
    y -= 1.45
for a, b in zip(centers, centers[1:]):
    arrow(ax, (14.0, a), (14.0, b + 0.95))
box(ax, 10.6, 0.6, 3.2, 0.95, "batch", ["rayon, zip, loi.txt"], fill=GRAY_SOFT)
box(ax, 14.2, 0.6, 3.2, 0.95, "metrics", ["IoU, MAE, F_β"], fill=GRAY_SOFT)

# model / runtime
box(ax, 5.0, 0.6, 3.9, 2.45, "ONNX Runtime", ["CPU: 1.31 (liên kết sẵn)", "GPU: 1.18.1 + CUDA 11.8", "(nạp lúc chạy, load-dynamic)", "models/*.onnx (FP32, FP16)"], fill=AQUA_SOFT)
box(ax, 0.2, 0.6, 3.4, 2.45, "tools/ (Python)", ["xuất ONNX từ PyTorch", "mặt nạ tham chiếu", "bản Python so sánh", "biểu đồ, báo cáo"], fill=GRAY_SOFT)

arrow(ax, (3.6, 8.45), (5.0, 8.45), "HTTP")
arrow(ax, (3.6, 5.75), (5.0, 5.75))
arrow(ax, (3.6, 4.0), (5.0, 4.0))
arrow(ax, (8.9, 8.6), (10.6, 8.65))
arrow(ax, (8.9, 5.75), (10.6, 8.45), rad=-0.15)
# arrays skip decoding: straight to preprocess
arrow(ax, (8.9, 4.0), (10.6, 7.1), rad=-0.15)
arrow(ax, (10.6, 5.25), (8.9, 2.3), rad=0.1)
arrow(ax, (3.6, 1.8), (5.0, 1.8), ".onnx")

fig.savefig(OUT / "architecture.png", dpi=170, bbox_inches="tight")
print(OUT / "architecture.png")
