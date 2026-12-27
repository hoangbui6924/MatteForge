"""Charts and summary tables for the report, from docs/results (written by scripts/experiments.sh).

  python tools/make_figures.py            -> docs/figures/*.png and docs/results/summary.md

Only numbers are plotted here: no DIS5K image ends up in the repository.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# validated categorical slots (light mode), in fixed order; text in text inks
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titlecolor": TEXT,
        "legend.frameon": False,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)

md: list[str] = []


def rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def med(path: Path, col: str, skip_first: bool = False) -> float:
    r = rows(path)
    if skip_first:  # first GPU image includes cuDNN warm-up
        r = r[1:]
    return statistics.median(float(x[col]) for x in r)


def table(header: list[str], body: list[list]) -> None:
    md.append("| " + " | ".join(header) + " |")
    md.append("|" + "|".join("---" for _ in header) + "|")
    for b in body:
        md.append("| " + " | ".join(str(x) for x in b) + " |")
    md.append("")


def fmt(v: float, d: int = 0) -> str:
    return f"{v:,.{d}f}".replace(",", " ")


# ------------------------------------------------------------------ environment
if (RES / "env.json").exists():
    env = json.loads((RES / "env.json").read_text(encoding="utf-8"))
    md.append("## Môi trường đo\n")
    table(["Mục", "Giá trị"], [[k, v] for k, v in env.items()])

# ------------------------------------------------------------------ micro (16 MP)
micro_rs = {}
def criterion(path: Path) -> dict:
    """Median times (ms) from `cargo bench` output lines like `16MP/name  time: [lo mid hi]`."""
    unit = {"ns": 1e-6, "µs": 1e-3, "us": 1e-3, "ms": 1.0, "s": 1000.0}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        t = re.search(r"([a-z0-9_]+)\s+time:\s*\[\S+ \S+ (\S+) (\S+)", line)
        if t:
            out[t.group(1)] = float(t.group(2)) * unit[t.group(3)]
    return out


micro_before = {}
if (RES / "micro_rust.txt").exists():
    micro_rs = criterion(RES / "micro_rust.txt")
if (RES / "micro_rust_before.txt").exists():
    micro_before = criterion(RES / "micro_rust_before.txt")
if micro_rs and (RES / "micro_python.json").exists():
    micro_py = json.loads((RES / "micro_python.json").read_text(encoding="utf-8"))
    stages = [s for s in micro_py if s in micro_rs]
    labels = {
        "resize_to_1024": "Thu nhỏ 16 MP -> 1024",
        "preprocess_tensor": "Thu nhỏ + chuẩn hóa tensor",
        "upscale_mask": "Phóng mặt nạ 1024 -> 16 MP",
        "compose_rgba": "Ghép RGBA",
        "compose_over_white": "Ghép lên nền trắng",
        "decontaminate": "Khử viền màu",
    }
    md.append("## Từng bước trên ảnh 16 MP (4896x3264), Rust so với Python\n")
    table(
        ["Bước", "Rust (ms)", "Python PIL/NumPy (ms)", "Rust nhanh hơn"],
        [[labels[s], fmt(micro_rs[s], 1), fmt(micro_py[s], 1), f"x{micro_py[s] / micro_rs[s]:.1f}"] for s in stages],
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = range(len(stages))
    h = 0.38
    ax.barh([i - h / 2 for i in y], [micro_py[s] for s in stages], height=h - 0.04, color=S2, label="Python (Pillow + NumPy)")
    ax.barh([i + h / 2 for i in y], [micro_rs[s] for s in stages], height=h - 0.04, color=S1, label="Rust (fast_image_resize + rayon)")
    for i, s in enumerate(stages):
        ax.text(micro_py[s] * 1.08, i - h / 2, f"x{micro_py[s] / micro_rs[s]:.0f} nhanh hơn", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(list(y), [labels[s] for s in stages])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Thời gian (ms, thang log)")
    ax.set_title("Từng bước xử lý ảnh 16 MP: Rust so với Python", loc="left")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_xlim(right=max(micro_py.values()) * 5)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "micro_16mp.png")
    plt.close(fig)
    if micro_before:
        md.append("## Tối ưu hậu xử lý: Rust trước và sau (ảnh 16 MP)\n")
        table(
            ["Bước", "Trước (ms)", "Sau (ms)", "Thay đổi"],
            [[labels[s], fmt(micro_before[s], 1), fmt(micro_rs[s], 1), f"x{micro_before[s] / micro_rs[s]:.2f}"] for s in stages if s in micro_before],
        )

# ------------------------------------------------------------------ whole pipeline per image
sp = RES / "speed"
if sp.exists():
    impls = [
        ("rust_cpu.csv", "Rust, CPU, 1024", False),
        ("python_cpu.csv", "Python (PIL + NumPy + onnxruntime), CPU, 1024", False),
        ("rust_cpu_nodecont.csv", "Rust, CPU, 1024, không khử viền", False),
        ("python_cpu_nodecont.csv", "Python, CPU, 1024, không khử viền", False),
        ("rembg_cpu.csv", "rembg 2.0 (cùng mô hình, không khử viền), CPU, 1024", False),
        ("rust_cpu512.csv", "Rust, CPU, 512", False),
        ("rust_gpu.csv", "Rust, GPU CUDA, 1024 FP32", True),
        ("rust_gpufp16.csv", "Rust, GPU CUDA, 1024 FP16", True),
        ("rust_gpu512.csv", "Rust, GPU CUDA, 512", True),
    ]
    body, bars = [], []
    for f, label, gpu in impls:
        p = sp / f
        if not p.exists():
            continue
        r = rows(p)
        cols = ["decode_ms", "preprocess_ms", "infer_ms", "postprocess_ms", "encode_ms", "total_ms"]
        meds = {c: (med(p, c, gpu) if c in r[0] else None) for c in cols}
        body.append([label] + ["-" if meds[c] is None else fmt(meds[c]) for c in cols])
        bars.append((label, meds["total_ms"], "rust" if label.startswith("Rust") else "py"))
    md.append("## Thời gian cả pipeline mỗi ảnh (20 ảnh DIS-VD, trung vị, ms; tách nền + khử viền + PNG)\n")
    table(["Cách chạy", "Giải mã", "Tiền xử lý", "Suy luận", "Hậu xử lý", "Mã hóa PNG", "Tổng"], body)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, (label, total, kind) in enumerate(bars):
        ax.barh(i, total / 1000, height=0.6, color=S1 if kind == "rust" else S2)
        ax.text(total / 1000 + 0.15, i, f"{total / 1000:.2f} s", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.set_xlabel("Giây mỗi ảnh (trung vị 20 ảnh)")
    ax.set_title("Thời gian tách nền một ảnh, cả pipeline", loc="left")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=S1, label="Rust (MatteForge)"), Patch(color=S2, label="Python")], loc="lower right", fontsize=8.5)
    fig.savefig(FIG / "pipeline_time.png")
    plt.close(fig)

# ------------------------------------------------------------------ scaling
if (RES / "scaling_rust.json").exists():
    sc = json.loads((RES / "scaling_rust.json").read_text(encoding="utf-8"))
    runs = sc["runs"]
    md.append(f"## Tăng tốc theo số luồng, các bước Rust ({sc['images']} ảnh, {sc['megapixels']:.0f} MP)\n")
    table(["Số luồng", "Thời gian (s)", "Ảnh/giây", "Tăng tốc"], [[r["threads"], f"{r['seconds']:.2f}", f"{r['images_per_s']:.2f}", f"x{r['speedup']:.2f}"] for r in runs])
    ort = []
    for t in (1, 2, 4, 8, 16):
        p = RES / f"ort_threads_{t}.csv"
        if p.exists():
            ort.append((t, med(p, "infer_ms")))
    if ort:
        md.append("## Suy luận ONNX Runtime trên CPU theo số luồng (5 ảnh, trung vị)\n")
        table(["Số luồng", "Suy luận (ms)", "Tăng tốc"], [[t, fmt(v), f"x{ort[0][1] / v:.2f}"] for t, v in ort])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    th = [r["threads"] for r in runs]
    ax.plot(th, th, color=TEXT2, linewidth=1.2, linestyle="--", label="Lý tưởng (tuyến tính)")
    ax.plot(th, [r["speedup"] for r in runs], color=S1, linewidth=2, marker="o", markersize=7, label="Các bước Rust (rayon)")
    if ort:
        ax.plot([t for t, _ in ort], [ort[0][1] / v for _, v in ort], color=S2, linewidth=2, marker="s", markersize=7, label="Suy luận ONNX Runtime")
    ax.set_xscale("log", base=2)
    ax.set_xticks(th, [str(t) for t in th])
    ax.set_xlabel("Số luồng (CPU 8 nhân / 16 luồng)")
    ax.set_ylabel("Tăng tốc so với 1 luồng")
    ax.set_title("Tăng tốc theo số luồng", loc="left")
    ax.legend(fontsize=8.5)
    fig.savefig(FIG / "scaling.png")
    plt.close(fig)

# ------------------------------------------------------------------ RSS
rss = [(lab, RES / f"rss_{k}.csv") for k, lab in (("gpu", "GPU CUDA"), ("cpu", "CPU"))]
rss = [(lab, p) for lab, p in rss if p.exists()]
if rss:
    md.append("## RAM khi xử lý 200 ảnh liên tiếp (DIS-TE, 2 ảnh đồng thời)\n")
    body = []
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for (lab, p), color in zip(rss, (S1, S2)):
        r = rows(p)
        t = [int(x["seconds"]) / 60 for x in r]
        v = [int(x["rss_mb"]) for x in r]
        ax.plot(t, v, color=color, linewidth=1, label=lab)
        half = v[len(v) // 2 :]
        body.append([lab, fmt(max(v)), fmt(statistics.median(half)), f"{t[-1]:.1f}"])
        ax.annotate(f"đỉnh {max(v)} MB", (t[v.index(max(v))], max(v)), textcoords="offset points", xytext=(4, 6), fontsize=8.5, color=TEXT)
    table(["Thiết bị", "RSS đỉnh (MB)", "RSS trung vị nửa sau (MB)", "Thời gian (phút)"], body)
    ax.set_xlabel("Thời gian (phút)")
    ax.set_ylabel("RSS (MB)")
    ax.set_ylim(0, max(int(x["rss_mb"]) for _, p in rss for x in rows(p)) * 1.2)
    ax.set_title("Bộ nhớ của tiến trình khi xử lý 200 ảnh liên tiếp", loc="left")
    ax.legend(fontsize=8.5)
    fig.savefig(FIG / "rss_200.png")
    plt.close(fig)

# ------------------------------------------------------------------ fidelity
fd = RES / "fidelity"
if fd.exists():
    def j(name):
        p = fd / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    body = []
    for key, label in (("rust_cpu", "Rust, CPU"), ("rust_gpu", "Rust, GPU"), ("python", "Python + onnxruntime"), ("rembg", "rembg")):
        a, b = j(f"{key}_vs_torch.json"), j(f"{key}_vs_gt.json")
        if a and b:
            body.append([label, f"{a['iou']:.4f}", f"{a['mae']:.4f}", f"{b['iou']:.4f}", f"{b['mae']:.4f}", f"{b['max_f']:.4f}"])
    t = j("torch_vs_gt.json")
    if t:
        body.append(["PyTorch gốc", "1", "0", f"{t['iou']:.4f}", f"{t['mae']:.4f}", f"{t['max_f']:.4f}"])
    md.append("## Độ trung thực so với PyTorch gốc (30 ảnh DIS-VD)\n")
    table(["Cách chạy", "IoU vs PyTorch", "MAE vs PyTorch", "IoU vs nhãn", "MAE vs nhãn", "maxF vs nhãn"], body)

# ------------------------------------------------------------------ model variants per DIS-TE subset
vd = RES / "variants"
if vd.exists():
    variants = [("self1024", "Tự xuất 1024 FP32", S1), ("fp16", "Tự xuất 1024 FP16", S3), ("self512", "Tự xuất 512", S2), ("official", "Bản chính thức 1024 (CPU, 25 ảnh/tập)", S4)]
    body = []
    data = {}
    for key, label, _ in variants:
        per = []
        for s in (1, 2, 3, 4):
            p = vd / f"{key}_te{s}.json"
            if not p.exists():
                continue
            m = json.loads(p.read_text(encoding="utf-8"))
            tp = vd / f"{key}_te{s}_times.csv"
            ms = med(tp, "infer_ms", key != "official") if tp.exists() else float("nan")
            per.append((s, m, ms))
        if not per:
            continue
        data[key] = per
        for s, m, ms in per:
            body.append([label, f"DIS-TE{s}", m["n"], f"{m['iou']:.4f}", f"{m['mae']:.4f}", f"{m['max_f']:.4f}", fmt(ms)])
    md.append("## Các biến thể mô hình trên DIS-TE1..4 (100 ảnh mỗi tập; GPU trừ bản chính thức)\n")
    table(["Mô hình", "Tập", "Số ảnh", "IoU", "MAE", "maxF", "Suy luận (ms, trung vị)"], body)
    # the official export ran on 25 images per subset only: compare everything on those images
    if "official" in data:
        def per_image(key, s):
            p = vd / f"{key}_te{s}_per_image.csv"
            return {r["name"]: r for r in rows(p)} if p.exists() else {}

        body = []
        for key, label, _ in variants:
            ious, maes, ms = [], [], []
            for s in (1, 2, 3, 4):
                names = per_image("official", s).keys()
                mine = per_image(key, s)
                common = [n for n in names if n in mine]
                ious += [float(mine[n]["iou"]) for n in common]
                maes += [float(mine[n]["mae"]) for n in common]
            if ious:
                body.append([label.replace(" (CPU, 25 ảnh/tập)", ""), len(ious), f"{statistics.mean(ious):.4f}", f"{statistics.mean(maes):.4f}"])
        md.append(f"## Các biến thể trên cùng {body[0][1]} ảnh mà bản chính thức đã chạy (25 ảnh đầu mỗi tập DIS-TE)\n")
        table(["Mô hình", "Số ảnh", "IoU", "MAE"], body)

    # one line per variant across the subsets (ordered by shape complexity), direct labels
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    keys = [v for v in variants if v[0] in data]
    ends = []
    for key, label, color in keys:
        xs = [s - 1 for s, _, _ in data[key]]
        ys = [m["max_f"] for _, m, _ in data[key]]
        dashed = key == "official"
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=7, linestyle="--" if dashed else "-", label=label)
        ends.append([ys[-1], label, color])
    # spread the end labels so FP32 and FP16 (almost equal) do not overlap
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.022)
    for y, label, _ in ends:
        ax.text(3.12, y, label, va="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(4), ["DIS-TE1\n(đơn giản)", "DIS-TE2", "DIS-TE3", "DIS-TE4\n(phức tạp)"])
    ax.set_xlim(-0.2, 4.9)
    ax.set_ylim(0.75, 1.0)
    ax.set_ylabel("max F-beta (beta² = 0,3)")
    ax.set_title("Chất lượng mặt nạ theo độ phức tạp hình dạng", loc="left")
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "variants_quality.png")
    plt.close(fig)

# ------------------------------------------------------------------ Python binding (crates/py)
bd = RES / "binding"
PYS = (("py314", "CPython 3.14 (có GIL)"), ("py315t", "CPython 3.15t (không GIL)"))
STEP_NAMES = {
    "resize_to_1024": "Thu nhỏ về 1024×1024",
    "upscale_mask": "Phóng + chỉnh mặt nạ lên 16 MP",
    "compose_rgba": "Ghép RGBA",
    "compose_over_white": "Ghép lên nền trắng",
    "decontaminate": "Khử viền màu",
    "postprocess_white": "Toàn bộ hậu xử lý (nền trắng)",
    "resize_to_1024_linear": "Thu nhỏ về 1024×1024, tuyến tính",
    "compose_over_white_linear": "Ghép lên nền trắng, tuyến tính",
    "decontaminate_linear": "Khử viền màu, tuyến tính",
    "kpi_srgb": "KPI: thu phóng + ánh xạ màu + ghép alpha (sRGB)",
    "kpi_linear": "KPI: thu phóng + ánh xạ màu + ghép alpha (tuyến tính)",
}
if bd.exists():
    for tag, label in PYS:
        p = bd / f"micro_{tag}.json"
        if p.exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            md.append(f"## Thư viện Python: các bước trên ảnh 16 MP, {label}\n")
            table(
                ["Bước", "Pillow/NumPy (ms)", "matteforge (ms)", "Nhanh hơn"],
                [[STEP_NAMES.get(k, k), fmt(v["python_ms"], 1), fmt(v["rust_ms"], 1), f"x{v['speedup']:.1f}"] for k, v in m["steps"].items()],
            )
            md.append(f"Chi phí một lời gọi qua ranh giới Python - Rust (ảnh 1×1): {m['call_overhead_us']:.2f} µs\n")
    series = []  # (label, rows) in fixed order: Rust 3.14, Rust 3.15t, Python 3.14, Python 3.15t
    for impl, impl_label in (("rust", "matteforge"), ("python", "Pillow/NumPy")):
        for tag, label in PYS:
            p = bd / f"threads_{tag}.json"
            if p.exists():
                t = json.loads(p.read_text(encoding="utf-8"))
                if impl in t["results"]:
                    series.append((f"{impl_label}, {label}", t["results"][impl], t))
    if series:
        t0 = series[0][2]
        md.append(f"## Thư viện Python: ThreadPoolExecutor, {t0['images']} ảnh {t0['size'][0]}×{t0['size'][1]}, hậu xử lý nền trắng, mỗi lời gọi một lõi\n")
        threads = [r["threads"] for r in series[0][1]]
        table(
            ["Cấu hình"] + [f"{n} luồng" for n in threads],
            [[lab] + [f"{r['images_per_s']:.2f} ảnh/s (x{rows[0]['seconds'] / r['seconds']:.2f})" for r in rows] for lab, rows, _ in series],
        )
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
        colors, markers = (S1, S2, S3, S4), ("o", "s", "^", "D")
        for (lab, rows, _), c, mk in zip(series, colors, markers):
            th = [r["threads"] for r in rows]
            a1.plot(th, [r["images_per_s"] for r in rows], color=c, linewidth=2, marker=mk, markersize=7, label=lab)
            a2.plot(th, [rows[0]["seconds"] / r["seconds"] for r in rows], color=c, linewidth=2, marker=mk, markersize=7, label=lab)
        ideal = [n for n in threads if n <= max(threads) * 0.55]
        a2.plot(ideal, ideal, color=TEXT2, linewidth=1.2, linestyle="--", label="Lý tưởng (tuyến tính)")
        for ax, ylab, title in ((a1, "Ảnh mỗi giây", "Thông lượng"), (a2, "Tăng tốc so với 1 luồng", "Tăng tốc")):
            ax.set_xscale("log", base=2)
            ax.set_xticks(threads, [str(n) for n in threads])
            ax.set_xlabel("Số luồng Python (ThreadPoolExecutor)")
            ax.set_ylabel(ylab)
            ax.set_title(title, loc="left")
            ax.set_ylim(bottom=0)
        a2.set_ylim(0, max(threads) * 0.55)
        a1.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "binding_threads.png")
        plt.close(fig)
    p = bd / "engine_cpu.json"
    if p.exists():
        e = json.loads(p.read_text(encoding="utf-8"))
        md.append(f"## Thư viện Python: Engine.remove trên {len(e['images'])} ảnh DIS-VD ({e['device']}, {e['model']})\n")
        dec = statistics.median(r["decode_ms"] for r in e["images"])
        mp = statistics.median(r["megapixels"] for r in e["images"])
        table(["Chỉ số", "Giá trị"], [["Engine.remove, trung vị (ms)", fmt(e["median_remove_ms"])], ["Giải mã bằng Pillow, trung vị (ms)", fmt(dec)], ["Cỡ ảnh trung vị (MP)", f"{mp:.1f}"]])

# ------------------------------------------------------------------ camera RAW files
rw = RES / "raw" / "decode.json"
if rw.exists():
    r = json.loads(rw.read_text(encoding="utf-8"))
    md.append(f"## Giải mã ảnh RAW: matteforge.decode so với rawpy {r.get('rawpy') or ''} (LibRaw, demosaic tuyến tính)\n")
    table(
        ["Tệp", "MP", "matteforge (ms)", "rawpy (ms)", "Nhanh hơn"],
        [[f["file"], f"{f['megapixels']:.1f}", fmt(f["rust_ms"]), fmt(f.get("rawpy_ms", 0)), f"x{f.get('speedup', 0):.1f}"] for f in r["files"]],
    )
cli_raw = RES / "raw" / "cli_cpu.csv"
if cli_raw.exists():
    with open(cli_raw, encoding="utf-8") as fh:
        rr = list(csv.DictReader(fh))
    md.append("## CLI trên ảnh RAW (CPU, mô hình 1024, nền trắng)\n")
    table(list(rr[0].keys()), [list(x.values()) for x in rr])

# ------------------------------------------------------------------ full DIS-TE evaluation
fe = RES / "fulleval"
if fe.exists():
    body = []
    for s in (1, 2, 3, 4):
        p = fe / f"te{s}.json"
        if p.exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            body.append([f"DIS-TE{s}", m["n"], f"{m['iou']:.4f}", f"{m['mae']:.4f}", f"{m['f']:.4f}", f"{m['max_f']:.4f}"])
    if body:
        md.append("## Mô hình mặc định trên toàn bộ DIS-TE (GPU)\n")
        table(["Tập", "Số ảnh", "IoU", "MAE", "F tại 0,5", "maxF"], body)

(RES / "summary.md").write_text("# Số liệu đo (tự sinh bởi tools/make_figures.py)\n\n" + "\n".join(md), encoding="utf-8")
print("\n".join(md))
print("figures:", sorted(p.name for p in FIG.glob("*.png")))
