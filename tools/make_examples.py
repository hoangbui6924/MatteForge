"""Example figures with real photos (DIS5K) for the report. Written to report/figures, which is
not committed: the DIS5K licence forbids redistributing its images.

  python tools/make_examples.py <dir with im/ cut/ raw/ mask/> <out dir>

  im/    original photos              cut/  cutouts with colour decontamination (PNG RGBA)
  mask/  masks (x.mask.png)           raw/  cutouts without decontamination
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size: int = 15):
    """DejaVu Sans from matplotlib (has Vietnamese glyphs; PIL's default font does not)."""
    try:
        import matplotlib

        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)
    except Exception:
        return ImageFont.load_default(size)

TEXT2 = "#666666"


def checker(w, h, s=24):
    yy, xx = np.mgrid[0:h, 0:w]
    c = np.where(((xx // s) + (yy // s)) % 2 == 0, 235, 205).astype(np.uint8)
    return Image.fromarray(np.dstack([c, c, c]), "RGB")


def over(rgba: Image.Image, bg) -> Image.Image:
    base = checker(*rgba.size) if bg == "checker" else Image.new("RGB", rgba.size, bg)
    base.paste(rgba, mask=rgba.split()[3])
    return base


def fit(img, h):
    return img.resize((max(1, round(img.width * h / img.height)), h), Image.Resampling.LANCZOS)


def grid(rows, labels, out, h=300, pad=8, label_h=26):
    cols = len(rows[0])
    widths = [max(fit(r[c], h).width for r in rows) for c in range(cols)]
    W = sum(widths) + pad * (cols + 1)
    H = label_h + len(rows) * (h + pad) + pad
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    x = pad
    for c in range(cols):
        d.text((x + 4, 4), labels[c], fill=TEXT2, font=font())
        y = label_h
        for r in rows:
            im = fit(r[c], h)
            canvas.paste(im, (x + (widths[c] - im.width) // 2, y))
            y += h + pad
        x += widths[c] + pad
    canvas.save(out)
    print(out)


def edge_crop(mask: Image.Image, size=360):
    """Square crop centred on the busiest soft-edge area of the mask."""
    a = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
    soft = ((a > 0.05) & (a < 0.95)).astype(np.float32)
    h, w = soft.shape
    step = max(1, min(h, w) // 40)
    best, by, bx = -1, 0, 0
    for y in range(0, max(1, h - size), step):
        for x in range(0, max(1, w - size), step):
            s = soft[y : y + size : 4, x : x + size : 4].sum()
            if s > best:
                best, by, bx = s, y, x
    return (bx, by, bx + min(size, w), by + min(size, h))


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in (src / "im").iterdir())
    rows = []
    for n in names:
        im = Image.open(next((src / "im").glob(n + ".*"))).convert("RGB")
        mask = Image.open(src / "mask" / f"{n}.mask.png").convert("L")
        cut = Image.open(src / "cut" / f"{n}.png").convert("RGBA")
        rows.append([im, mask.convert("RGB"), over(cut, "checker"), over(cut, (30, 110, 220))])
    grid(rows, ["Ảnh gốc", "Mặt nạ", "Nền trong suốt", "Ghép nền màu"], out / "samples.png")

    # decontamination: same edge crop composited on a contrasting colour, without vs with
    rows = []
    for n in names:
        mask = Image.open(src / "mask" / f"{n}.mask.png").convert("L")
        box = edge_crop(mask)
        raw = Image.open(src / "raw" / f"{n}.png").convert("RGBA").crop(box)
        cut = Image.open(src / "cut" / f"{n}.png").convert("RGBA").crop(box)
        im = Image.open(next((src / "im").glob(n + ".*"))).convert("RGB").crop(box)
        rows.append([im, over(raw, (30, 110, 220)), over(cut, (30, 110, 220))])
    grid(rows, ["Vùng viền (ảnh gốc)", "Không khử viền màu", "Có khử viền màu"], out / "decontamination.png", h=320)


if __name__ == "__main__":
    main()
