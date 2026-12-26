"""Build the .docx report from docs/BAO_CAO.md (a small Markdown subset) with python-docx.

  python tools/build_report.py docs/BAO_CAO.md report/BAO_CAO.docx [--figures report/figures]

Supported Markdown:
  # / ## / ###  headings (level 1 starts a new page)
  paragraphs, **bold**, *italic*, `code`
  - bullets, 1. numbered items
  | tables |          a line "Bảng x.y. ..." right above a table is its caption
  ![Hình x.y. caption](path)   images; path relative to the .md file, else looked up in --figures
  ```code blocks```
  <!-- pagebreak -->, <!-- toc -->, <!-- lists --> (lists of figures and tables)

The cover page fields come from the YAML-like header between two "---" lines at the top.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401  (kept for landscape experiments)
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"


def set_cell_shading(cell, hex_fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def add_field(paragraph, instr: str, placeholder: str):
    """Insert a Word field (TOC, PAGE...). Word fills it on open (F9 to refresh)."""
    run = paragraph.add_run()
    for tag, text in (("begin", None), ("instr", instr), ("separate", None), ("text", placeholder), ("end", None)):
        if tag == "instr":
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
            run._r.append(el)
        elif tag == "text":
            t = OxmlElement("w:t")
            t.text = text
            run._r.append(t)
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
            run._r.append(el)


def add_runs(paragraph, text: str, size: float | None = None):
    # **bold**, *italic*, `code`; \* is a literal asterisk
    star = "\uE000"
    text = text.replace("\\*", star)
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            r = paragraph.add_run(part[2:-2].replace(star, "*"))
            r.bold = True
        elif part.startswith("`"):
            r = paragraph.add_run(part[1:-1].replace(star, "*"))
            r.font.name = "Consolas"
            r.font.size = Pt(11)
        elif part.startswith("*"):
            r = paragraph.add_run(part[1:-1].replace(star, "*"))
            r.italic = True
        else:
            r = paragraph.add_run(part.replace(star, "*"))
        if size and not part.startswith("`"):
            r.font.size = Pt(size)


def setup_styles(doc: Document):
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(13)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    pf = st.paragraph_format
    pf.space_after = Pt(6)
    pf.line_spacing = 1.3
    for lvl, size in ((1, 15), (2, 14), (3, 13)):
        h = doc.styles[f"Heading {lvl}"]
        h.font.name = FONT
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = RGBColor(0, 0, 0)
        h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        h.paragraph_format.space_before = Pt(12 if lvl > 1 else 0)
        h.paragraph_format.space_after = Pt(6)
        if lvl == 1:
            h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for name in ("Caption",):
        c = doc.styles[name]
        c.font.name = FONT
        c.font.size = Pt(12)
        c.font.italic = True
        c.font.bold = False
        c.font.color.rgb = RGBColor(0, 0, 0)
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin, sec.right_margin = Cm(3.0), Cm(2.0)
    sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
    # page number in the footer
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(fp, "PAGE", "1")


def cover(doc: Document, meta: dict):
    def line(text, size=13, bold=False, space=0):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space)
        r = p.add_run(text)
        r.bold = bold
        r.font.size = Pt(size)
        return p

    line(meta.get("ministry", ""), 13, True)
    line(meta.get("school", ""), 14, True, 60)
    line(meta.get("doc_type", "BÁO CÁO MÔN HỌC"), 18, True)
    line(meta.get("course", ""), 16, True, 36)
    for i, t in enumerate(meta.get("title", "").split(" | ")):
        line(t, 17 if i == 0 else 16, True)
    line("", space=60)
    for key, label in (("lecturer", "Giảng viên hướng dẫn"), ("student", "Học viên thực hiện"), ("student_id", "Mã học viên")):
        if meta.get(key):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(4)
            p.add_run(f"{label}: ").bold = False
            p.add_run(meta[key]).bold = True
    line("", space=120)
    line(meta.get("place_date", ""), 13, True)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def table_from(doc: Document, rows: list[list[str]]):
    ncol = len(rows[0])
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            add_runs(p, val.strip(), size=11)
            if i == 0:
                for r in p.runs:
                    r.bold = True
                set_cell_shading(cell, "E8EEF7")
            if j > 0 and re.fullmatch(r"[-x~<>≥≤+0-9.,%\s/()]+(ms|s|MB|GB)?", val.strip() or "-"):
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def caption(doc: Document, text: str):
    p = doc.add_paragraph(style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(p, text)


def read_meta(head: str) -> dict:
    meta = {}
    for line in head.strip().splitlines():
        k, _, v = line.partition(":")
        if k.strip():
            meta[k.strip()] = v.strip()
    return meta


def build(md_path: Path, out: Path, figures: Path | None, meta_file: Path | None = None):
    text = md_path.read_text(encoding="utf-8")
    meta = {}
    if text.startswith("---"):
        head, text = text[3:].split("\n---", 1)
        meta = read_meta(head)
    # personal details (name, student id...) live in a local file that is not committed
    if meta_file and meta_file.exists():
        meta.update(read_meta(meta_file.read_text(encoding="utf-8")))
    doc = Document()
    setup_styles(doc)
    cover(doc, meta)

    lines = text.splitlines()
    i = 0
    pending_caption = None
    para: list[str] = []

    def flush():
        if para:
            p = doc.add_paragraph()
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Cm(1)
            add_runs(p, " ".join(para))
            para.clear()

    first_h1 = True
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            flush()
            i += 1
            continue
        if line.strip() == "<!-- pagebreak -->":
            flush()
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        elif line.strip() == "<!-- toc -->":
            flush()
            add_field(doc.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u', "Mở bằng Word và nhấn F9 để cập nhật mục lục")
        elif line.strip() == "<!-- lists -->":
            flush()
            # captions are plain text, so the lists are written from a scan of the source
            figs = [m.group(1) for m in re.finditer(r"^!\[(Hình [^\]]+)\]", text, re.M)]
            tabs = [m.group(0) for m in re.finditer(r"^Bảng \d+\.\d+\..*$", text, re.M)]
            for title, items, word in (("DANH SÁCH HÌNH ẢNH", figs, "Số hình"), ("DANH SÁCH BẢNG BIỂU", tabs, "Số bảng")):
                h = doc.add_paragraph(title, style="Heading 1")
                h.paragraph_format.page_break_before = True
                body = [[word, "Tên"]]
                for c in items:
                    num, _, name = c.partition(". ")
                    body.append([num, name])
                table_from(doc, body)
        elif m := re.match(r"^(#{1,3}) (.+)", line):
            flush()
            level = len(m.group(1))
            h = doc.add_heading(m.group(2), level=level)
            if level == 1 and not first_h1:
                h.paragraph_format.page_break_before = True
            first_h1 = False if level == 1 else first_h1
        elif line.startswith("```"):
            flush()
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run("\n".join(block))
            r.font.name = "Consolas"
            r.font.size = Pt(10.5)
        elif m := re.match(r"^!\[(.*)\]\((.+)\)", line):
            flush()
            src = (md_path.parent / m.group(2)).resolve()
            if not src.exists() and figures:
                src = figures / Path(m.group(2)).name
            if src.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(src), width=Cm(15.5))
            else:
                doc.add_paragraph(f"[thiếu hình: {m.group(2)}]")
            caption(doc, m.group(1))
        elif re.match(r"^Bảng \d+\.\d+\.", line) and i + 1 < len(lines) and lines[i + 1].startswith("|"):
            flush()
            pending_caption = line
        elif line.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"\s*:?-{3,}:?\s*", c) for c in cells):
                    rows.append(cells)
                i += 1
            if pending_caption:
                caption(doc, pending_caption)
                pending_caption = None
            table_from(doc, rows)
            continue
        elif m := re.match(r"^\s*([-*]|\d+\.) (.+)", line):
            flush()
            style = "List Number" if m.group(1)[0].isdigit() else "List Bullet"
            p = doc.add_paragraph(style=style)
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(p, m.group(2))
        else:
            para.append(line.strip())
        i += 1
    flush()
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"đã ghi {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("markdown")
    ap.add_argument("output")
    ap.add_argument("--figures")
    ap.add_argument("--meta", help="local file with cover fields (key: value), overrides the .md header")
    a = ap.parse_args()
    build(Path(a.markdown), Path(a.output), Path(a.figures) if a.figures else None, Path(a.meta) if a.meta else None)
