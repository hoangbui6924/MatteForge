"""Build the .docx report from docs/BAO_CAO.md, laid out like the school's sample report.

  python tools/build_report.py docs/BAO_CAO.md report/BAO_CAO.docx \
      --template report/template.docx --figures report/figures --meta report/meta.txt

The template is a finished report in the required layout (the school's sample, not committed:
it carries another student's work). Its two cover pages (page border, school logo) are kept and
their text replaced; its styles, numbering, footers and five sections are reused:

  1, 2  outer and inner cover (page border, no page number)
  3     acknowledgements, table of contents, abbreviations, lists of figures and tables
  4     LỜI MỞ ĐẦU, numbered i, ii...
  5     the chapters, conclusion, references and appendix, numbered 1, 2...

Everything else in the template body is dropped (with the pictures it used). Page numbers in
the table of contents and in the lists of figures and tables are PAGEREF fields; their shown
values are filled in a second pass from a PDF rendering made with LibreOffice (soffice), so the
file is right as opened; Word refreshes them with F9.

Markdown subset:
  # / ## / ###                headings; "# LỜI CẢM ƠN" and "# DANH SÁCH KÝ HIỆU..." are front
                              matter (no number, not in the table of contents)
  paragraphs, **bold**, *italic*, `code` (set in the body font)
  - bullets
  | tables |                  a line "Bảng x.y. ..." right above a table is its caption
  ![Hình x.y. caption](path)  images; path relative to the .md file, else in --figures
  ```block```                 an algorithm box (first line is its bold title)
  a one-line paragraph with "=" or "←" and no final period: a centered formula
  <!-- toc -->, <!-- lists --> where the table of contents and the lists go

The cover fields come from the "---" header of the .md file, overridden by --meta.
"""

from __future__ import annotations

import argparse
import copy
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm

W = nsdecls("w")
TEXT_WIDTH = 9071  # dxa, A4 with the template's margins
FRONT = ("LỜI CẢM ƠN", "DANH SÁCH KÝ HIỆU")


# ---------------------------------------------------------------- inline text -> runs


def runs(text: str, rpr: str = "", plain_bold: bool = False) -> str:
    """**bold**, *italic*, `code` -> <w:r> elements. `rpr` is added to every run."""
    star = "\uE000"
    text = text.replace("\\*", star)
    out = []
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not part:
            continue
        extra = ""
        if part.startswith("**"):
            part, extra = part[2:-2], "<w:b/><w:bCs/>"
        elif part.startswith("`"):
            part = part[1:-1]
        elif part.startswith("*") and len(part) > 2:
            part, extra = part[1:-1], "<w:i/><w:iCs/>"
        if not extra and not plain_bold:
            extra = '<w:b w:val="0"/><w:bCs w:val="0"/>'
        part = part.replace(star, "*")
        out.append(f'<w:r><w:rPr>{extra}{rpr}</w:rPr><w:t xml:space="preserve">{escape(part)}</w:t></w:r>')
    return "".join(out)


def para(ppr: str, body: str) -> str:
    return f"<w:p {W}><w:pPr>{ppr}</w:pPr>{body}</w:p>"


BODY_PPR = '<w:spacing w:after="120" w:line="360" w:lineRule="auto"/><w:ind w:firstLine="567"/><w:jc w:val="both"/>'


def title_par(text: str, page_break: bool = True) -> str:
    pb = "<w:pageBreakBefore/>" if page_break else ""
    return para(f'{pb}<w:spacing w:after="240"/><w:jc w:val="center"/>', f'<w:r><w:rPr><w:b/><w:bCs/><w:sz w:val="30"/><w:szCs w:val="30"/></w:rPr><w:t>{escape(text)}</w:t></w:r>')


# ---------------------------------------------------------------- tables


def _clean(rows: list[list[str]]) -> list[list[str]]:
    n = len(rows[0])
    return [[re.sub(r"[*`]", "", (r[j] if j < len(r) else "").strip()) for j in range(n)] for r in rows]


def min_widths(rows: list[list[str]], char: int) -> list[int]:
    """Each column at least as wide as its longest word (a line may break after "/"); a column
    of longer text also gets room for about two lines of its typical cell."""
    clean, mins = _clean(rows), []
    for j in range(len(rows[0])):
        longest_word = max((len(w) for r in clean for w in re.split(r"[\s/]+", r[j].replace("/", "/ "))), default=3)
        m = min(2600, 300 + char * max(longest_word, 3))
        lens = sorted(len(r[j]) for r in clean[1:]) or [0]
        if lens[-1] > 14:  # a text column, not a column of numbers or short labels
            m = max(m, min(2400, 300 + char * lens[int(0.9 * (len(lens) - 1))] // 2))
        mins.append(m)
    return mins


def column_widths(rows: list[list[str]], total: int = TEXT_WIDTH, char: int = 120) -> list[int]:
    """Fixed column widths (dxa): the minimums above, the rest shared by how much text the
    column holds."""
    clean, mins = _clean(rows), min_widths(rows, char)
    weights = []
    for j in range(len(rows[0])):
        lens = sorted(len(r[j]) for r in clean[1:]) or [len(clean[0][j])]
        weights.append(min(max(lens[int(0.9 * (len(lens) - 1))], len(clean[0][j]) // 2, 4), 90))
    spare = total - sum(mins)
    if spare < 0:  # too many columns: scale the minimums down
        return [int(total * m / sum(mins)) for m in mins[:-1]] + [total - sum(int(total * m / sum(mins)) for m in mins[:-1])]
    extra = [float(w) for w in weights]
    w = [m + int(spare * e / sum(extra)) for m, e in zip(mins, extra)]
    w[-1] += total - sum(w)
    return w


def short_column(rows: list[list[str]], j: int) -> bool:
    return all(len(re.sub(r"[*`]", "", r[j].strip())) <= 14 for r in rows[1:] if j < len(r))


def table_xml(rows: list[list[str]], widths: list[int] | None = None, size: int = 22,
              color: str = "808080", center: list[bool] | None = None) -> str:
    n = len(rows[0])
    if widths is None and sum(min_widths(rows, 120)) > TEXT_WIDTH:  # a wide table: smaller text
        size, widths = min(size, 20), column_widths(rows, char=108)
    widths = widths or column_widths(rows)
    center = center or [short_column(rows, j) for j in range(n)]
    keep = "<w:keepNext/>" if len(rows) <= 14 else ""
    border = "".join(f'<w:{s} w:val="single" w:color="{color}" w:sz="4" w:space="0"/>' for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    mar = '<w:tblCellMar><w:top w:w="60" w:type="dxa"/><w:left w:w="100" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar>'
    out = [f'<w:tbl {W}><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>{border}</w:tblBorders><w:tblLayout w:type="fixed"/>{mar}</w:tblPr>']
    out.append("<w:tblGrid>" + "".join(f'<w:gridCol w:w="{x}"/>' for x in widths) + "</w:tblGrid>")
    rpr = f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    for i, row in enumerate(rows):
        row = (row + [""] * n)[:n]
        head = i == 0
        tr = "<w:trPr><w:cantSplit/>" + ("<w:tblHeader/>" if head else "") + '<w:jc w:val="center"/></w:trPr>'
        cells = []
        for j, val in enumerate(row):
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>' if head else ""
            jc = '<w:jc w:val="center"/>' if head or center[j] else ""
            ppr = f'{keep}<w:spacing w:before="0" w:after="0" w:line="276" w:lineRule="auto"/>{jc}'
            body = runs(val.strip(), ("<w:b/><w:bCs/>" if head else "") + rpr, plain_bold=head)
            cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{widths[j]}" w:type="dxa"/>{shd}<w:vAlign w:val="center"/></w:tcPr><w:p><w:pPr>{ppr}</w:pPr>{body}</w:p></w:tc>')
        out.append(f"<w:tr>{tr}{''.join(cells)}</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def algorithm_xml(lines: list[str]) -> str:
    border = "".join(f'<w:{s} w:val="single" w:color="7F8C9A" w:sz="4" w:space="0"/>' for s in ("top", "left", "bottom", "right"))
    mar = '<w:tblCellMar><w:top w:w="100" w:type="dxa"/><w:left w:w="160" w:type="dxa"/><w:bottom w:w="100" w:type="dxa"/><w:right w:w="160" w:type="dxa"/></w:tblCellMar>'
    ps = [f'<w:p><w:pPr><w:keepNext/><w:spacing w:after="80"/></w:pPr><w:r><w:rPr><w:b/><w:bCs/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr><w:t xml:space="preserve">{escape(lines[0])}</w:t></w:r></w:p>']
    for ln in lines[1:]:
        ps.append(f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="0" w:after="0" w:line="276" w:lineRule="auto"/></w:pPr><w:r><w:rPr><w:b w:val="0"/><w:bCs w:val="0"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr><w:t xml:space="preserve">{escape(ln)}</w:t></w:r></w:p>')
    return (f'<w:tbl {W}><w:tblPr><w:tblW w:w="{TEXT_WIDTH}" w:type="dxa"/><w:tblInd w:w="0" w:type="dxa"/><w:tblBorders>{border}</w:tblBorders>'
            f'<w:tblLayout w:type="fixed"/>{mar}</w:tblPr><w:tblGrid><w:gridCol w:w="{TEXT_WIDTH}"/></w:tblGrid>'
            f'<w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc><w:tcPr><w:tcW w:w="{TEXT_WIDTH}" w:type="dxa"/></w:tcPr>{"".join(ps)}</w:tc></w:tr></w:tbl>')


# ---------------------------------------------------------------- fields and bookmarks


def field(instr: str, shown: str) -> str:
    return (f'<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> {instr} </w:instrText></w:r>'
            f'<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>{escape(shown)}</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>')


def toc_entry(level: int, text: str, mark: str, page: str) -> str:
    style = {1: "18", 2: "19", 3: "20"}[level]
    return para(f'<w:pStyle w:val="{style}"/><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{TEXT_WIDTH}"/></w:tabs>',
                f'<w:hyperlink w:anchor="{mark}"><w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r><w:r><w:tab/></w:r></w:hyperlink>'
                + field(f"PAGEREF {mark} \\h", page))


class Marks:
    def __init__(self):
        self.n = 0

    def wrap(self, name: str, body: str) -> str:
        self.n += 1
        return f'<w:bookmarkStart w:id="{1000 + self.n}" w:name="{name}"/>{body}<w:bookmarkEnd w:id="{1000 + self.n}"/>'


# ---------------------------------------------------------------- the document


def read_meta(head: str) -> dict:
    meta = {}
    for line in head.strip().splitlines():
        k, _, v = line.partition(":")
        if k.strip():
            meta[k.strip()] = v.strip()
    return meta


def set_par_text(p, text: str, keep_runs: int = 1):
    """Put `text` in the first run of paragraph element `p`, drop the other runs."""
    rs = p.findall(qn("w:r"))
    t = rs[0].find(qn("w:t"))
    t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for r in rs[keep_runs:]:
        p.remove(r)


def label_value(p, label: str, value: str):
    """Cover line "Label: value": the first run (bold) gets the label, the last the value."""
    rs = p.findall(qn("w:r"))
    for r, text in ((rs[0], label + ": "), (rs[-1], value)):
        t = r.find(qn("w:t"))
        t.text = text
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for r in rs[1:-1]:
        p.remove(r)


def fill_cover(body, meta: dict):
    """Template elements 0..45: outer cover (0-22) and inner cover (23-45)."""
    el = list(body)
    titles = meta.get("title", "").split(" | ")
    titles = (titles + ["", "", ""])[:3]
    for base in (0, 23):
        set_par_text(el[base + 5], meta.get("doc_type", "BÁO CÁO MÔN HỌC"))
        set_par_text(el[base + 6], meta.get("course", ""))
        for k in range(3):
            set_par_text(el[base + 8 + k], titles[k])
    set_par_text(el[36], "HỌC PHẦN: " + meta.get("course", ""))
    for base in (12, 38):
        label_value(el[base], "Giảng viên hướng dẫn", meta.get("lecturer", ""))
        label_value(el[base + 1], "Học viên thực hiện", meta.get("student", ""))
        label_value(el[base + 2], "Mã học viên", meta.get("student_id", ""))
    for i in (22, 45):
        set_par_text(el[i], meta.get("place_date", "HẢI PHÒNG - 2026"))
    # two of the blank lines above the place line, so a title wrapping to a fourth line
    # does not push it to the next page
    for i in (44, 43, 21, 20):
        body.remove(el[i])


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", re.sub(r"[*`]", "", s)).strip()


def next_table(lines: list[str], i: int) -> bool:
    """Is the next non-blank line after line i a table row?"""
    for ln in lines[i + 1:]:
        if ln.strip():
            return ln.startswith("|")
    return False


def is_formula(text: str) -> bool:
    return ("=" in text or "←" in text) and len(text) < 110 and not text.rstrip().endswith((".", ":")) and not re.match(r"^(Bảng|Hình) [A-Z\d]", text)


def build(md_path: Path, out: Path, template: Path, figures: Path | None, meta: dict, pages: dict[str, str]) -> list[tuple[str, str]]:
    """Write the .docx; returns the (key, search text) of every numbered target in order."""
    text = md_path.read_text(encoding="utf-8")
    if text.startswith("---"):
        head, text = text[3:].split("\n---", 1)
        meta = {**read_meta(head), **meta}
    doc = Document(str(template))
    body = doc.element.body
    children = list(body)
    keep_front = children[:46]
    sect_front = copy.deepcopy(children[106])  # section 3: front matter, no page number
    sect_roman = copy.deepcopy(children[112])  # section 4: LỜI MỞ ĐẦU, i, ii...
    for el in children[46:]:
        if el.tag != qn("w:sectPr"):
            body.remove(el)
    fill_cover(body, meta)
    final_sect = body.find(qn("w:sectPr"))

    def add(xml: str):
        final_sect.addprevious(parse_xml(xml))

    lines = text.splitlines()
    # ---------- pass over the source: blocks
    marks = Marks()
    toc: list[tuple[int, str, str]] = []
    figs: list[tuple[str, str, str]] = []
    tabs: list[tuple[str, str, str]] = []
    targets: list[tuple[str, str]] = []
    chapter_started = False
    section_state = "front"  # front -> intro -> body
    pending_caption = None
    buf: list[str] = []
    i = 0

    def flush():
        if not buf:
            return
        t = " ".join(buf)
        buf.clear()
        if is_formula(t):
            add(para('<w:spacing w:before="120" w:after="160" w:line="320" w:lineRule="auto"/><w:jc w:val="center"/>',
                     f'<w:r><w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math" w:cs="Cambria Math"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr><w:t xml:space="preserve">{escape(t)}</w:t></w:r>'))
        else:
            add(para(BODY_PPR, runs(t)))

    while i < len(lines):
        line = lines[i].rstrip()
        s = line.strip()
        if not s:
            flush()
            i += 1
            continue
        if s == "<!-- toc -->":
            flush()
            add(f'<w:p {W}><w:r><w:t>@@TOC@@</w:t></w:r></w:p>')
        elif s == "<!-- lists -->":
            flush()
            add(f'<w:p {W}><w:r><w:t>@@LISTS@@</w:t></w:r></w:p>')
        elif m := re.match(r"^(#{1,3}) (.+)", line):
            flush()
            level, title = len(m.group(1)), m.group(2).strip()
            if level == 1 and title.startswith(FRONT):
                add(title_par(title, page_break=title != "LỜI CẢM ƠN"))
                if title == "LỜI CẢM ƠN":
                    section_state = "thanks"
            else:
                if level == 1 and section_state != "body":
                    if section_state in ("front", "thanks"):
                        add(sect_front.xml)
                        section_state = "intro"
                    elif section_state == "intro":
                        add(sect_roman.xml)
                        section_state = "body"
                key = f"_TocR{len(toc) + 1:03d}"
                style = {1: "2", 2: "3", 3: "4"}[level]
                pb = "<w:pageBreakBefore/>" if level == 1 and section_state == "body" and chapter_started else ""
                if level == 1 and section_state == "body":
                    chapter_started = True
                add(para(f'<w:pStyle w:val="{style}"/>{pb}', marks.wrap(key, f"<w:r><w:t xml:space=\"preserve\">{escape(title)}</w:t></w:r>")))
                toc.append((level, title, key))
                targets.append((key, title))
        elif line.startswith("```"):
            flush()
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i].rstrip())
                i += 1
            add(algorithm_xml(block))
            add(para('<w:spacing w:after="60"/>', ""))
        elif m := re.match(r"^!\[(.*)\]\((.+)\)", line):
            flush()
            cap = m.group(1)
            src = (md_path.parent / m.group(2)).resolve()
            if not src.exists() and figures:
                src = figures / Path(m.group(2)).name
            p = doc.add_paragraph()  # appended before the final sectPr
            p._p.get_or_add_pPr().append(parse_xml(f'<w:keepNext {W}/>'))
            p._p.pPr.append(parse_xml(f'<w:spacing {W} w:before="200" w:after="100"/>'))
            p._p.pPr.append(parse_xml(f'<w:jc {W} w:val="center"/>'))
            if src.exists():
                p.add_run().add_picture(str(src), width=Cm(15.5))
            else:
                p.add_run(f"[thiếu hình: {m.group(2)}]")
            num = re.match(r"(Hình [A-Z\d]+\.\d+)\. ?(.*)", cap)
            key = f"_Fig{len(figs) + 1:03d}"
            figs.append((num.group(1), num.group(2), key))
            targets.append((key, cap))
            add(para('<w:spacing w:after="200"/><w:jc w:val="center"/>',
                     marks.wrap(key, runs(cap, '<w:i/><w:iCs/><w:sz w:val="24"/><w:szCs w:val="24"/>'))))
        elif re.match(r"^Bảng [A-Z\d]+\.\d+\.", s) and next_table(lines, i):
            flush()
            pending_caption = s
        elif line.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"\s*:?-{3,}:?\s*", c) for c in cells):
                    rows.append(cells)
                i += 1
            if pending_caption:
                num = re.match(r"(Bảng [A-Z\d]+\.\d+)\. ?(.*)", pending_caption)
                key = f"_Tab{len(tabs) + 1:03d}"
                tabs.append((num.group(1), num.group(2), key))
                targets.append((key, pending_caption))
                add(para('<w:keepNext/><w:spacing w:before="200" w:after="100"/><w:jc w:val="center"/>',
                         marks.wrap(key, runs(pending_caption, '<w:b/><w:bCs/><w:sz w:val="24"/><w:szCs w:val="24"/>', plain_bold=True))))
                pending_caption = None
                add(table_xml(rows))
            elif len(rows[0]) == 3 and rows[0][0].strip() == "STT":  # the abbreviation table
                add(table_xml(rows, [800, 2700, TEXT_WIDTH - 3500], size=24, color="000000", center=[True, True, False]))
            else:
                add(table_xml(rows))
            add(para('<w:spacing w:after="60"/>', ""))
            continue
        elif m := re.match(r"^\s*[-*] (.+)", line):
            flush()
            item = m.group(1)
            add(para('<w:pStyle w:val="22"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr><w:spacing w:after="80" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>', runs(item)))
        elif s.startswith("[") and re.match(r"^\[\d+\] ", s):
            flush()
            num, _, rest = s.partition(" ")
            add(para('<w:spacing w:after="100" w:line="300" w:lineRule="auto"/><w:ind w:left="567" w:hanging="567"/><w:jc w:val="both"/>',
                     runs(num) + "<w:r><w:tab/></w:r>" + runs(rest)))
        else:
            buf.append(s)
        i += 1
    flush()

    # ---------- signature after the acknowledgements, table of contents, lists
    all_els = list(body)

    def placeholder(tag):
        for el in all_els:
            if el.tag == qn("w:p") and "".join(t.text or "" for t in el.iter(qn("w:t"))) == tag:
                return el
        return None

    sign = [
        para('<w:spacing w:after="60"/>', ""),
        para('<w:spacing w:after="80"/><w:ind w:left="4536"/><w:jc w:val="center"/>', runs(meta.get("thanks_date", "Hải Phòng, ngày 27 tháng 12 năm 2026"), "<w:i/><w:iCs/>")),
        para('<w:spacing w:after="1000"/><w:ind w:left="4536"/><w:jc w:val="center"/>', runs("Học viên thực hiện")),
        para('<w:spacing w:after="80"/><w:ind w:left="4536"/><w:jc w:val="center"/>', runs(f"**{meta.get('student', '')}**")),
    ]
    tp = placeholder("@@TOC@@")
    for x in sign:
        tp.addprevious(parse_xml(x))
    tp.addprevious(parse_xml(title_par("MỤC LỤC")))
    for level, title, key in toc:
        tp.addprevious(parse_xml(toc_entry(level, title, key, pages.get(key, "0"))))
    body.remove(tp)

    lp = placeholder("@@LISTS@@")
    for heading, items, word in (("DANH SÁCH HÌNH ẢNH", figs, "Số hình"), ("DANH SÁCH BẢNG BIỂU", tabs, "Số bảng")):
        # the table list follows the (short) figure list on the same page
        tp_xml = title_par(heading, page_break=heading != "DANH SÁCH BẢNG BIỂU")
        if heading == "DANH SÁCH BẢNG BIỂU":
            tp_xml = tp_xml.replace('<w:spacing w:after="240"/>', '<w:spacing w:before="480" w:after="240"/>')
        lp.addprevious(parse_xml(tp_xml))
        rows = [[word, "Tên " + ("hình" if word == "Số hình" else "bảng"), "Trang"]]
        for num, name, key in items:
            rows.append([num, name, "@@" + key])
        xml = table_xml(rows, [1400, TEXT_WIDTH - 2500, 1100], size=24, color="000000", center=[True, False, True])
        t = parse_xml(xml)
        # page cells: PAGEREF fields
        for tr, (num, name, key) in zip(t.findall(qn("w:tr"))[1:], items):
            p = tr.findall(qn("w:tc"))[2].find(qn("w:p"))
            for r in p.findall(qn("w:r")):
                p.remove(r)
            for el in parse_xml(f"<w:p {W}>{field(f'PAGEREF {key} \\h', pages.get(key, '0'))}</w:p>"):
                rpr = parse_xml(f'<w:rPr {W}><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>')
                el.insert(0, rpr)
                p.append(el)
        lp.addprevious(t)
    body.remove(lp)

    # pictures of the template that are no longer used
    used = set(re.findall(r'r:embed="([^"]+)"', body.xml))
    for rid, rel in list(doc.part.rels.items()):
        if rel.reltype.endswith("/image") and rid not in used:
            doc.part.drop_rel(rid)
    cp = doc.core_properties
    cp.title = " ".join(meta.get("title", "").replace("|", " ").split())
    cp.author = meta.get("student", "")
    cp.last_modified_by = meta.get("student", "")
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return targets


# ---------------------------------------------------------------- page numbers from a PDF


def roman(n: int) -> str:
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    s = ""
    for v, r in vals:
        while n >= v:
            s, n = s + r, n - v
    return s


def page_numbers(docx: Path, targets: list[tuple[str, str]]) -> dict[str, str]:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice or not shutil.which("pdftotext"):
        print("không có soffice/pdftotext: số trang trong mục lục để Word cập nhật (F9)")
        return {}
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", d, str(docx)], check=True, capture_output=True)
        pdf = Path(d) / (docx.stem + ".pdf")
        txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    pg = [norm(p) for p in txt.split("\f")]
    # the intro and the first chapter start their pages: find them by the page's first line
    def starts(title, frm=0):
        t = norm(title)
        for k in range(frm, len(pg)):
            if pg[k].startswith(t):
                return k
        return None

    intro_title, first_chapter = targets[0][1], next(t for k, t in targets if t.startswith("CHƯƠNG 1"))
    p_intro = starts(intro_title)
    p_body = starts(first_chapter, (p_intro or 0) + 1)
    if p_intro is None or p_body is None:
        print("không tìm thấy trang mở đầu / chương 1 trong bản PDF")
        return {}
    out = {}
    cur = p_intro
    for key, title in targets:
        t = norm(title)[:60]
        k = cur
        while k < len(pg) and t not in pg[k]:
            k += 1
        if k == len(pg):
            print("không thấy:", title[:50])
            continue
        cur = k
        out[key] = roman(k - p_intro + 1) if k < p_body else str(k - p_body + 1)
    p_app = starts("PHỤ LỤC", p_body + 1)
    end = p_app if p_app is not None else len(pg) - 1
    print(f"bản PDF: {len(pg) - 1} trang; chương 1 ở trang {p_body + 1}, "
          f"phần chính (đến hết tài liệu tham khảo) {end - p_body} trang"
          + (f", phụ lục {len(pg) - 1 - p_app} trang" if p_app is not None else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markdown")
    ap.add_argument("output")
    ap.add_argument("--template", default="report/template.docx", help="report in the required layout (not committed)")
    ap.add_argument("--figures")
    ap.add_argument("--meta", help="local file with cover fields (key: value), overrides the .md header")
    a = ap.parse_args()
    meta = read_meta(Path(a.meta).read_text(encoding="utf-8")) if a.meta and Path(a.meta).exists() else {}
    figures = Path(a.figures) if a.figures else None
    out = Path(a.output)
    targets = build(Path(a.markdown), out, Path(a.template), figures, meta, {})
    pages = page_numbers(out, targets)
    if pages:
        build(Path(a.markdown), out, Path(a.template), figures, meta, pages)
    print(f"đã ghi {out}")


if __name__ == "__main__":
    main()
