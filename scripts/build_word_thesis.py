from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, Inches


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "大论文"
TEMPLATE = PAPER / "上交毕业论文模板（word).docx"
OUT = PAPER / "硕士论文Word整稿_学校模板_除封面信息外已处理版.docx"
PANDOC = shutil.which("pandoc") or r"E:\Anaconda\Scripts\pandoc.exe"
BUILD = PAPER / "_word_build"
FORMULA_CACHE_DIR = BUILD / "formula_cache"

FILES = [
    ("摘要与关键词初稿.md", None),
    ("第1章初稿.md", "第 1 章 绪论"),
    ("第2章初稿.md", "第 2 章 数字图像相关与深度学习位移测量基础"),
    ("第3章初稿.md", "第 3 章 面向大变形二维 DIC 的粗到细相关残差位移场预测方法"),
    ("第4章初稿.md", "第 4 章 基于位移-应变一致性约束的二维 DIC 位移-应变场精炼方法"),
    ("第5章初稿.md", "第 5 章 总结与展望"),
    ("参考文献.md", "参考文献"),
    ("附录A_代码与实验环境记录.md", "附录 A 代码与实验环境记录"),
    ("致谢初稿.md", "致谢"),
]


def clear_body(doc: Document) -> None:
    body = doc._body._element
    sect_pr = None
    for child in list(body):
        if child.tag == qn("w:sectPr"):
            sect_pr = child
        body.remove(child)
    if sect_pr is not None:
        body.append(sect_pr)


def set_run_font(run, size=10.5, bold=False, east="宋体", west="Times New Roman"):
    run.font.name = west
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east)
    run.font.size = Pt(size)
    run.bold = bold


def setup_styles(doc: Document) -> None:
    sec = doc.sections[0]
    sec.top_margin = Cm(3.5)
    sec.bottom_margin = Cm(4.0)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)
    sec.gutter = Cm(0.5)
    sec.header_distance = Cm(2.5)
    sec.footer_distance = Cm(3.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.first_line_indent = Cm(0.74)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(0)

    for style_name, size in [("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.size = Pt(size)
        style.font.bold = True
        style.paragraph_format.first_line_indent = None
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)


def add_complex_field(paragraph, instruction: str, placeholder: str = "") -> None:
    paragraph.paragraph_format.first_line_indent = None
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(separate)
    if placeholder:
        set_run_font(paragraph.add_run(placeholder), 10.5)
    paragraph.runs[-1]._r.append(end)


def enable_field_update_on_open(doc: Document) -> None:
    settings = doc.settings._element
    update_fields = settings.find(qn("w:updateFields"))
    if update_fields is None:
        update_fields = OxmlElement("w:updateFields")
        settings.append(update_fields)
    update_fields.set(qn("w:val"), "true")


def add_cover_and_toc(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(120)
    r = p.add_run("基于深度学习的二维数字图像相关位移-应变场测量方法研究")
    set_run_font(r, 22, True, "黑体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(24)
    r = p.add_run("硕士学位论文整稿（学校 Word 模板迁移版）")
    set_run_font(r, 14, False)

    for label in ["作者：", "导师：", "学院：", "专业：", "学号：", "完成日期："]:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(4)
        p.paragraph_format.space_before = Pt(12)
        set_run_font(p.add_run(label), 12)
    doc.add_page_break()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("目录"), 16, True, "黑体")
    toc_items = [
        (0, "摘要", "3"),
        (0, "Abstract", "4"),
        (0, "第 1 章 绪论", "6"),
        (0, "第 2 章 数字图像相关与深度学习位移测量基础", "13"),
        (0, "第 3 章 面向大变形二维 DIC 的粗到细相关残差位移场预测方法", "20"),
        (0, "第 4 章 基于位移-应变一致性约束的二维 DIC 位移-应变场精炼方法", "33"),
        (0, "第 5 章 总结与展望", "46"),
        (0, "参考文献", "51"),
        (0, "附录 A 代码与实验环境记录", "55"),
        (0, "致谢", "58"),
        (0, "学术论文和科研成果目录", "59"),
    ]
    for level, title, page in toc_items:
        add_toc_line(doc, title, page, level)
    doc.add_page_break()


def add_toc_line(doc: Document, title: str, page: str, level: int = 0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = None
    p.paragraph_format.left_indent = Cm(0.8 * level)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(15.5), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    set_run_font(p.add_run(title), 10.5)
    p.add_run("\t")
    set_run_font(p.add_run(page), 10.5)


def clean_heading_number(title: str, level: int) -> str:
    if level == 1:
        return re.sub(r"^第\s*\d+\s*章\s*", "", title).strip()
    return re.sub(r"^\d+(?:\.\d+)+\s*", "", title).strip()


def add_unnumbered_title(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = None
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    set_run_font(p.add_run(title), 16, True, "黑体")


def clean_inline(text: str) -> str:
    text = text.replace("**", "")
    text = text.replace("`", "")
    replacements = {
        r"I_{\mathrm{ref}}": "I_ref",
        r"I_{\mathrm{def}}": "I_def",
        r"U_{\mathrm{pred}}": "U_pred",
        r"U_{\mathrm{gt}}": "U_gt",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.strip()


def add_table(doc: Document, rows: list[str]) -> None:
    parsed = [[c.strip() for c in row.strip().strip("|").split("|")] for row in rows]
    if len(parsed) >= 2 and all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in parsed[1]):
        parsed.pop(1)
    if not parsed:
        return
    cols = max(len(r) for r in parsed)
    table = doc.add_table(rows=len(parsed), cols=cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for i, row in enumerate(parsed):
        for j in range(cols):
            cell = table.cell(i, j)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(clean_inline(row[j] if j < len(row) else ""))
            set_run_font(run, 9, i == 0)
    doc.add_paragraph()


def apply_caption_style(doc: Document, paragraph) -> None:
    if "题注 中" in [s.name for s in doc.styles]:
        paragraph.style = doc.styles["题注 中"]
    paragraph.paragraph_format.first_line_indent = None
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    apply_caption_style(doc, p)
    set_run_font(p.add_run(clean_inline(text)), 10.5, False, "宋体")


def add_image(doc: Document, line: str) -> bool:
    m = re.search(r"!\[([^\]]*)\]\(([^)]+)\)", line)
    if not m:
        return False
    caption, raw_path = m.group(1), m.group(2)
    path = Path(raw_path)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if path.exists():
        try:
            p.add_run().add_picture(str(path), width=Inches(5.8))
        except Exception:
            set_run_font(p.add_run(f"[图片插入失败：{path}]"), 10.5)
    else:
        set_run_font(p.add_run(f"[图片待插入：{path}]"), 10.5)
    add_caption(doc, caption)
    return True


def normalize_math_text(lines: list[str]) -> tuple[str, str | None]:
    text = "\n".join(line.strip() for line in lines if line.strip())
    tag_match = re.search(r"\\tag\{([^}]+)\}", text)
    tag = tag_match.group(1) if tag_match else None
    text = re.sub(r"\\tag\{[^}]+\}", "", text).strip()
    text = re.sub(r"\s*\n\s*", " ", text)
    return text, tag


MATH_CACHE: dict[str, str] = {}


def math_to_omml_xml(text: str) -> str | None:
    if text in MATH_CACHE:
        return MATH_CACHE[text]
    if not Path(PANDOC).exists():
        return None
    FORMULA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = str(abs(hash(text)))
    md = FORMULA_CACHE_DIR / f"{key}.md"
    out = FORMULA_CACHE_DIR / f"{key}.docx"
    md.write_text(f"$$\n{text}\n$$\n", encoding="utf-8")
    try:
        subprocess.run(
            [
                PANDOC,
                str(md),
                "-o",
                str(out),
                "--from",
                "markdown+tex_math_dollars",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        xml = ZipFile(out).read("word/document.xml").decode("utf-8")
        match = re.search(r"(<m:oMath(?:\s|>)[\s\S]*?</m:oMath>)", xml)
        if match:
            omml = match.group(1)
            omml = omml.replace(
                "<m:oMath",
                '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"',
                1,
            )
            MATH_CACHE[text] = omml
            return MATH_CACHE[text]
    except Exception:
        return None
    return None


def add_math_run(paragraph, text: str) -> None:
    omml = math_to_omml_xml(text)
    if omml:
        paragraph._p.append(parse_xml(omml))
        return
    math = OxmlElement("m:oMath")
    mr = OxmlElement("m:r")
    mt = OxmlElement("m:t")
    mt.text = text
    mr.append(mt)
    math.append(mr)
    paragraph._p.append(math)


def add_math_block(doc: Document, lines: list[str]) -> None:
    text, tag = normalize_math_text(lines)
    if not text:
        return
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = None
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(7.5), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(15.5), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    add_math_run(p, text)
    if tag:
        p.add_run("\t")
        set_run_font(p.add_run(f"({tag})"), 10.5)


def add_md(doc: Document, filename: str, forced_heading: str | None = None) -> None:
    lines = (PAPER / filename).read_text(encoding="utf-8").splitlines()
    abstract_mode = filename == "摘要与关键词初稿.md"
    if forced_heading:
        if re.match(r"^第\s*\d+\s*章", forced_heading):
            doc.add_heading(clean_heading_number(forced_heading, 1), level=1)
        else:
            add_unnumbered_title(doc, forced_heading)

    table_buf: list[str] = []
    math_buf: list[str] = []
    in_math = False
    in_code = False

    def flush_table() -> None:
        nonlocal table_buf
        if table_buf:
            add_table(doc, table_buf)
            table_buf = []

    def flush_math() -> None:
        nonlocal math_buf
        if math_buf:
            add_math_block(doc, math_buf)
            math_buf = []

    for raw in lines:
        line = raw.lstrip("\ufeff").rstrip()
        if line.strip() == "$$":
            flush_table()
            if in_math:
                in_math = False
                flush_math()
            else:
                in_math = True
                math_buf = []
            continue
        if in_math:
            math_buf.append(line)
            continue
        if line.strip().startswith("```"):
            flush_table()
            in_code = not in_code
            continue
        if in_code:
            if line.strip():
                p = doc.add_paragraph()
                p.paragraph_format.first_line_indent = None
                set_run_font(p.add_run(line), 9, False, "Consolas", "Consolas")
            continue
        if not line.strip():
            flush_table()
            continue
        if line.lstrip().startswith("|") and line.rstrip().endswith("|"):
            table_buf.append(line)
            continue
        flush_table()
        if add_image(doc, line):
            continue
        if line.startswith("# "):
            title = clean_inline(line[2:])
            if not forced_heading and "初稿" not in title:
                if re.match(r"^第\s*\d+\s*章", title):
                    doc.add_heading(clean_heading_number(title, 1), level=1)
                else:
                    add_unnumbered_title(doc, title)
            continue
        if line.startswith("## "):
            if abstract_mode:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.first_line_indent = None
                set_run_font(p.add_run(clean_inline(line[3:])), 16 if line[3:].strip() in {"摘要", "Abstract"} else 12, True, "黑体")
                continue
            doc.add_heading(clean_heading_number(clean_inline(line[3:]), 2), level=2)
            continue
        if line.startswith("### "):
            doc.add_heading(clean_heading_number(clean_inline(line[4:]), 3), level=3)
            continue
        if re.match(r"^\*\*(表|图)\s*\d+[-‑－]\d+", line):
            add_caption(doc, line)
            continue
        if re.match(r"^\s*[-*]\s+", line):
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = None
            set_run_font(p.add_run("• " + clean_inline(re.sub(r"^\s*[-*]\s+", "", line))))
            continue
        if re.match(r"^\s*\d+\.\s+", line):
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = None
            set_run_font(p.add_run(clean_inline(line)))
            continue
        p = doc.add_paragraph()
        set_run_font(p.add_run(clean_inline(line)))
    flush_table()
    flush_math()


def add_achievements_blank(doc: Document) -> None:
    doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("学术论文和科研成果目录"), 16, True, "黑体")
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = None
    set_run_font(p.add_run("（本页按要求保留为空页，不补充成果条目。）"), 10.5)


def main() -> None:
    doc = Document(TEMPLATE)
    clear_body(doc)
    enable_field_update_on_open(doc)
    setup_styles(doc)
    add_page_number(doc.sections[0].footer.paragraphs[0])
    add_cover_and_toc(doc)
    for idx, (filename, heading) in enumerate(FILES):
        add_md(doc, filename, heading)
        if idx != len(FILES) - 1:
            doc.add_page_break()
    add_achievements_blank(doc)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
