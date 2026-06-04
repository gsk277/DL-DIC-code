from pathlib import Path
import re

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, Inches


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "大论文"
OUT = PAPER / "硕士论文整稿草案_待排版.docx"
TEMPLATE = PAPER / "_template.docx"
OUT_TEMPLATE = PAPER / "硕士论文整稿草案_学校模板承载版.docx"

FRONT = [
    ("摘要与关键词初稿.md", None),
]

BODY = [
    ("第1章初稿.md", "第 1 章 绪论"),
    ("第2章初稿.md", "第 2 章 数字图像相关与深度学习位移测量基础"),
    ("第3章初稿.md", "第 3 章 面向大变形二维 DIC 的粗到细相关残差位移场预测方法"),
    ("第4章初稿.md", "第 4 章 基于位移-应变一致性约束的二维 DIC 位移-应变场精炼方法"),
    ("第5章初稿.md", "第 5 章 总结与展望"),
    ("参考文献.md", "参考文献"),
    ("附录A_代码与实验环境记录.md", "附录 A 代码与实验环境记录"),
    ("致谢初稿.md", "致谢"),
]


def set_cell_text(cell, text, bold=False):
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text.strip())
    run.bold = bold
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(9)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_run_font(run, size=10.5, bold=False, name="宋体"):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold


def has_style(doc, name):
    try:
        doc.styles[name]
        return True
    except KeyError:
        return False


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def clear_document_body(doc):
    body = doc._body._element
    sect_pr = None
    for child in list(body):
        if child.tag == qn("w:sectPr"):
            sect_pr = child
        body.remove(child)
    if sect_pr is not None:
        body.append(sect_pr)


def keep_template_frontmatter(doc, keep_paragraphs=25):
    keep = {p._element for p in doc.paragraphs[:keep_paragraphs]}
    body = doc._body._element
    sect_pr = None
    for child in list(body):
        if child.tag == qn("w:sectPr"):
            sect_pr = child
            body.remove(child)
            continue
        if child not in keep:
            body.remove(child)
    if sect_pr is not None:
        body.append(sect_pr)


def setup_document(use_template=False):
    if use_template and TEMPLATE.exists():
        doc = Document(TEMPLATE)
        clear_document_body(doc)
    else:
        doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(3.5)
    sec.bottom_margin = Cm(4.0)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)
    sec.gutter = Cm(0.5)
    sec.header_distance = Cm(2.5)
    sec.footer_distance = Cm(3.0)
    add_page_number(sec.footer.paragraphs[0])

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.first_line_indent = Cm(0.74)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(0)

    for name, size, bold in [
        ("Heading 1", 16, True),
        ("Heading 2", 14, True),
        ("Heading 3", 12, True),
    ]:
        style = styles[name]
        style.font.name = "黑体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.size = Pt(size)
        style.font.bold = bold
        style.paragraph_format.first_line_indent = None
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)

    return doc


def setup_template_frontmatter_document():
    doc = Document(TEMPLATE)
    keep_template_frontmatter(doc)
    return doc


def add_cover(doc, template_note="硕士学位论文整稿草案（待按学校模板最终排版）"):
    title = "基于深度学习的二维数字图像相关位移-应变场测量方法研究"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(120)
    r = p.add_run(title)
    set_run_font(r, 22, True, "黑体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(24)
    r = p.add_run(template_note)
    set_run_font(r, 14, False, "宋体")

    for label in ["作者：", "导师：", "学院：", "专业：", "完成日期："]:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(4)
        p.paragraph_format.space_before = Pt(12)
        r = p.add_run(label)
        set_run_font(r, 12, False, "宋体")
    doc.add_page_break()


def add_toc_placeholder(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("目录")
    set_run_font(r, 16, True, "黑体")
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = None
    r = p.add_run("请在 Word 中使用“引用 -> 目录 -> 自动目录”生成。")
    set_run_font(r, 10.5, False, "宋体")
    doc.add_page_break()


def add_achievement_blank(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("学术论文和科研成果目录")
    set_run_font(r, 16, True, "黑体")
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = None
    r = p.add_run("（本页按用户要求保留为空页，不补充成果条目。）")
    set_run_font(r, 10.5, False, "宋体")
    doc.add_page_break()


def clean_inline(text):
    text = text.replace("**", "")
    text = text.replace("`", "")
    return text.strip()


def add_markdown_image(doc, line):
    m = re.search(r"!\[[^\]]*\]\(([^)]+)\)", line)
    if not m:
        return False
    path = Path(m.group(1))
    if not path.exists():
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = None
        r = p.add_run(f"[图片待插入：{path}]")
        set_run_font(r, 10.5, False, "宋体")
        return True
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    try:
        run = p.add_run()
        run.add_picture(str(path), width=Inches(5.8))
    except Exception:
        p.add_run(f"[图片无法自动插入：{path}]")
    return True


def add_table(doc, rows):
    parsed = []
    for row in rows:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        parsed.append(cells)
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
            text = row[j] if j < len(row) else ""
            set_cell_text(table.cell(i, j), clean_inline(text), bold=(i == 0))
    doc.add_paragraph()


def add_md_file(doc, filename, forced_heading=None):
    path = PAPER / filename
    lines = path.read_text(encoding="utf-8").splitlines()
    if forced_heading:
        doc.add_heading(forced_heading, level=1)

    in_code = False
    table_buf = []

    def flush_table():
        nonlocal table_buf
        if table_buf:
            add_table(doc, table_buf)
            table_buf = []

    seen_content = False
    for raw in lines:
        line = raw.rstrip()
        if line.strip().startswith("```"):
            flush_table()
            in_code = not in_code
            continue
        if in_code:
            if not line.strip():
                continue
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = None
            r = p.add_run(line)
            set_run_font(r, 9, False, "Consolas")
            continue
        if not line.strip():
            flush_table()
            continue
        if line.lstrip().startswith("|") and line.rstrip().endswith("|"):
            table_buf.append(line)
            continue
        flush_table()
        if add_markdown_image(doc, line):
            seen_content = True
            continue
        if line.startswith("# "):
            source_title = clean_inline(line[2:])
            if not forced_heading and "初稿" not in source_title:
                doc.add_heading(clean_inline(line[2:]), level=1)
                seen_content = True
            continue
        if line.startswith("## "):
            doc.add_heading(clean_inline(line[3:]), level=2)
            seen_content = True
            continue
        if line.startswith("### "):
            doc.add_heading(clean_inline(line[4:]), level=3)
            seen_content = True
            continue
        if re.match(r"^\s*[-*]\s+", line):
            p = doc.add_paragraph(style="List Bullet") if has_style(doc, "List Bullet") else doc.add_paragraph()
            p.paragraph_format.first_line_indent = None
            prefix = "" if has_style(doc, "List Bullet") else "· "
            r = p.add_run(prefix + clean_inline(re.sub(r"^\s*[-*]\s+", "", line)))
            set_run_font(r)
            seen_content = True
            continue
        if re.match(r"^\s*\d+\.\s+", line):
            p = doc.add_paragraph(style="List Number") if has_style(doc, "List Number") else doc.add_paragraph()
            p.paragraph_format.first_line_indent = None
            number = re.match(r"^\s*(\d+\.)\s+", line).group(1)
            prefix = "" if has_style(doc, "List Number") else number + " "
            r = p.add_run(prefix + clean_inline(re.sub(r"^\s*\d+\.\s+", "", line)))
            set_run_font(r)
            seen_content = True
            continue
        p = doc.add_paragraph()
        r = p.add_run(clean_inline(line))
        set_run_font(r)
        seen_content = True
    flush_table()


def add_front_and_body(doc):
    for filename, heading in FRONT:
        add_md_file(doc, filename, heading)
        doc.add_page_break()
    add_toc_placeholder(doc)
    for filename, heading in BODY:
        add_md_file(doc, filename, heading)
        if filename not in ("致谢初稿.md",):
            doc.add_page_break()
    add_achievement_blank(doc)


def build(out_path, use_template=False, preserve_template_frontmatter=False):
    if preserve_template_frontmatter:
        doc = setup_template_frontmatter_document()
    else:
        doc = setup_document(use_template=use_template)
        note = "硕士学位论文整稿草案（学校模板承载版，待最终精排）" if use_template else "硕士学位论文整稿草案（待按学校模板最终排版）"
        add_cover(doc, note)

    add_front_and_body(doc)

    target = out_path
    try:
        doc.save(target)
    except PermissionError:
        target = out_path.with_name(out_path.stem + "_新生成.docx")
        doc.save(target)
    print(target)


def main():
    build(OUT, use_template=False)
    build(OUT_TEMPLATE, use_template=True)
    build(PAPER / "硕士论文整稿草案_学校模板前置页保留版.docx", preserve_template_frontmatter=True)


if __name__ == "__main__":
    main()
