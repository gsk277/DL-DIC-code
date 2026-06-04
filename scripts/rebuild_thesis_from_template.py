from pathlib import Path
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, Cm


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "大论文"
TEMPLATE = Path(r"D:/科研/毕业论文/上交毕业论文模板（word).docx")
OUT = PAPER / "硕士论文_学校模板迁移版.docx"

CONTENT = [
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


def set_run_font(run, size=10.5, bold=False, font="宋体"):
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    run.font.size = Pt(size)
    run.bold = bold


def set_page_layout(doc):
    for section in doc.sections:
        section.top_margin = Cm(3.5)
        section.bottom_margin = Cm(4.0)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)
        section.gutter = Cm(0.5)
        section.header_distance = Cm(2.5)
        section.footer_distance = Cm(3.0)


def clear_after_abstract(doc):
    marker = None
    for paragraph in doc.paragraphs:
        if paragraph.text.strip() in {"摘　要", "摘 要", "摘要"}:
            marker = paragraph._element
            break
    if marker is None:
        raise RuntimeError("Cannot find abstract marker in template.")

    body = doc._body._element
    remove = False
    for child in list(body):
        if child is marker:
            remove = True
        if remove and child.tag != qn("w:sectPr"):
            body.remove(child)


def add_page_number_if_empty(section):
    footer = section.footer
    paragraph = footer.paragraphs[0]
    if paragraph.text.strip():
        return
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


def normalize_styles(doc):
    if "Normal" in [s.name for s in doc.styles]:
        style = doc.styles["Normal"]
        style.font.name = "宋体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        style.font.size = Pt(10.5)
        style.paragraph_format.line_spacing = 1.5
        style.paragraph_format.first_line_indent = Cm(0.74)
        style.paragraph_format.space_after = Pt(0)

    for name, font, size in [
        ("Heading 1", "黑体", 16),
        ("Heading 2", "黑体", 14),
        ("Heading 3", "黑体", 12),
        ("标题 1", "黑体", 16),
        ("标题 1*", "黑体", 16),
    ]:
        try:
            style = doc.styles[name]
        except KeyError:
            continue
        style.font.name = font
        style._element.rPr.rFonts.set(qn("w:eastAsia"), font)
        style.font.size = Pt(size)
        style.font.bold = True


def clean_inline(text):
    text = text.replace("**", "")
    text = text.replace("`", "")
    return text.strip()


def heading_style(doc, level):
    if level == 1:
        for name in ("Heading 1", "标题 1*", "标题 1"):
            try:
                doc.styles[name]
                return name
            except KeyError:
                pass
    return f"Heading {level}"


def has_style(doc, name):
    try:
        doc.styles[name]
        return True
    except KeyError:
        return False


def add_list_paragraph(doc, text, ordered=False):
    style = None
    if ordered:
        for name in ("List Number", "编号", "List Paragraph"):
            if has_style(doc, name):
                style = name
                break
    else:
        for name in ("List Bullet", "项目符号", "List Paragraph"):
            if has_style(doc, name):
                style = name
                break
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    p.paragraph_format.first_line_indent = None
    prefix = "" if style else ("1. " if ordered else "- ")
    run = p.add_run(prefix + text)
    set_run_font(run)


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=heading_style(doc, min(level, 3)))
    p.paragraph_format.first_line_indent = None
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(clean_inline(text))
    set_run_font(run, size=16 if level == 1 else 14 if level == 2 else 12, bold=True, font="黑体")


def add_table(doc, rows):
    parsed = []
    for row in rows:
        cells = [clean_inline(c) for c in row.strip().strip("|").split("|")]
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
            cell = table.cell(i, j)
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.first_line_indent = None
            run = paragraph.add_run(row[j] if j < len(row) else "")
            set_run_font(run, size=9, bold=(i == 0))
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    doc.add_paragraph()


def add_image_if_present(doc, line):
    match = re.search(r"!\[[^\]]*\]\(([^)]+)\)", line)
    if not match:
        return False
    image_path = Path(match.group(1))
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = None
    if image_path.exists():
        try:
            paragraph.add_run().add_picture(str(image_path), width=Inches(5.7))
        except Exception:
            run = paragraph.add_run(f"[图片待手动插入：{image_path}]")
            set_run_font(run)
    else:
        run = paragraph.add_run(f"[图片待手动插入：{image_path}]")
        set_run_font(run)
    return True


def add_toc_placeholder(doc):
    add_heading(doc, "目　录", level=1)
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = None
    run = p.add_run("请在 Word 中使用“引用 -> 目录 -> 自动目录”更新目录。")
    set_run_font(run)
    doc.add_page_break()


def add_achievement_blank(doc):
    add_heading(doc, "学术论文和科研成果目录", level=1)
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = None
    run = p.add_run("（本页按要求保留为空页，不补充成果条目。）")
    set_run_font(run)


def add_markdown_file(doc, file_name, forced_heading=None):
    path = PAPER / file_name
    lines = path.read_text(encoding="utf-8").splitlines()
    if forced_heading:
        add_heading(doc, forced_heading, level=1)

    in_code = False
    table_rows = []

    def flush_table():
        nonlocal table_rows
        if table_rows:
            add_table(doc, table_rows)
            table_rows = []

    for raw_line in lines:
        line = raw_line.rstrip()
        if line.strip().startswith("```"):
            flush_table()
            in_code = not in_code
            continue
        if in_code:
            if not line.strip():
                continue
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = None
            run = p.add_run(line)
            set_run_font(run, size=9, font="Consolas")
            continue
        if not line.strip():
            flush_table()
            continue
        if line.lstrip().startswith("|") and line.rstrip().endswith("|"):
            table_rows.append(line)
            continue
        flush_table()
        if add_image_if_present(doc, line):
            continue
        if line.startswith("# "):
            title = clean_inline(line[2:])
            if not forced_heading and "初稿" not in title:
                add_heading(doc, title, level=1)
            continue
        if line.startswith("## "):
            add_heading(doc, clean_inline(line[3:]), level=2)
            continue
        if line.startswith("### "):
            add_heading(doc, clean_inline(line[4:]), level=3)
            continue
        if re.match(r"^\s*[-*]\s+", line):
            add_list_paragraph(doc, clean_inline(re.sub(r"^\s*[-*]\s+", "", line)), ordered=False)
            continue
        if re.match(r"^\s*\d+\.\s+", line):
            add_list_paragraph(doc, clean_inline(re.sub(r"^\s*\d+\.\s+", "", line)), ordered=True)
            continue
        p = doc.add_paragraph()
        run = p.add_run(clean_inline(line))
        set_run_font(run)
    flush_table()


def main():
    doc = Document(TEMPLATE)
    clear_after_abstract(doc)
    set_page_layout(doc)
    normalize_styles(doc)
    for section in doc.sections:
        add_page_number_if_empty(section)

    add_markdown_file(doc, "摘要与关键词初稿.md")
    doc.add_page_break()
    add_toc_placeholder(doc)
    for file_name, heading in CONTENT[1:]:
        add_markdown_file(doc, file_name, heading)
        doc.add_page_break()
    add_achievement_blank(doc)

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
