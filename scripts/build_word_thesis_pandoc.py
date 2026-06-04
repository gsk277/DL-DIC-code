from pathlib import Path
import re
import shutil
import subprocess

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "大论文"
BUILD = PAPER / "_word_build"
REFERENCE = PAPER / "上交毕业论文模板（word).docx"
OUT = PAPER / "硕士论文Word整稿_除封面信息外已处理版.docx"
PDF = PAPER / "硕士论文Word整稿_除封面信息外已处理版.pdf"

FILES = [
    "摘要与关键词初稿.md",
    "第1章初稿.md",
    "第2章初稿.md",
    "第3章初稿.md",
    "第4章初稿.md",
    "第5章初稿.md",
    "参考文献.md",
    "附录A_代码与实验环境记录.md",
    "致谢初稿.md",
]

TOC_ITEMS = [
    ("摘要", "3"),
    ("Abstract", "4"),
    ("第 1 章 绪论", "6"),
    ("第 2 章 数字图像相关与深度学习变形测量基础", "13"),
    ("第 3 章 面向大变形二维 DIC 的粗到细相关残差位移场预测方法", "21"),
    ("第 4 章 基于位移-应变一致性约束的二维 DIC 位移-应变场精炼方法", "34"),
    ("第 5 章 总结与展望", "47"),
    ("参考文献", "52"),
    ("附录 A 代码与实验环境记录", "56"),
    ("致谢", "59"),
    ("学术论文和科研成果目录", "60"),
]


def page_break() -> str:
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def normalize_markdown(text: str) -> str:
    text = text.lstrip("\ufeff")
    text = re.sub(r"\\tag\{([^}]+)\}", r"\\qquad (\1)", text)
    text = text.replace("`I_ref`", "$I_{ref}$")
    text = text.replace("`I_def`", "$I_{def}$")
    text = text.replace("`U_gt`", "$U_{gt}$")
    text = text.replace("`U_pred`", "$U_{pred}$")
    text = text.replace("`U_s`", "$U_s$")
    text = text.replace("`U_0`", "$U_0$")
    text = text.replace("`Delta U`", "$\\Delta U$")
    text = text.replace("`delta U`", "$\\delta U$")
    text = text.replace("`G(.)`", "$G(\\cdot)$")
    text = text.replace("`C_ZNCC`", "$C_{ZNCC}$")
    text = text.replace("`f_i`", "$f_i$")
    text = text.replace("`g_i`", "$g_i$")
    text = text.replace("`f_bar`", "$\\bar{f}$")
    text = text.replace("`g_bar`", "$\\bar{g}$")
    text = text.replace("`epsilon_xx`", "$\\varepsilon_{xx}$")
    text = text.replace("`epsilon_yy`", "$\\varepsilon_{yy}$")
    text = text.replace("`gamma_xy`", "$\\gamma_{xy}$")
    text = text.replace("`e`", "$e$")
    text = text.replace("`u(x, y)`", "$u(x,y)$")
    text = text.replace("`v(x, y)`", "$v(x,y)$")
    text = text.replace("`U(x, y) = (u(x, y), v(x, y))`", "$U(x,y)=(u(x,y),v(x,y))$")
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text


def build_markdown() -> Path:
    BUILD.mkdir(exist_ok=True)
    md = BUILD / "thesis_word_source.md"
    parts: list[str] = []
    parts.append("# 基于深度学习的二维数字图像相关位移-应变场测量方法研究\n")
    parts.append("硕士学位论文整稿（学校 Word 模板迁移版）\n\n")
    for label in ["作者：", "导师：", "学院：", "专业：", "学号：", "完成日期："]:
        parts.append(f"{label}\n\n")
    parts.append(page_break())
    parts.append("\n\n# 目录\n\n")
    for title, page in TOC_ITEMS:
        parts.append(f"{title} .............................. {page}\n\n")
    parts.append(page_break())
    parts.append("\n\n")

    for idx, name in enumerate(FILES):
        text = normalize_markdown((PAPER / name).read_text(encoding="utf-8"))
        parts.append(text.strip())
        parts.append("\n\n")
        parts.append(page_break())
        parts.append("\n\n")

    parts.append("# 学术论文和科研成果目录\n\n")
    parts.append("（本页按要求保留为空页，不补充成果条目。）\n")
    md.write_text("\n".join(parts), encoding="utf-8")
    return md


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


def set_font(run, size=10.5, east="宋体", west="Times New Roman", bold=False) -> None:
    run.font.name = west
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east)
    run.font.size = Pt(size)
    run.bold = bold


def set_styles(doc: Document) -> None:
    sec = doc.sections[0]
    sec.top_margin = Cm(3.5)
    sec.bottom_margin = Cm(4.0)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)
    sec.gutter = Cm(0.5)
    sec.header_distance = Cm(2.5)
    sec.footer_distance = Cm(3.0)
    if sec.footer.paragraphs:
        add_page_number(sec.footer.paragraphs[0])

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


def postprocess_docx(path: Path) -> None:
    doc = Document(path)
    set_styles(doc)
    caption_style = doc.styles["题注 中"] if "题注 中" in [s.name for s in doc.styles] else None
    for p in doc.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        if text == "基于深度学习的二维数字图像相关位移-应变场测量方法研究":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = None
            for run in p.runs:
                set_font(run, 22, "黑体", bold=True)
        elif text == "硕士学位论文整稿（学校 Word 模板迁移版）":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = None
            for run in p.runs:
                set_font(run, 14)
        elif re.match(r"^(表|图)\s*\d+[-‑－]\d+", text) or re.match(r"^图\s*4-3\([ab]\)", text):
            if caption_style is not None:
                p.style = caption_style
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = None
            for run in p.runs:
                set_font(run, 10.5)
        elif text == "目录" or text in {"摘要", "Abstract", "参考文献", "致谢", "学术论文和科研成果目录"}:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = None
        elif ".............................." in text:
            p.paragraph_format.first_line_indent = None
            p.paragraph_format.tab_stops.add_tab_stop(Cm(15.5), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    doc.save(path)


def main() -> None:
    md = build_markdown()
    pandoc = shutil.which("pandoc") or r"E:\Anaconda\Scripts\pandoc.exe"
    subprocess.run(
        [
            pandoc,
            str(md),
            "-o",
            str(OUT),
            "--reference-doc",
            str(REFERENCE),
            "--from",
            "markdown+tex_math_dollars+raw_attribute+raw_html",
        ],
        check=True,
        cwd=ROOT,
    )
    postprocess_docx(OUT)
    print(OUT)
    print(PDF)


if __name__ == "__main__":
    main()
