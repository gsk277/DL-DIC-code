from pathlib import Path
import sys

import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    pdf_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(str(pdf_path))
    total = len(pdf)
    pages = [int(x) for x in sys.argv[3:]] or list(range(1, total + 1))
    print(f"pages={total}")
    rendered = []
    for page_no in pages:
        if page_no < 1 or page_no > total:
            continue
        page = pdf[page_no - 1]
        bitmap = page.render(scale=1.4)
        image = bitmap.to_pil()
        out = out_dir / f"page_{page_no:03d}.png"
        image.save(out)
        rendered.append(out)
        print(out)
    if rendered:
        make_contact_sheets(rendered, out_dir)


def make_contact_sheets(paths: list[Path], out_dir: Path) -> None:
    thumb_w = 220
    cols = 5
    rows_per_sheet = 4
    label_h = 26
    margin = 14
    font = ImageFont.load_default()
    for sheet_idx, start in enumerate(range(0, len(paths), cols * rows_per_sheet), 1):
        batch = paths[start : start + cols * rows_per_sheet]
        thumbs = []
        for path in batch:
            image = Image.open(path).convert("RGB")
            thumb_h = int(image.height * thumb_w / image.width)
            image = image.resize((thumb_w, thumb_h))
            thumbs.append((path, image))
        cell_h = max(image.height for _, image in thumbs) + label_h
        sheet = Image.new(
            "RGB",
            (margin * 2 + cols * thumb_w, margin * 2 + rows_per_sheet * cell_h),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        for i, (path, image) in enumerate(thumbs):
            row, col = divmod(i, cols)
            x = margin + col * thumb_w
            y = margin + row * cell_h
            sheet.paste(image, (x, y + label_h))
            draw.text((x + 4, y + 6), path.stem, fill=(0, 0, 0), font=font)
        out = out_dir / f"contact_sheet_{sheet_idx:02d}.png"
        sheet.save(out)
        print(out)


if __name__ == "__main__":
    main()
