"""Prepare DIC Challenge Sample 12 images for public-dataset validation.

The original Sample 12 package contains an image sequence and an ROI image, but
does not provide dense displacement ground truth in the local copy. This script
therefore creates image pairs for qualitative external validation only.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def load_roi_bbox(path: Path) -> tuple[int, int, int, int] | None:
    if not path.exists():
        return None
    roi = np.asarray(Image.open(path).convert("L"))
    mask = roi > 0
    if not np.any(mask):
        return None
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crop_to_bbox_or_center(image: Image.Image, bbox: tuple[int, int, int, int] | None, crop_size: int) -> Image.Image:
    if bbox is not None:
        left, top, right, bottom = bbox
        cx = (left + right) // 2
        cy = (top + bottom) // 2
    else:
        cx = image.width // 2
        cy = image.height // 2

    half = crop_size // 2
    left = max(0, min(image.width - crop_size, cx - half))
    top = max(0, min(image.height - crop_size, cy - half))
    return image.crop((left, top, left + crop_size, top + crop_size))


def normalize_to_png(src: Path, dst: Path, bbox: tuple[int, int, int, int] | None, crop_size: int) -> None:
    image = Image.open(src).convert("L")
    if crop_size > 0:
        image = crop_to_bbox_or_center(image, bbox, crop_size)
    image.save(dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--reference-index", type=int, default=0)
    args = parser.parse_args()

    images = sorted(args.sample_dir.glob("ohtcfrp_*.tif"))
    if not images:
        raise FileNotFoundError(f"No ohtcfrp_*.tif images found in {args.sample_dir}")
    if args.reference_index < 0 or args.reference_index >= len(images):
        raise ValueError("--reference-index is out of range")

    img_dir = args.out / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    bbox = load_roi_bbox(args.sample_dir / "roi.tif")

    ref_src = images[args.reference_index]
    ref_name = f"ref_{args.reference_index:02d}.png"
    normalize_to_png(ref_src, img_dir / ref_name, bbox, args.crop_size)

    rows: list[list[str]] = []
    for image in images:
        idx = int(image.stem.rsplit("_", 1)[-1])
        if idx == args.reference_index:
            continue
        def_name = f"def_{idx:02d}.png"
        normalize_to_png(image, img_dir / def_name, bbox, args.crop_size)
        rows.append([ref_name, def_name, f"sample12_{args.reference_index:02d}_{idx:02d}", str(idx)])

    with (args.out / "PublicPair_Annotations.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["reference_image", "deformed_image", "pair_id", "source_index"])
        writer.writerows(rows)

    with (args.out / "README_public_validation.txt").open("w", encoding="utf-8") as f:
        f.write(
            "DIC Challenge Sample 12 prepared for qualitative public validation.\n"
            "The local package does not include dense displacement ground truth, so this\n"
            "prepared subset is intended for prediction visualization and trend analysis,\n"
            "not MAE/RMSE/EPE evaluation.\n"
        )

    print(f"Prepared {len(rows)} public validation pairs at {args.out}")


if __name__ == "__main__":
    main()
