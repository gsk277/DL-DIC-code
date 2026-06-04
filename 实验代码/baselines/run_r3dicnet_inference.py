"""Run R3-DICnet inference on an R3-format synthetic dataset.

This script intentionally avoids cv2 so it can run in a minimal Python
environment with torch, numpy, and PIL.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_gray(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr[None, None])


def load_disp(path_u: Path, path_v: Path) -> torch.Tensor:
    u = np.loadtxt(path_u, delimiter=",").astype(np.float32)
    v = np.loadtxt(path_v, delimiter=",").astype(np.float32)
    return torch.from_numpy(np.stack([u, v])[None])


def metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    diff = pred - target
    epe_map = torch.linalg.vector_norm(diff, dim=1)
    return {
        "mae": float(diff.abs().mean().item()),
        "rmse": float(torch.sqrt((diff * diff).mean()).item()),
        "epe": float(epe_map.mean().item()),
        "max_epe": float(epe_map.max().item()),
    }


def save_preview(path: Path, pred: torch.Tensor, target: torch.Tensor) -> None:
    pred_np = pred.detach().cpu().numpy()[0]
    target_np = target.detach().cpu().numpy()[0]
    err = np.sqrt(np.sum((pred_np - target_np) ** 2, axis=0))
    mag = np.sqrt(np.sum(target_np**2, axis=0))

    def norm_img(x: np.ndarray) -> Image.Image:
        y = (x - x.min()) / (x.max() - x.min() + 1e-6)
        return Image.fromarray(np.uint8(255 * y), mode="L")

    panels = [norm_img(mag), norm_img(err)]
    w, h = panels[0].size
    sheet = Image.new("L", (2 * w, h), 255)
    sheet.paste(panels[0], (0, 0))
    sheet.paste(panels[1], (w, 0))
    sheet.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True, help="Path to R3-DICnet repo")
    parser.add_argument("--data", type=Path, required=True, help="Dataset split dir, e.g. .../Test")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 means all rows")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo))
    from model.R3Dicnet import DIC  # noqa: PLC0415

    args.out.mkdir(parents=True, exist_ok=True)
    pred_dir = args.out / "PredictedDisplacement"
    if args.save_predictions:
        pred_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    model = DIC(max_disp=4)
    checkpoint = torch.load(args.weights, map_location=device)
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()

    rows: list[list[str]] = []
    with args.annotations.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                rows.append(row)
    if args.limit > 0:
        rows = rows[: args.limit]

    result_rows = []
    totals = {"mae": 0.0, "rmse": 0.0, "epe": 0.0, "max_epe": 0.0, "time_ms": 0.0}
    for idx, row in enumerate(rows):
        ref_name, def_name, u_name, v_name = row[:4]
        ref = load_gray(args.data / "img" / ref_name).to(device)
        deformed = load_gray(args.data / "img" / def_name).to(device)
        target = load_disp(args.data / "Displacement" / u_name, args.data / "Displacement" / v_name).to(device)

        start = time.perf_counter()
        with torch.no_grad():
            output = model(ref, deformed, 8)
            pred = output[-1] if isinstance(output, (list, tuple)) else output
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        item = metrics(pred.cpu(), target.cpu())
        item["time_ms"] = elapsed_ms
        for key in totals:
            totals[key] += item[key]
        result_rows.append({"index": idx, **item})

        if idx == 0:
            save_preview(args.out / "preview_target_mag_and_error.png", pred.cpu(), target.cpu())
        if args.save_predictions:
            pred_np = pred.detach().cpu().numpy()[0]
            stem = f"{idx:06d}"
            np.savetxt(pred_dir / f"pred_u_{stem}.csv", pred_np[0], delimiter=",", fmt="%.6f")
            np.savetxt(pred_dir / f"pred_v_{stem}.csv", pred_np[1], delimiter=",", fmt="%.6f")

    n = max(1, len(result_rows))
    summary = {key: value / n for key, value in totals.items()}

    with (args.out / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["index", "mae", "rmse", "epe", "max_epe", "time_ms"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result_rows)

    with (args.out / "summary_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["mae", "rmse", "epe", "max_epe", "time_ms"])
        writer.writeheader()
        writer.writerow(summary)

    print(summary)


if __name__ == "__main__":
    main()
