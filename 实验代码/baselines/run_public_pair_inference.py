"""Run trained DIC models on public image pairs without ground truth.

Outputs predicted displacement CSVs, simple displacement/strain statistics, and
preview figures. Use this for DIC Challenge samples that do not provide dense
ground truth in the local package.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.correlation_unet import (  # noqa: E402
    CoarseToFineRefinedCorrelationUNet,
    CorrelationUNet,
    MultiScaleCorrelationUNet,
    RefinedMultiScaleCorrelationUNet,
)


def build_model(name: str, radius: int, coarse_scale: int) -> torch.nn.Module:
    if name == "correlation_unet":
        return CorrelationUNet(radius=radius)
    if name == "multiscale_correlation_unet":
        return MultiScaleCorrelationUNet(radius=radius)
    if name == "refined_multiscale_correlation_unet":
        return RefinedMultiScaleCorrelationUNet(radius=radius)
    if name == "coarse_to_fine_refined_correlation_unet":
        return CoarseToFineRefinedCorrelationUNet(radius=radius, coarse_scale=coarse_scale)
    raise ValueError(f"Unsupported model: {name}")


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def strain_from_flow(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    du_dy, du_dx = np.gradient(u)
    dv_dy, dv_dx = np.gradient(v)
    return du_dx, dv_dy, du_dy + dv_dx


def add_map(ax, data: np.ndarray, title: str, cmap: str = "viridis", symmetric: bool = False) -> None:
    if symmetric:
        vmax = float(np.nanmax(np.abs(data))) + 1e-12
        vmin = -vmax
    else:
        vmin = float(np.nanmin(data))
        vmax = float(np.nanmax(data)) + 1e-12
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)


def save_preview(out_path: Path, ref: np.ndarray, deformed: np.ndarray, u: np.ndarray, v: np.ndarray, title: str) -> None:
    mag = np.sqrt(u * u + v * v)
    exx, eyy, gxy = strain_from_flow(u, v)

    fig, axes = plt.subplots(2, 4, figsize=(13, 6), dpi=160)
    fig.suptitle(title, fontsize=12)
    axes[0, 0].imshow(ref, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Reference", fontsize=9)
    axes[0, 1].imshow(deformed, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("Deformed", fontsize=9)
    add_map(axes[0, 2], u, "Pred u / px", symmetric=True)
    add_map(axes[0, 3], v, "Pred v / px", symmetric=True)
    add_map(axes[1, 0], mag, "Pred magnitude / px", cmap="magma")
    add_map(axes[1, 1], exx, "Pred exx", cmap="coolwarm", symmetric=True)
    add_map(axes[1, 2], eyy, "Pred eyy", cmap="coolwarm", symmetric=True)
    add_map(axes[1, 3], gxy, "Pred gxy", cmap="coolwarm", symmetric=True)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path)
    plt.close(fig)


def read_pairs(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return [row for row in reader]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=[
            "correlation_unet",
            "multiscale_correlation_unet",
            "refined_multiscale_correlation_unet",
            "coarse_to_fine_refined_correlation_unet",
        ],
        required=True,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corr-radius", type=int, default=3)
    parser.add_argument("--coarse-scale", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pred_dir = args.out / "PredictedDisplacement"
    fig_dir = args.out / "figures"
    pred_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = build_model(args.model, args.corr_radius, args.coarse_scale).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()

    pairs = read_pairs(args.annotations)
    if args.limit > 0:
        pairs = pairs[: args.limit]

    rows = []
    with torch.no_grad():
        for row in pairs:
            pair_id = row["pair_id"]
            ref = load_gray(args.pair_dir / "img" / row["reference_image"])
            deformed = load_gray(args.pair_dir / "img" / row["deformed_image"])
            x = torch.from_numpy(np.stack([ref, deformed], axis=0)[None]).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            pred = model(x)
            if isinstance(pred, (list, tuple)):
                pred = pred[-1]
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            pred_np = pred.detach().cpu().numpy()[0]
            u = pred_np[0]
            v = pred_np[1]
            mag = np.sqrt(u * u + v * v)
            exx, eyy, gxy = strain_from_flow(u, v)

            np.savetxt(pred_dir / f"pred_u_{pair_id}.csv", u, delimiter=",", fmt="%.6f")
            np.savetxt(pred_dir / f"pred_v_{pair_id}.csv", v, delimiter=",", fmt="%.6f")
            save_preview(fig_dir / f"{pair_id}_prediction.png", ref, deformed, u, v, pair_id)

            rows.append(
                {
                    "pair_id": pair_id,
                    "source_index": row.get("source_index", ""),
                    "mean_abs_u": float(np.mean(np.abs(u))),
                    "mean_abs_v": float(np.mean(np.abs(v))),
                    "mean_magnitude": float(np.mean(mag)),
                    "max_magnitude": float(np.max(mag)),
                    "std_magnitude": float(np.std(mag)),
                    "mean_abs_exx": float(np.mean(np.abs(exx))),
                    "mean_abs_eyy": float(np.mean(np.abs(eyy))),
                    "mean_abs_gxy": float(np.mean(np.abs(gxy))),
                    "time_ms": elapsed_ms,
                }
            )

    with (args.out / "public_prediction_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "pair_id",
            "source_index",
            "mean_abs_u",
            "mean_abs_v",
            "mean_magnitude",
            "max_magnitude",
            "std_magnitude",
            "mean_abs_exx",
            "mean_abs_eyy",
            "mean_abs_gxy",
            "time_ms",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} public predictions to {args.out}")


if __name__ == "__main__":
    main()
