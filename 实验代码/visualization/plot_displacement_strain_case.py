"""Create displacement, error, and strain visualizations for one DIC sample."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def load_csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",").astype(np.float32)


def strain_from_flow(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    du_dy, du_dx = np.gradient(u)
    dv_dy, dv_dx = np.gradient(v)
    return du_dx, dv_dy, du_dy + dv_dx


def add_map(ax, data: np.ndarray, title: str, cmap: str = "viridis", symmetric: bool = False) -> None:
    if symmetric:
        vmax = float(np.nanmax(np.abs(data)))
        vmin = -vmax
    else:
        vmin = float(np.nanmin(data))
        vmax = float(np.nanmax(data))
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--sample-index", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with args.annotations.open("r", encoding="utf-8") as f:
        rows = [row for row in csv.reader(f) if row]
    row = rows[args.sample_index]
    ref_name, def_name, u_name, v_name = row[:4]
    stem = f"{args.sample_index:06d}"

    ref = load_gray(args.split_dir / "img" / ref_name)
    deformed = load_gray(args.split_dir / "img" / def_name)
    true_u = load_csv(args.split_dir / "Displacement" / u_name)
    true_v = load_csv(args.split_dir / "Displacement" / v_name)
    pred_u = load_csv(args.prediction_dir / f"pred_u_{stem}.csv")
    pred_v = load_csv(args.prediction_dir / f"pred_v_{stem}.csv")

    err_u = pred_u - true_u
    err_v = pred_v - true_v
    epe = np.sqrt(err_u * err_u + err_v * err_v)

    true_exx, true_eyy, true_gxy = strain_from_flow(true_u, true_v)
    pred_exx, pred_eyy, pred_gxy = strain_from_flow(pred_u, pred_v)

    fig, axes = plt.subplots(4, 4, figsize=(14, 13), dpi=160)
    if args.title:
        fig.suptitle(args.title, fontsize=13)

    axes[0, 0].imshow(ref, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Reference", fontsize=9)
    axes[0, 1].imshow(deformed, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("Deformed", fontsize=9)
    add_map(axes[0, 2], true_u, "True u / px")
    add_map(axes[0, 3], pred_u, "Pred u / px")

    add_map(axes[1, 0], err_u, "u error / px", cmap="coolwarm", symmetric=True)
    add_map(axes[1, 1], true_v, "True v / px")
    add_map(axes[1, 2], pred_v, "Pred v / px")
    add_map(axes[1, 3], err_v, "v error / px", cmap="coolwarm", symmetric=True)

    add_map(axes[2, 0], epe, "EPE / px", cmap="magma")
    add_map(axes[2, 1], true_exx, "True exx", cmap="coolwarm", symmetric=True)
    add_map(axes[2, 2], pred_exx, "Pred exx", cmap="coolwarm", symmetric=True)
    add_map(axes[2, 3], pred_exx - true_exx, "exx error", cmap="coolwarm", symmetric=True)

    add_map(axes[3, 0], true_eyy, "True eyy", cmap="coolwarm", symmetric=True)
    add_map(axes[3, 1], pred_eyy, "Pred eyy", cmap="coolwarm", symmetric=True)
    add_map(axes[3, 2], true_gxy, "True gxy", cmap="coolwarm", symmetric=True)
    add_map(axes[3, 3], pred_gxy, "Pred gxy", cmap="coolwarm", symmetric=True)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out_path = args.out / f"case_{stem}_disp_strain.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(out_path)


if __name__ == "__main__":
    main()
