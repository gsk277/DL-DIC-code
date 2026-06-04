"""Evaluate strain from predicted displacement CSV files.

Expected input:
  prediction_dir/pred_u_000000.csv
  prediction_dir/pred_v_000000.csv
  target_split/Strain/exx_000000.csv
  target_split/Strain/eyy_000000.csv
  target_split/Strain/gxy_000000.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def compute_strain(u: np.ndarray, v: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    du_dy, du_dx = np.gradient(u, spacing, spacing)
    dv_dy, dv_dx = np.gradient(v, spacing, spacing)
    return du_dx, dv_dy, du_dy + dv_dx


def field_metrics(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    diff = pred - target
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    return mae, rmse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--target-split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--spacing", type=float, default=1.0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pred_u_files = sorted(args.prediction_dir.glob("pred_u_*.csv"))
    if args.limit > 0:
        pred_u_files = pred_u_files[: args.limit]

    rows = []
    totals = {
        "exx_mae": 0.0,
        "exx_rmse": 0.0,
        "eyy_mae": 0.0,
        "eyy_rmse": 0.0,
        "gxy_mae": 0.0,
        "gxy_rmse": 0.0,
    }
    for i, u_path in enumerate(pred_u_files):
        stem = u_path.stem.replace("pred_u_", "")
        v_path = args.prediction_dir / f"pred_v_{stem}.csv"
        u = np.loadtxt(u_path, delimiter=",").astype(np.float32)
        v = np.loadtxt(v_path, delimiter=",").astype(np.float32)
        exx, eyy, gxy = compute_strain(u, v, args.spacing)

        true_exx = np.loadtxt(args.target_split / "Strain" / f"exx_{stem}.csv", delimiter=",").astype(np.float32)
        true_eyy = np.loadtxt(args.target_split / "Strain" / f"eyy_{stem}.csv", delimiter=",").astype(np.float32)
        true_gxy = np.loadtxt(args.target_split / "Strain" / f"gxy_{stem}.csv", delimiter=",").astype(np.float32)

        exx_mae, exx_rmse = field_metrics(exx, true_exx)
        eyy_mae, eyy_rmse = field_metrics(eyy, true_eyy)
        gxy_mae, gxy_rmse = field_metrics(gxy, true_gxy)
        row = {
            "index": i,
            "exx_mae": exx_mae,
            "exx_rmse": exx_rmse,
            "eyy_mae": eyy_mae,
            "eyy_rmse": eyy_rmse,
            "gxy_mae": gxy_mae,
            "gxy_rmse": gxy_rmse,
        }
        rows.append(row)
        for key in totals:
            totals[key] += row[key]

    n = max(1, len(rows))
    summary = {key: value / n for key, value in totals.items()}

    fieldnames = ["index", "exx_mae", "exx_rmse", "eyy_mae", "eyy_rmse", "gxy_mae", "gxy_rmse"]
    with (args.out / "per_sample_strain_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with (args.out / "summary_strain_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print(summary)


if __name__ == "__main__":
    main()
