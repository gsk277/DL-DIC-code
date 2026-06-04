"""Evaluate saved dense displacement predictions on a subset of samples."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def load_csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",").astype(np.float32)


def field_metrics(pred_u: np.ndarray, pred_v: np.ndarray, true_u: np.ndarray, true_v: np.ndarray) -> dict[str, float]:
    du = pred_u - true_u
    dv = pred_v - true_v
    epe = np.sqrt(du * du + dv * dv)
    diff = np.stack([du, dv], axis=0)
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "epe": float(np.mean(epe)),
        "max_epe": float(np.max(epe)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--target-split", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with args.annotations.open("r", encoding="utf-8") as f:
        rows = [row for row in csv.reader(f) if row]
    rows = rows[: args.limit] if args.limit > 0 else rows

    result_rows = []
    totals = {"mae": 0.0, "rmse": 0.0, "epe": 0.0, "max_epe": 0.0}
    for idx, row in enumerate(rows):
        stem = f"{idx:06d}"
        pred_u = load_csv(args.prediction_dir / f"pred_u_{stem}.csv")
        pred_v = load_csv(args.prediction_dir / f"pred_v_{stem}.csv")
        true_u = load_csv(args.target_split / "Displacement" / row[2])
        true_v = load_csv(args.target_split / "Displacement" / row[3])
        item = field_metrics(pred_u, pred_v, true_u, true_v)
        item["index"] = idx
        result_rows.append(item)
        for key in totals:
            if key == "max_epe":
                totals[key] = max(totals[key], item[key])
            else:
                totals[key] += item[key]

    n = max(1, len(result_rows))
    summary = {
        "mae": totals["mae"] / n,
        "rmse": totals["rmse"] / n,
        "epe": totals["epe"] / n,
        "max_epe": totals["max_epe"],
        "sample_count": n,
    }
    with (args.out / "summary_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    print(summary)


if __name__ == "__main__":
    main()
