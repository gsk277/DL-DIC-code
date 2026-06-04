"""Evaluate saved dense displacement predictions on the same sparse DIC grid."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def load_csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",").astype(np.float32)


def metrics_on_grid(
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    true_u: np.ndarray,
    true_v: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
) -> dict[str, float]:
    pu = pred_u[np.ix_(ys, xs)]
    pv = pred_v[np.ix_(ys, xs)]
    gu = true_u[np.ix_(ys, xs)]
    gv = true_v[np.ix_(ys, xs)]
    du = pu - gu
    dv = pv - gv
    epe = np.sqrt(du * du + dv * dv)
    diff = np.stack([du, dv], axis=0)
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "epe": float(np.mean(epe)),
        "max_epe": float(np.max(epe)),
        "node_count": int(epe.size),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--target-split", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--subset-radius", type=int, default=10)
    parser.add_argument("--search-radius", type=int, default=12)
    parser.add_argument("--step", type=int, default=16)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with args.annotations.open("r", encoding="utf-8") as f:
        rows = [row for row in csv.reader(f) if row]
    rows = rows[: args.limit] if args.limit > 0 else rows

    first_u = load_csv(args.target_split / "Displacement" / rows[0][2])
    h, w = first_u.shape
    margin = args.subset_radius + args.search_radius + 1
    ys = np.arange(margin, h - margin, args.step, dtype=np.int32)
    xs = np.arange(margin, w - margin, args.step, dtype=np.int32)

    result_rows = []
    totals = {"mae": 0.0, "rmse": 0.0, "epe": 0.0, "max_epe": 0.0, "node_count": 0.0}
    for idx, row in enumerate(rows):
        stem = f"{idx:06d}"
        pred_u = load_csv(args.prediction_dir / f"pred_u_{stem}.csv")
        pred_v = load_csv(args.prediction_dir / f"pred_v_{stem}.csv")
        true_u = load_csv(args.target_split / "Displacement" / row[2])
        true_v = load_csv(args.target_split / "Displacement" / row[3])
        item = metrics_on_grid(pred_u, pred_v, true_u, true_v, xs, ys)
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
        "node_count": totals["node_count"] / n,
        "subset_radius": args.subset_radius,
        "search_radius": args.search_radius,
        "step": args.step,
        "sample_count": n,
    }
    with (args.out / "per_sample_sparse_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "mae", "rmse", "epe", "max_epe", "node_count"])
        writer.writeheader()
        writer.writerows(result_rows)
    with (args.out / "summary_sparse_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    print(summary)


if __name__ == "__main__":
    main()
