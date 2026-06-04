"""Sparse traditional DIC baseline with integer-pixel local ZNCC search.

This is a lightweight, reproducible baseline rather than a full IC-GN
implementation. It evaluates displacement only at grid nodes to keep runtime
reasonable on CPU.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def load_disp(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",").astype(np.float32)


def zncc(a: np.ndarray, b: np.ndarray) -> float:
    aa = a - float(np.mean(a))
    bb = b - float(np.mean(b))
    denom = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb))) + 1e-8
    return float(np.sum(aa * bb) / denom)


def estimate_sparse(
    ref: np.ndarray,
    deformed: np.ndarray,
    subset_radius: int,
    search_radius: int,
    step: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, w = ref.shape
    margin = subset_radius + search_radius + 1
    ys = np.arange(margin, h - margin, step, dtype=np.int32)
    xs = np.arange(margin, w - margin, step, dtype=np.int32)
    pred_u = np.zeros((len(ys), len(xs)), dtype=np.float32)
    pred_v = np.zeros_like(pred_u)

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            ref_patch = ref[
                y - subset_radius : y + subset_radius + 1,
                x - subset_radius : x + subset_radius + 1,
            ]
            best_score = -2.0
            best_dx = 0
            best_dy = 0
            for dy in range(-search_radius, search_radius + 1):
                yy = y + dy
                for dx in range(-search_radius, search_radius + 1):
                    xx = x + dx
                    def_patch = deformed[
                        yy - subset_radius : yy + subset_radius + 1,
                        xx - subset_radius : xx + subset_radius + 1,
                    ]
                    score = zncc(ref_patch, def_patch)
                    if score > best_score:
                        best_score = score
                        best_dx = dx
                        best_dy = dy
            pred_u[iy, ix] = best_dx
            pred_v[iy, ix] = best_dy
    return xs, ys, pred_u, pred_v


def sparse_metrics(
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    true_u: np.ndarray,
    true_v: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
) -> dict[str, float]:
    gt_u = true_u[np.ix_(ys, xs)]
    gt_v = true_v[np.ix_(ys, xs)]
    du = pred_u - gt_u
    dv = pred_v - gt_v
    epe = np.sqrt(du * du + dv * dv)
    diff = np.stack([du, dv], axis=0)
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "epe": float(np.mean(epe)),
        "max_epe": float(np.max(epe)),
        "node_count": int(pred_u.size),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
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

    result_rows = []
    totals = {"mae": 0.0, "rmse": 0.0, "epe": 0.0, "max_epe": 0.0, "time_ms": 0.0, "node_count": 0.0}
    for idx, row in enumerate(rows):
        ref_name, def_name, u_name, v_name = row[:4]
        ref = load_gray(args.data / "img" / ref_name)
        deformed = load_gray(args.data / "img" / def_name)
        true_u = load_disp(args.data / "Displacement" / u_name)
        true_v = load_disp(args.data / "Displacement" / v_name)

        start = time.perf_counter()
        xs, ys, pred_u, pred_v = estimate_sparse(
            ref,
            deformed,
            subset_radius=args.subset_radius,
            search_radius=args.search_radius,
            step=args.step,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        item = sparse_metrics(pred_u, pred_v, true_u, true_v, xs, ys)
        item["index"] = idx
        item["time_ms"] = elapsed_ms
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
        "time_ms": totals["time_ms"] / n,
        "node_count": totals["node_count"] / n,
        "subset_radius": args.subset_radius,
        "search_radius": args.search_radius,
        "step": args.step,
        "sample_count": n,
    }

    with (args.out / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["index", "mae", "rmse", "epe", "max_epe", "time_ms", "node_count"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result_rows)

    with (args.out / "summary_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print(summary)


if __name__ == "__main__":
    main()
