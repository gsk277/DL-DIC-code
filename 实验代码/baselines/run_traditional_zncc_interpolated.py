"""Traditional DIC reference: sparse integer ZNCC plus dense interpolation."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image

from run_traditional_zncc_dic import estimate_sparse, load_disp, load_gray


def resize_grid(values: np.ndarray, height: int, width: int) -> np.ndarray:
    gh, gw = values.shape
    xs_old = np.linspace(0.0, 1.0, gw)
    ys_old = np.linspace(0.0, 1.0, gh)
    xs_new = np.linspace(0.0, 1.0, width)
    ys_new = np.linspace(0.0, 1.0, height)
    tmp = np.empty((gh, width), dtype=np.float32)
    for i in range(gh):
        tmp[i] = np.interp(xs_new, xs_old, values[i])
    out = np.empty((height, width), dtype=np.float32)
    for j in range(width):
        out[:, j] = np.interp(ys_new, ys_old, tmp[:, j])
    return out


def dense_metrics(pred_u: np.ndarray, pred_v: np.ndarray, true_u: np.ndarray, true_v: np.ndarray) -> dict[str, float]:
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
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--subset-radius", type=int, default=10)
    parser.add_argument("--search-radius", type=int, default=12)
    parser.add_argument("--step", type=int, default=16)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pred_dir = args.out / "PredictedDisplacement"
    pred_dir.mkdir(parents=True, exist_ok=True)

    with args.annotations.open("r", encoding="utf-8") as f:
        rows = [row for row in csv.reader(f) if row]
    rows = rows[: args.limit] if args.limit > 0 else rows

    result_rows = []
    totals = {"mae": 0.0, "rmse": 0.0, "epe": 0.0, "max_epe": 0.0, "time_ms": 0.0}
    for idx, row in enumerate(rows):
        ref_name, def_name, u_name, v_name = row[:4]
        ref = load_gray(args.data / "img" / ref_name)
        deformed = load_gray(args.data / "img" / def_name)
        true_u = load_disp(args.data / "Displacement" / u_name)
        true_v = load_disp(args.data / "Displacement" / v_name)

        start = time.perf_counter()
        _, _, sparse_u, sparse_v = estimate_sparse(
            ref,
            deformed,
            subset_radius=args.subset_radius,
            search_radius=args.search_radius,
            step=args.step,
        )
        pred_u = resize_grid(sparse_u, *true_u.shape)
        pred_v = resize_grid(sparse_v, *true_v.shape)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        stem = f"{idx:06d}"
        np.savetxt(pred_dir / f"pred_u_{stem}.csv", pred_u, delimiter=",", fmt="%.6f")
        np.savetxt(pred_dir / f"pred_v_{stem}.csv", pred_v, delimiter=",", fmt="%.6f")

        item = dense_metrics(pred_u, pred_v, true_u, true_v)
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
        "subset_radius": args.subset_radius,
        "search_radius": args.search_radius,
        "step": args.step,
        "sample_count": n,
    }

    with (args.out / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["index", "mae", "rmse", "epe", "max_epe", "time_ms"]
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
