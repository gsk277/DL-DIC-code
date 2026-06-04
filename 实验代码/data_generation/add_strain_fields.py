"""Compute small-strain fields from R3-format displacement CSV files.

The script adds:
  split_dir/Strain/exx_xxxxxx.csv
  split_dir/Strain/eyy_xxxxxx.csv
  split_dir/Strain/gxy_xxxxxx.csv

It keeps the original R3-DICnet annotation format unchanged.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def compute_strain(u: np.ndarray, v: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    du_dy, du_dx = np.gradient(u, spacing, spacing)
    dv_dy, dv_dx = np.gradient(v, spacing, spacing)
    exx = du_dx
    eyy = dv_dy
    gxy = du_dy + dv_dx
    return exx.astype(np.float32), eyy.astype(np.float32), gxy.astype(np.float32)


def add_strain(split_dir: Path, annotations: Path, spacing: float) -> None:
    strain_dir = split_dir / "Strain"
    strain_dir.mkdir(parents=True, exist_ok=True)

    with annotations.open("r", encoding="utf-8") as f:
        rows = [row for row in csv.reader(f) if row]

    for row in rows:
        _, _, u_name, v_name = row[:4]
        stem = Path(u_name).stem.replace("u_", "")
        u = np.loadtxt(split_dir / "Displacement" / u_name, delimiter=",").astype(np.float32)
        v = np.loadtxt(split_dir / "Displacement" / v_name, delimiter=",").astype(np.float32)
        exx, eyy, gxy = compute_strain(u, v, spacing)
        np.savetxt(strain_dir / f"exx_{stem}.csv", exx, delimiter=",", fmt="%.8f")
        np.savetxt(strain_dir / f"eyy_{stem}.csv", eyy, delimiter=",", fmt="%.8f")
        np.savetxt(strain_dir / f"gxy_{stem}.csv", gxy, delimiter=",", fmt="%.8f")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--spacing", type=float, default=1.0)
    args = parser.parse_args()
    add_strain(args.split_dir, args.annotations, args.spacing)
    print(f"Strain fields written to: {args.split_dir / 'Strain'}")


if __name__ == "__main__":
    main()
