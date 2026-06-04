"""Unified pure-inference runtime evaluation for DIC models."""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.correlation_unet import CoarseToFineRefinedCorrelationUNet  # noqa: E402


def load_gray(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr[None, None])


def read_rows(path: Path, limit: int) -> list[list[str]]:
    with path.open("r", encoding="utf-8") as f:
        rows = [row for row in csv.reader(f) if row]
    if limit > 0:
        rows = rows[:limit]
    return rows


def build_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    if args.model == "r3dicnet":
        sys.path.insert(0, str(args.r3_repo))
        from model.R3Dicnet import DIC  # noqa: PLC0415

        model = DIC(max_disp=4)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        state = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(state, strict=False)
        return model.to(device).eval()

    model = CoarseToFineRefinedCorrelationUNet(
        radius=args.corr_radius,
        coarse_scale=args.coarse_scale,
    )
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def infer_once(model: torch.nn.Module, args: argparse.Namespace, ref: torch.Tensor, deformed: torch.Tensor) -> torch.Tensor:
    if args.model == "r3dicnet":
        out = model(ref, deformed, 8)
        return out[-1] if isinstance(out, (list, tuple)) else out
    x = torch.cat([ref, deformed], dim=1)
    out = model(x)
    return out[-1] if isinstance(out, (list, tuple)) else out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["r3dicnet", "ctf"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--r3-repo", type=Path, default=Path("开源代码/R3-DICnet"))
    parser.add_argument("--corr-radius", type=int, default=3)
    parser.add_argument("--coarse-scale", type=int, default=4)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = build_model(args, device)
    rows = read_rows(args.annotations, args.limit)

    samples = []
    for row in rows:
        ref_name, def_name = row[:2]
        ref = load_gray(args.test_dir / "img" / ref_name).to(device)
        deformed = load_gray(args.test_dir / "img" / def_name).to(device)
        samples.append((ref, deformed))

    with torch.no_grad():
        for i in range(min(args.warmup, len(samples))):
            infer_once(model, args, samples[i][0], samples[i][1])
        if device.type == "cuda":
            torch.cuda.synchronize()

        times = []
        for ref, deformed in samples:
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            infer_once(model, args, ref, deformed)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000.0)

    summary = {
        "model": args.model,
        "sample_count": len(times),
        "mean_ms": statistics.fmean(times),
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "std_ms": statistics.pstdev(times) if len(times) > 1 else 0.0,
    }

    with (args.out / "runtime_per_sample.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "time_ms"])
        writer.writeheader()
        writer.writerows({"index": i, "time_ms": t} for i, t in enumerate(times))

    with (args.out / "runtime_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print(summary)


if __name__ == "__main__":
    main()
