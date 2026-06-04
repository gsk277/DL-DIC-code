"""Run inference for trained U-Net-style DIC models and save displacement CSVs."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.correlation_unet import (  # noqa: E402
    CoarseToFineRefinedCorrelationUNet,
    CorrelationUNet,
    MultiScaleCorrelationUNet,
    RefinedMultiScaleCorrelationUNet,
)


class R3PairDataset(Dataset):
    def __init__(self, split_dir: Path, annotations: Path) -> None:
        self.split_dir = split_dir
        with annotations.open("r", encoding="utf-8") as f:
            self.rows = [row for row in csv.reader(f) if row]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        ref_name, def_name, u_name, v_name = self.rows[idx][:4]
        ref = self._load_gray(self.split_dir / "img" / ref_name)
        deformed = self._load_gray(self.split_dir / "img" / def_name)
        u = np.loadtxt(self.split_dir / "Displacement" / u_name, delimiter=",").astype(np.float32)
        v = np.loadtxt(self.split_dir / "Displacement" / v_name, delimiter=",").astype(np.float32)
        x = np.stack([ref, deformed], axis=0)
        y = np.stack([u, v], axis=0)
        stem = Path(u_name).stem.replace("u_", "")
        return torch.from_numpy(x), torch.from_numpy(y), stem

    @staticmethod
    def _load_gray(path: Path) -> np.ndarray:
        return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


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


def batch_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    diff = pred - target
    epe = torch.sqrt(torch.sum(diff * diff, dim=1) + 1e-12)
    return {
        "mae": float(torch.mean(torch.abs(diff)).item()),
        "rmse": float(torch.sqrt(torch.mean(diff * diff)).item()),
        "epe": float(torch.mean(epe).item()),
        "max_epe": float(torch.max(epe).item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--test-annotations", type=Path, required=True)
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
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--corr-radius", type=int, default=3)
    parser.add_argument("--coarse-scale", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pred_dir = args.out / "PredictedDisplacement"
    pred_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    dataset = R3PairDataset(args.test_dir, args.test_annotations)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(args.model, args.corr_radius, args.coarse_scale).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    rows = []
    totals = {"mae": 0.0, "rmse": 0.0, "epe": 0.0, "max_epe": 0.0, "time_ms": 0.0}
    count = 0
    with torch.no_grad():
        for x, y, stems in loader:
            x = x.to(device)
            y = y.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            pred = model(x)
            if isinstance(pred, (list, tuple)):
                pred = pred[-1]
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000.0 / x.size(0)

            item = batch_metrics(pred, y)
            item["time_ms"] = elapsed_ms
            batch = x.size(0)
            count += batch
            for key in totals:
                if key == "max_epe":
                    totals[key] = max(totals[key], item[key])
                else:
                    totals[key] += item[key] * batch

            pred_np = pred.detach().cpu().numpy()
            for i, stem in enumerate(stems):
                np.savetxt(pred_dir / f"pred_u_{stem}.csv", pred_np[i, 0], delimiter=",", fmt="%.6f")
                np.savetxt(pred_dir / f"pred_v_{stem}.csv", pred_np[i, 1], delimiter=",", fmt="%.6f")
                rows.append({"index": stem, **item})

    summary = {
        "mae": totals["mae"] / max(1, count),
        "rmse": totals["rmse"] / max(1, count),
        "epe": totals["epe"] / max(1, count),
        "max_epe": totals["max_epe"],
        "time_ms": totals["time_ms"] / max(1, count),
    }
    with (args.out / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["index", "mae", "rmse", "epe", "max_epe", "time_ms"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with (args.out / "summary_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    print(summary)


if __name__ == "__main__":
    main()
