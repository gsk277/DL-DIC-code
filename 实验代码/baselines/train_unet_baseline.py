"""Train a compact U-Net baseline on an R3-format DIC dataset.

The model maps a two-channel image pair [reference, deformed] to a two-channel
displacement field [u, v]. It is intentionally small so it can run on modest GPUs.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from models.correlation_unet import (
        CoarseToFineRefinedCorrelationUNet,
        CorrelationUNet,
        MultiScaleCorrelationUNet,
        RefinedMultiScaleCorrelationUNet,
    )
except ImportError:
    CoarseToFineRefinedCorrelationUNet = None
    CorrelationUNet = None
    MultiScaleCorrelationUNet = None
    RefinedMultiScaleCorrelationUNet = None


class R3PairDataset(Dataset):
    def __init__(self, split_dir: Path, annotations: Path) -> None:
        self.split_dir = split_dir
        with annotations.open("r", encoding="utf-8") as f:
            self.rows = [row for row in csv.reader(f) if row]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ref_name, def_name, u_name, v_name = self.rows[idx][:4]
        ref = self._load_gray(self.split_dir / "img" / ref_name)
        deformed = self._load_gray(self.split_dir / "img" / def_name)
        u = np.loadtxt(self.split_dir / "Displacement" / u_name, delimiter=",").astype(np.float32)
        v = np.loadtxt(self.split_dir / "Displacement" / v_name, delimiter=",").astype(np.float32)
        x = np.stack([ref, deformed], axis=0)
        y = np.stack([u, v], axis=0)
        return torch.from_numpy(x), torch.from_numpy(y)

    @staticmethod
    def _load_gray(path: Path) -> np.ndarray:
        return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(max(1, out_ch // 8), out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(max(1, out_ch // 8), out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallUNet(nn.Module):
    def __init__(self, base: int = 24) -> None:
        super().__init__()
        self.enc1 = ConvBlock(2, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.bottleneck = ConvBlock(base * 4, base * 8)
        self.dec3 = ConvBlock(base * 8 + base * 4, base * 4)
        self.dec2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.dec1 = ConvBlock(base * 2 + base, base)
        self.out = nn.Conv2d(base, 2, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        b = self.bottleneck(F.avg_pool2d(e3, 2))
        d3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.out(d1)


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    diff = pred - target
    epe = torch.linalg.vector_norm(diff, dim=1)
    return {
        "mae": float(diff.abs().mean().item()),
        "rmse": float(torch.sqrt((diff * diff).mean()).item()),
        "epe": float(epe.mean().item()),
        "max_epe": float(epe.max().item()),
    }


def compute_strain_tensor(flow: torch.Tensor) -> torch.Tensor:
    u = flow[:, 0:1]
    v = flow[:, 1:2]
    du_dx = F.pad(u[:, :, :, 2:] - u[:, :, :, :-2], (1, 1, 0, 0)) * 0.5
    du_dy = F.pad(u[:, :, 2:, :] - u[:, :, :-2, :], (0, 0, 1, 1)) * 0.5
    dv_dx = F.pad(v[:, :, :, 2:] - v[:, :, :, :-2], (1, 1, 0, 0)) * 0.5
    dv_dy = F.pad(v[:, :, 2:, :] - v[:, :, :-2, :], (0, 0, 1, 1)) * 0.5
    return torch.cat([du_dx, dv_dy, du_dy + dv_dx], dim=1)


def displacement_strain_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    loss_fn: nn.Module,
    strain_weight: float,
) -> torch.Tensor:
    disp_loss = loss_fn(pred, target)
    if strain_weight <= 0:
        return disp_loss
    pred_strain = compute_strain_tensor(pred)
    target_strain = compute_strain_tensor(target)
    return disp_loss + strain_weight * loss_fn(pred_strain, target_strain)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    totals = {"mae": 0.0, "rmse": 0.0, "epe": 0.0, "max_epe": 0.0, "time_ms": 0.0}
    count = 0
    with torch.no_grad():
        for x, y in loader:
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
            elapsed_ms = (time.perf_counter() - start) * 1000.0 / max(1, x.size(0))
            item = compute_metrics(pred, y)
            item["time_ms"] = elapsed_ms
            batch = x.size(0)
            count += batch
            for key in totals:
                totals[key] += item[key] * batch
    return {key: value / max(1, count) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--test-annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--model",
        choices=[
            "unet",
            "correlation_unet",
            "multiscale_correlation_unet",
            "refined_multiscale_correlation_unet",
            "coarse_to_fine_refined_correlation_unet",
        ],
        default="unet",
    )
    parser.add_argument("--corr-radius", type=int, default=3)
    parser.add_argument("--coarse-scale", type=int, default=4)
    parser.add_argument("--strain-loss-weight", type=float, default=0.0)
    parser.add_argument("--sequence-loss", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    train_ds = R3PairDataset(args.train_dir, args.train_annotations)
    test_ds = R3PairDataset(args.test_dir, args.test_annotations)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    if args.model == "correlation_unet":
        if CorrelationUNet is None:
            raise ImportError("Could not import models.correlation_unet")
        model = CorrelationUNet(radius=args.corr_radius).to(device)
    elif args.model == "multiscale_correlation_unet":
        if MultiScaleCorrelationUNet is None:
            raise ImportError("Could not import models.correlation_unet")
        model = MultiScaleCorrelationUNet(radius=args.corr_radius).to(device)
    elif args.model == "refined_multiscale_correlation_unet":
        if RefinedMultiScaleCorrelationUNet is None:
            raise ImportError("Could not import models.correlation_unet")
        model = RefinedMultiScaleCorrelationUNet(radius=args.corr_radius).to(device)
    elif args.model == "coarse_to_fine_refined_correlation_unet":
        if CoarseToFineRefinedCorrelationUNet is None:
            raise ImportError("Could not import models.correlation_unet")
        model = CoarseToFineRefinedCorrelationUNet(
            radius=args.corr_radius,
            coarse_scale=args.coarse_scale,
        ).to(device)
    else:
        model = SmallUNet().to(device)
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    loss_fn = nn.L1Loss()

    log_rows = []
    best_epe = None
    best_row = None
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            if isinstance(pred, (list, tuple)):
                if args.sequence_loss:
                    loss = 0.3 * displacement_strain_loss(
                        pred[0],
                        y,
                        loss_fn,
                        args.strain_loss_weight,
                    ) + displacement_strain_loss(
                        pred[-1],
                        y,
                        loss_fn,
                        args.strain_loss_weight,
                    )
                else:
                    loss = displacement_strain_loss(pred[-1], y, loss_fn, args.strain_loss_weight)
            else:
                loss = displacement_strain_loss(pred, y, loss_fn, args.strain_loss_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * x.size(0)
            seen += x.size(0)
        eval_metrics = evaluate(model, test_loader, device)
        row = {"epoch": epoch + 1, "train_l1": running / max(1, seen), **eval_metrics}
        log_rows.append(row)
        if best_epe is None or row["epe"] < best_epe:
            best_epe = row["epe"]
            best_row = dict(row)
            torch.save(
                {"state_dict": model.state_dict(), "epochs": epoch + 1, "model": args.model, "best_row": best_row},
                args.out / f"{args.model}_best.pth",
            )
        print(row)

    torch.save({"state_dict": model.state_dict(), "epochs": args.epochs, "model": args.model}, args.out / f"{args.model}.pth")
    with (args.out / "training_log.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["epoch", "train_l1", "mae", "rmse", "epe", "max_epe", "time_ms"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)
    with (args.out / "summary_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["mae", "rmse", "epe", "max_epe", "time_ms"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({key: log_rows[-1][key] for key in fieldnames})
    if best_row is not None:
        with (args.out / "best_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
            fieldnames = ["epoch", "train_l1", "mae", "rmse", "epe", "max_epe", "time_ms"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(best_row)


if __name__ == "__main__":
    main()
