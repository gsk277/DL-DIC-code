"""Lightweight correlation-guided U-Net for 2D DIC displacement prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def shift_2d(x: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Shift a BCHW tensor with zero padding, avoiding wraparound."""
    b, c, h, w = x.shape
    out = torch.zeros_like(x)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    if src_x1 > src_x0 and src_y1 > src_y0:
        out[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = x[:, :, src_y0:src_y1, src_x0:src_x1]
    return out


class LocalCorrelation(nn.Module):
    def __init__(self, radius: int = 3) -> None:
        super().__init__()
        self.radius = radius

    def forward(self, ref: torch.Tensor, deformed: torch.Tensor) -> torch.Tensor:
        ref_n = ref - F.avg_pool2d(ref, 5, stride=1, padding=2)
        def_n = deformed - F.avg_pool2d(deformed, 5, stride=1, padding=2)
        ref_n = ref_n / (torch.sqrt(F.avg_pool2d(ref_n * ref_n, 5, stride=1, padding=2) + 1e-6))
        def_n = def_n / (torch.sqrt(F.avg_pool2d(def_n * def_n, 5, stride=1, padding=2) + 1e-6))
        channels = []
        for dy in range(-self.radius, self.radius + 1):
            for dx in range(-self.radius, self.radius + 1):
                channels.append(ref_n * shift_2d(def_n, dx=dx, dy=dy))
        return torch.cat(channels, dim=1)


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


class CorrelationUNet(nn.Module):
    def __init__(self, radius: int = 3, base: int = 24) -> None:
        super().__init__()
        self.corr = LocalCorrelation(radius=radius)
        in_ch = 2 + (2 * radius + 1) ** 2
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.bottleneck = ConvBlock(base * 4, base * 8)
        self.dec3 = ConvBlock(base * 8 + base * 4, base * 4)
        self.dec2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.dec1 = ConvBlock(base * 2 + base, base)
        self.out = nn.Conv2d(base, 2, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ref = x[:, 0:1]
        deformed = x[:, 1:2]
        corr = self.corr(ref, deformed)
        x = torch.cat([ref, deformed, corr], dim=1)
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


class MultiScaleCorrelationUNet(nn.Module):
    def __init__(self, radius: int = 3, base: int = 24) -> None:
        super().__init__()
        self.corr = LocalCorrelation(radius=radius)
        corr_ch = (2 * radius + 1) ** 2
        in_ch = 2 + corr_ch * 3
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.bottleneck = ConvBlock(base * 4, base * 8)
        self.dec3 = ConvBlock(base * 8 + base * 4, base * 4)
        self.dec2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.dec1 = ConvBlock(base * 2 + base, base)
        self.out = nn.Sequential(
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, 2, 3, padding=1),
        )

    def _multiscale_corr(self, ref: torch.Tensor, deformed: torch.Tensor) -> torch.Tensor:
        h, w = ref.shape[-2:]
        corr_full = self.corr(ref, deformed)

        ref_half = F.avg_pool2d(ref, 2)
        def_half = F.avg_pool2d(deformed, 2)
        corr_half = self.corr(ref_half, def_half)
        corr_half = F.interpolate(corr_half, size=(h, w), mode="bilinear", align_corners=False)

        ref_quarter = F.avg_pool2d(ref, 4)
        def_quarter = F.avg_pool2d(deformed, 4)
        corr_quarter = self.corr(ref_quarter, def_quarter)
        corr_quarter = F.interpolate(corr_quarter, size=(h, w), mode="bilinear", align_corners=False)
        return torch.cat([corr_full, corr_half, corr_quarter], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ref = x[:, 0:1]
        deformed = x[:, 1:2]
        corr = self._multiscale_corr(ref, deformed)
        x = torch.cat([ref, deformed, corr], dim=1)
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


class ResidualRefiner(nn.Module):
    def __init__(self, base: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(4, base),
            ConvBlock(base, base),
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, 2, 3, padding=1),
        )

    def forward(self, ref: torch.Tensor, deformed: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([ref, deformed, flow], dim=1))


def warp_image(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Sample the deformed image at reference-grid coordinates plus flow."""
    b, _, h, w = image.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=image.device, dtype=image.dtype),
        torch.arange(w, device=image.device, dtype=image.dtype),
        indexing="ij",
    )
    grid_x = xx.unsqueeze(0).expand(b, -1, -1) + flow[:, 0]
    grid_y = yy.unsqueeze(0).expand(b, -1, -1) + flow[:, 1]
    grid_x = 2.0 * grid_x / max(1, w - 1) - 1.0
    grid_y = 2.0 * grid_y / max(1, h - 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)


class WarpedResidualRefiner(nn.Module):
    def __init__(self, base: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(5, base),
            ConvBlock(base, base),
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, 2, 3, padding=1),
        )

    def forward(self, ref: torch.Tensor, deformed: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        warped = warp_image(deformed, flow)
        return self.net(torch.cat([ref, deformed, warped, flow], dim=1))


class RefinedMultiScaleCorrelationUNet(nn.Module):
    def __init__(self, radius: int = 3, base: int = 24) -> None:
        super().__init__()
        self.initial = MultiScaleCorrelationUNet(radius=radius, base=base)
        self.refiner = ResidualRefiner(base=base)

    def forward(self, x: torch.Tensor, return_sequence: bool = False):
        ref = x[:, 0:1]
        deformed = x[:, 1:2]
        flow0 = self.initial(x)
        residual = self.refiner(ref, deformed, flow0)
        flow1 = flow0 + residual
        if return_sequence:
            return [flow0, flow1]
        return flow1


class CoarseToFineRefinedCorrelationUNet(nn.Module):
    def __init__(self, radius: int = 3, base: int = 24, coarse_scale: int = 4) -> None:
        super().__init__()
        self.coarse_scale = coarse_scale
        self.coarse = MultiScaleCorrelationUNet(radius=radius, base=base)
        self.refiner = WarpedResidualRefiner(base=base)

    def forward(self, x: torch.Tensor, return_sequence: bool = False):
        ref = x[:, 0:1]
        deformed = x[:, 1:2]
        coarse_x = F.avg_pool2d(x, self.coarse_scale)
        coarse_flow = self.coarse(coarse_x)
        flow0 = F.interpolate(coarse_flow, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        flow0 = flow0 * float(self.coarse_scale)
        residual = self.refiner(ref, deformed, flow0)
        flow1 = flow0 + residual
        if return_sequence:
            return [flow0, flow1]
        return flow1
