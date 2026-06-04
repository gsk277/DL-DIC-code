"""Build a small R3-DICnet-compatible synthetic speckle dataset.

Output layout:
  out_dir/
    Train/
      img/
      Displacement/
    Test/
      img/
      Displacement/
    Train_Annotations.csv
    Test_Annotations.csv

Each annotation row:
  ref_xxxxxx.png,def_xxxxxx.png,u_xxxxxx.csv,v_xxxxxx.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def make_boolean_speckle(
    size: int,
    rng: np.random.Generator,
    radius_range: tuple[float, float] = (2.0, 5.0),
    coverage: float = 0.45,
    blur_radius: float = 0.7,
) -> np.ndarray:
    """Generate a grayscale speckle image by a simple Boolean disk model."""
    img = Image.new("L", (size, size), color=245)
    draw = ImageDraw.Draw(img)
    avg_area = math.pi * ((radius_range[0] + radius_range[1]) * 0.5) ** 2
    count = max(1, int(size * size * coverage / avg_area))

    for _ in range(count):
        r = float(rng.uniform(*radius_range))
        x = float(rng.uniform(-r, size + r))
        y = float(rng.uniform(-r, size + r))
        gray = int(rng.integers(5, 55))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=gray)

    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return np.asarray(img, dtype=np.float32) / 255.0


def coordinate_grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    x0 = (x - (size - 1) / 2.0) / size
    y0 = (y - (size - 1) / 2.0) / size
    return x0, y0


def resize_grid(values: np.ndarray, size: int) -> np.ndarray:
    """Bilinearly upsample a coarse grid with only numpy."""
    gh, gw = values.shape
    xs_old = np.linspace(0.0, 1.0, gw)
    ys_old = np.linspace(0.0, 1.0, gh)
    xs_new = np.linspace(0.0, 1.0, size)
    ys_new = np.linspace(0.0, 1.0, size)
    tmp = np.empty((gh, size), dtype=np.float32)
    for i in range(gh):
        tmp[i] = np.interp(xs_new, xs_old, values[i])
    out = np.empty((size, size), dtype=np.float32)
    for j in range(size):
        out[:, j] = np.interp(ys_new, ys_old, tmp[:, j])
    return out


def make_displacement(
    size: int,
    max_disp: float,
    rng: np.random.Generator,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Create displacement fields u, v in pixels."""
    x, y = coordinate_grid(size)
    amp = float(rng.uniform(0.35, 1.0) * max_disp)

    if mode == "translation":
        u = np.full_like(x, rng.uniform(-amp, amp))
        v = np.full_like(y, rng.uniform(-amp, amp))
    elif mode == "rotation":
        theta = rng.uniform(-amp, amp) / max(size, 1)
        xc = x * size
        yc = y * size
        u = -theta * yc
        v = theta * xc
    elif mode == "stretch":
        ax = rng.uniform(-amp, amp) / max(size * 0.5, 1)
        ay = rng.uniform(-amp, amp) / max(size * 0.5, 1)
        u = ax * x * size
        v = ay * y * size
    elif mode == "shear":
        gx = rng.uniform(-amp, amp) / max(size * 0.5, 1)
        gy = rng.uniform(-amp, amp) / max(size * 0.5, 1)
        u = gx * y * size
        v = gy * x * size
    elif mode == "affine":
        a, b, c, d = rng.uniform(-amp, amp, size=4) / max(size * 0.5, 1)
        u = (a * x + b * y) * size
        v = (c * x + d * y) * size
    elif mode == "sinusoidal":
        period = rng.uniform(0.35, 0.9)
        phase = rng.uniform(0, 2 * math.pi)
        u = amp * np.sin(2 * math.pi * x / period + phase)
        v = amp * np.cos(2 * math.pi * y / period + phase)
    elif mode == "quadratic":
        a, b, c, d = rng.uniform(-amp, amp, size=4)
        u = a * x * x + b * x * y
        v = c * y * y + d * x * y
    elif mode == "local_gaussian":
        cx, cy = rng.uniform(-0.25, 0.25, size=2)
        sigma = rng.uniform(0.08, 0.22)
        g = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2))
        angle = rng.uniform(0, 2 * math.pi)
        u = amp * math.cos(angle) * g
        v = amp * math.sin(angle) * g
    elif mode == "random_grid":
        grid_size = int(rng.choice([4, 5, 7, 9]))
        cu = rng.uniform(-amp, amp, size=(grid_size, grid_size)).astype(np.float32)
        cv = rng.uniform(-amp, amp, size=(grid_size, grid_size)).astype(np.float32)
        u = resize_grid(cu, size)
        v = resize_grid(cv, size)
    else:
        raise ValueError(f"Unknown displacement mode: {mode}")

    mag = np.sqrt(u * u + v * v)
    peak = float(np.max(mag))
    if peak > max_disp and peak > 0:
        scale = max_disp / peak
        u = u * scale
        v = v * scale
    return u.astype(np.float32), v.astype(np.float32)


def bilinear_sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = image.shape
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    valid = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y1, 0, h - 1)

    Ia = image[y0c, x0c]
    Ib = image[y1c, x0c]
    Ic = image[y0c, x1c]
    Id = image[y1c, x1c]

    wa = (x1 - x) * (y1 - y)
    wb = (x1 - x) * (y - y0)
    wc = (x - x0) * (y1 - y)
    wd = (x - x0) * (y - y0)
    out = wa * Ia + wb * Ib + wc * Ic + wd * Id
    out[~valid] = 1.0
    return out.astype(np.float32)


def warp_reference(reference: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = reference.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Approximate inverse warping: pixel in deformed image samples from reference.
    return bilinear_sample(reference, xx - u, yy - v)


def add_image_perturbations(
    image: np.ndarray,
    rng: np.random.Generator,
    noise_sigma: float,
    brightness: float,
    contrast: float,
) -> np.ndarray:
    out = image * contrast + brightness
    if noise_sigma > 0:
        out = out + rng.normal(0.0, noise_sigma, image.shape).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def save_png(path: Path, image: np.ndarray) -> None:
    arr = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def save_csv(path: Path, array: np.ndarray) -> None:
    np.savetxt(path, array, delimiter=",", fmt="%.6f")


def build_split(
    split_dir: Path,
    annotations_path: Path,
    count: int,
    size: int,
    max_disp: float,
    seed: int,
    noise_sigma: float,
    speckle_radius_min: float,
    speckle_radius_max: float,
    brightness_span: float,
    contrast_span: float,
) -> None:
    rng = np.random.default_rng(seed)
    img_dir = split_dir / "img"
    disp_dir = split_dir / "Displacement"
    img_dir.mkdir(parents=True, exist_ok=True)
    disp_dir.mkdir(parents=True, exist_ok=True)

    modes = [
        "translation",
        "rotation",
        "stretch",
        "shear",
        "affine",
        "sinusoidal",
        "quadratic",
        "local_gaussian",
        "random_grid",
    ]

    with annotations_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for i in range(count):
            mode = modes[i % len(modes)]
            ref = make_boolean_speckle(size, rng, radius_range=(speckle_radius_min, speckle_radius_max))
            u, v = make_displacement(size, max_disp, rng, mode)
            deformed = warp_reference(ref, u, v)
            deformed = add_image_perturbations(
                deformed,
                rng,
                noise_sigma=noise_sigma,
                brightness=float(rng.uniform(-brightness_span, brightness_span)),
                contrast=float(rng.uniform(1.0 - contrast_span, 1.0 + contrast_span)),
            )

            stem = f"{i:06d}"
            ref_name = f"ref_{stem}.png"
            def_name = f"def_{stem}.png"
            u_name = f"u_{stem}.csv"
            v_name = f"v_{stem}.csv"
            save_png(img_dir / ref_name, ref)
            save_png(img_dir / def_name, deformed)
            save_csv(disp_dir / u_name, u)
            save_csv(disp_dir / v_name, v)
            writer.writerow([ref_name, def_name, u_name, v_name])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--max-disp", type=float, default=10.0)
    parser.add_argument("--train-count", type=int, default=100)
    parser.add_argument("--test-count", type=int, default=30)
    parser.add_argument("--noise-sigma", type=float, default=0.01)
    parser.add_argument("--speckle-radius-min", type=float, default=2.0)
    parser.add_argument("--speckle-radius-max", type=float, default=5.0)
    parser.add_argument("--brightness-span", type=float, default=0.03)
    parser.add_argument("--contrast-span", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260527)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    build_split(
        args.out / "Train",
        args.out / "Train_Annotations.csv",
        args.train_count,
        args.size,
        args.max_disp,
        args.seed,
        args.noise_sigma,
        args.speckle_radius_min,
        args.speckle_radius_max,
        args.brightness_span,
        args.contrast_span,
    )
    build_split(
        args.out / "Test",
        args.out / "Test_Annotations.csv",
        args.test_count,
        args.size,
        args.max_disp,
        args.seed + 1,
        args.noise_sigma,
        args.speckle_radius_min,
        args.speckle_radius_max,
        args.brightness_span,
        args.contrast_span,
    )
    print(f"Dataset written to: {args.out}")


if __name__ == "__main__":
    main()
