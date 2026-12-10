"""Colour/texture feature extraction with Pillow + NumPy only.

No OpenCV, no deep-learning framework: an image is converted to HSV
with plain NumPy math, pixels are bucketed by hue/saturation/value
(green / yellow / brown / dark), and a few texture statistics are
added. The resulting fixed-length vector is what the classifier sees.

For best results the leaf should fill most of the photo frame, as in
the synthetic training images.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

FEATURE_NAMES: tuple[str, ...] = (
    "green_ratio",
    "yellow_ratio",
    "brown_ratio",
    "dark_ratio",
    "lesion_ratio",
    "leaf_coverage",
    "mean_saturation",
    "mean_value",
    "spot_count_norm",
    "lesion_cell_ratio",
    "edge_density",
    "green_dominance",
)


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert an HxWx3 uint8/float RGB array to (hue_deg, sat, value).

    Hue is in degrees [0, 360); saturation and value are in [0, 1].
    Pure NumPy — no colorsys loop over pixels.
    """
    arr = rgb.astype(np.float64) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    maxc = arr.max(axis=2)
    minc = arr.min(axis=2)
    delta = maxc - minc

    hue = np.zeros_like(maxc)
    nonzero = delta > 1e-9
    # Which channel is the maximum decides the hue sector.
    r_max = nonzero & (maxc == r)
    g_max = nonzero & (maxc == g) & ~r_max
    b_max = nonzero & ~r_max & ~g_max
    hue[r_max] = (60.0 * ((g - b)[r_max] / delta[r_max])) % 360.0
    hue[g_max] = 60.0 * ((b - r)[g_max] / delta[g_max]) + 120.0
    hue[b_max] = 60.0 * ((r - g)[b_max] / delta[b_max]) + 240.0

    saturation = np.where(maxc > 1e-9, delta / np.maximum(maxc, 1e-9), 0.0)
    return hue, saturation, maxc


def colour_masks(
    hue: np.ndarray, saturation: np.ndarray, value: np.ndarray
) -> dict[str, np.ndarray]:
    """Bucket pixels into green / yellow / brown / dark masks."""
    green = (hue >= 70) & (hue <= 175) & (saturation > 0.22) & (value > 0.12)
    yellow = (hue >= 35) & (hue < 70) & (saturation > 0.28) & (value > 0.30)
    brown = (hue >= 8) & (hue < 38) & (saturation > 0.35) & (value >= 0.12) & (value < 0.80)
    dark = value < 0.22
    return {"green": green, "yellow": yellow, "brown": brown, "dark": dark}


def count_spots(mask: np.ndarray, downsample: int = 2, min_size: int = 2) -> int:
    """Count connected components (lesion spots) in a boolean mask.

    The mask is downsampled first (max-pooling) so the pure-Python
    flood fill stays fast; components smaller than ``min_size``
    downsampled pixels are treated as noise.
    """
    if downsample > 1:
        h = mask.shape[0] // downsample * downsample
        w = mask.shape[1] // downsample * downsample
        small = mask[:h, :w].reshape(
            h // downsample, downsample, w // downsample, downsample
        ).any(axis=(1, 3))
    else:
        small = mask
    visited = np.zeros(small.shape, dtype=bool)
    spots = 0
    rows, cols = small.shape
    for y in range(rows):
        for x in range(cols):
            if not small[y, x] or visited[y, x]:
                continue
            # Flood fill this component.
            stack = [(y, x)]
            visited[y, x] = True
            size = 0
            while stack:
                cy, cx = stack.pop()
                size += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if (0 <= ny < rows and 0 <= nx < cols
                            and small[ny, nx] and not visited[ny, nx]):
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            if size >= min_size:
                spots += 1
    return spots


def extract_features(image: Image.Image, size: int = 128) -> dict[str, float]:
    """Extract the named feature dict for one leaf image."""
    rgb_img = image.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(rgb_img).astype(np.float64)
    hue, saturation, value = rgb_to_hsv(arr)
    masks = colour_masks(hue, saturation, value)
    total = float(size * size)

    green_ratio = float(masks["green"].mean())
    yellow_ratio = float(masks["yellow"].mean())
    brown_ratio = float(masks["brown"].mean())
    dark_ratio = float(masks["dark"].mean())
    lesion_mask = masks["yellow"] | masks["brown"] | masks["dark"]
    leaf_mask = masks["green"] | lesion_mask
    leaf_coverage = float(leaf_mask.mean())
    lesion_ratio = float(lesion_mask.sum() / max(leaf_mask.sum(), 1))

    # Grid analysis: fraction of 16x16 cells containing lesion pixels.
    cell = size // 16
    grid = lesion_mask.reshape(16, cell, 16, cell).any(axis=(1, 3))
    lesion_cell_ratio = float(grid.mean())

    spots = count_spots(masks["brown"] | masks["dark"])
    spot_count_norm = min(spots / 40.0, 1.5)

    # Edge density: share of pixels with a strong brightness gradient.
    grey = arr.mean(axis=2)
    grad_y = np.abs(np.diff(grey, axis=0, prepend=grey[:1, :]))
    grad_x = np.abs(np.diff(grey, axis=1, prepend=grey[:, :1]))
    edge_density = float(((grad_x + grad_y) > 35).mean())

    green_dominance = float(
        (arr[:, :, 1] - (arr[:, :, 0] + arr[:, :, 2]) / 2.0).mean() / 255.0
    )

    return {
        "green_ratio": green_ratio,
        "yellow_ratio": yellow_ratio,
        "brown_ratio": brown_ratio,
        "dark_ratio": dark_ratio,
        "lesion_ratio": lesion_ratio,
        "leaf_coverage": leaf_coverage,
        "mean_saturation": float(saturation.mean()),
        "mean_value": float(value.mean()),
        "spot_count_norm": float(spot_count_norm),
        "lesion_cell_ratio": lesion_cell_ratio,
        "edge_density": edge_density,
        "green_dominance": green_dominance,
    }


def feature_vector(image: Image.Image, size: int = 128) -> np.ndarray:
    """Extract features as a float vector in ``FEATURE_NAMES`` order."""
    feats = extract_features(image, size=size)
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float64)
