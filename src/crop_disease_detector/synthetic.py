"""Procedural synthetic leaf images.

No labelled field dataset ships with this prototype, so training and
demo images are generated procedurally: a green leaf ellipse on a
desaturated soil-like background, with class-specific lesions painted
inside the leaf mask. Generation is fully deterministic for a given
``(class_name, seed)`` pair and needs no downloads.

Classes:
    healthy:   plain green leaf, no lesions.
    leaf_spot: many small brown circular spots (fungal/bacterial spot).
    yellowing: large yellow patches (nutrient deficiency / mosaic-like).
    blight:    a few large dark necrotic areas.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

CLASSES: tuple[str, ...] = ("healthy", "leaf_spot", "yellowing", "blight")

CLASS_INFO: dict[str, dict[str, str]] = {
    "healthy": {
        "display_name": "Healthy",
        "symptoms": "Uniform green leaf, no spots, yellowing or dead areas.",
        "action_en": (
            "Leaf looks healthy. Keep the normal watering and fertiliser "
            "schedule and keep scouting the field twice a week."
        ),
        "action_roman_urdu": (
            "Patta sehatmand lag raha hai. Pani aur khaad ka normal "
            "schedule rakhen aur haftay mein do dafa fasal check karte rahen."
        ),
    },
    "leaf_spot": {
        "display_name": "Leaf spot",
        "symptoms": "Many small brown spots scattered across the leaf.",
        "action_en": (
            "Possible leaf spot disease. Remove badly infected leaves, "
            "avoid wetting the foliage when watering, and show a sample "
            "to your local agriculture officer before spraying fungicide."
        ),
        "action_roman_urdu": (
            "Leaf spot bimari ho sakti hai. Zyada kharab pattay tor dein, "
            "pani dete waqt pattay geelay na karein, aur spray se pehle "
            "apne ilaqay ke agriculture officer ko namoona dikhayen."
        ),
    },
    "yellowing": {
        "display_name": "Yellowing",
        "symptoms": "Large yellow patches; leaf losing its green colour.",
        "action_en": (
            "Yellowing often means nitrogen or micronutrient deficiency, "
            "water stress, or a viral mosaic. Check soil moisture first, "
            "then get a soil test / agriculture officer's advice before "
            "adding fertiliser."
        ),
        "action_roman_urdu": (
            "Pattay peelay hona aksar nitrogen ki kami, pani ki kami/zyadti "
            "ya virus ki alamat hai. Pehle mitti ki nami check karein, "
            "phir khaad dalne se pehle soil test ya agriculture officer "
            "se mashwara lein."
        ),
    },
    "blight": {
        "display_name": "Blight",
        "symptoms": "Large dark, dead (necrotic) areas on the leaf.",
        "action_en": (
            "Possible blight — this can spread fast, especially in humid "
            "weather. Isolate/remove infected plants, do not work the "
            "field while leaves are wet, and contact an agriculture "
            "officer the same day."
        ),
        "action_roman_urdu": (
            "Blight ho sakta hai — yeh nami walay mausam mein tezi se "
            "phailta hai. Mutasira poday alag kar dein / nikaal dein, "
            "geelay patton mein kaam na karein, aur usi din agriculture "
            "officer se rabta karein."
        ),
    },
}

# Soil-like background: deliberately desaturated so colour-ratio features
# can tell it apart from saturated brown lesions.
_SOIL = np.array([98.0, 90.0, 80.0])
_LEAF_GREEN = np.array([58.0, 138.0, 58.0])
_SPOT_BROWN = np.array([142.0, 76.0, 32.0])
_YELLOW = np.array([205.0, 192.0, 66.0])
_BLIGHT_DARK = np.array([48.0, 38.0, 28.0])


def _circle_mask(shape: tuple[int, int], cy: float, cx: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r**2


def generate_leaf_image(
    class_name: str, seed: int = 42, size: int = 128
) -> Image.Image:
    """Generate one synthetic leaf image for ``class_name``.

    Deterministic: the same ``(class_name, seed, size)`` always yields
    byte-identical pixels.
    """
    if class_name not in CLASSES:
        raise ValueError(
            f"Unknown class {class_name!r}. Valid classes: {', '.join(CLASSES)}"
        )
    if size < 32:
        raise ValueError("size must be at least 32")

    rng = np.random.default_rng(seed)
    scale = size / 128.0

    # Background: soil colour + noise + slight vignette.
    img = np.tile(_SOIL, (size, size, 1)).astype(np.float64)
    img += rng.normal(0, 7, (size, size, 1))

    # Leaf ellipse with jittered centre/radii and a colour gradient.
    cy = size / 2 + rng.uniform(-6, 6) * scale
    cx = size / 2 + rng.uniform(-6, 6) * scale
    ry = rng.uniform(32, 40) * scale
    rx = rng.uniform(44, 54) * scale
    yy, xx = np.mgrid[0:size, 0:size]
    leaf_mask = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0

    green = _LEAF_GREEN + rng.uniform(-12, 12, 3)
    gradient = 1.0 + 0.10 * (xx - cx) / max(rx, 1.0)
    leaf = np.tile(green, (size, size, 1)) * gradient[:, :, None]
    leaf += rng.normal(0, 6, (size, size, 1))
    img[leaf_mask] = leaf[leaf_mask]

    # Central vein: slightly darker green horizontal band.
    vein = leaf_mask & (np.abs(yy - cy) <= max(1.0, 1.5 * scale))
    img[vein] *= 0.82

    def paint(colour: np.ndarray, count: int, r_lo: float, r_hi: float,
              alpha_lo: float, alpha_hi: float) -> None:
        for _ in range(count):
            # Sample a point inside the leaf ellipse.
            for _attempt in range(20):
                py = rng.uniform(cy - ry, cy + ry)
                px = rng.uniform(cx - rx, cx + rx)
                if ((py - cy) / ry) ** 2 + ((px - cx) / rx) ** 2 <= 0.85:
                    break
            r = rng.uniform(r_lo, r_hi) * scale
            alpha = rng.uniform(alpha_lo, alpha_hi)
            blob = _circle_mask((size, size), py, px, r) & leaf_mask
            jittered = colour + rng.uniform(-10, 10, 3)
            img[blob] = (1 - alpha) * img[blob] + alpha * jittered

    if class_name == "leaf_spot":
        paint(_SPOT_BROWN, int(rng.integers(16, 38)), 2.0, 5.0, 0.8, 1.0)
    elif class_name == "yellowing":
        paint(_YELLOW, int(rng.integers(5, 10)), 10.0, 20.0, 0.65, 0.95)
    elif class_name == "blight":
        paint(_BLIGHT_DARK, int(rng.integers(2, 6)), 9.0, 20.0, 0.85, 1.0)
    # healthy: no lesions.

    img += rng.normal(0, 3, (size, size, 1))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="RGB")


def generate_dataset(
    samples_per_class: int = 60, base_seed: int = 42, size: int = 128
) -> list[tuple[Image.Image, str]]:
    """Generate a balanced synthetic dataset, deterministic in ``base_seed``."""
    dataset: list[tuple[Image.Image, str]] = []
    for class_index, class_name in enumerate(CLASSES):
        for i in range(samples_per_class):
            seed = base_seed * 100_000 + class_index * 1_000 + i
            dataset.append((generate_leaf_image(class_name, seed=seed, size=size),
                            class_name))
    return dataset
