"""Reusable synthetic-image profiles for tests."""

from __future__ import annotations

from PIL import Image

from crop_disease_detector.synthetic import CLASSES, generate_leaf_image

# Seeds far from both the training seed (42) and eval seed (9000).
HELD_OUT_SEEDS = (555, 777, 1234, 2026)


def held_out_images(seeds=HELD_OUT_SEEDS) -> list[tuple[Image.Image, str]]:
    """One image per (class, seed) pair from held-out seeds."""
    return [
        (generate_leaf_image(class_name, seed=seed), class_name)
        for class_name in CLASSES
        for seed in seeds
    ]
