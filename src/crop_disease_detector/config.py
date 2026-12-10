"""Runtime configuration for the crop leaf disease detector.

Settings are read from environment variables (see ``.env.example``) with
sensible defaults, so the project runs out of the box with no setup and
no network access.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Settings:
    """Application settings.

    Attributes:
        random_seed: Seed for synthetic leaf-image generation and
            classifier training. Fixed by default so every run trains
            the identical model and results are reproducible.
        train_samples_per_class: Synthetic training images generated
            per class when the classifier is first trained in memory.
        image_size: Square working size (pixels) every image is
            resized to before feature extraction.
    """

    random_seed: int = 42
    train_samples_per_class: int = 60
    image_size: int = 128


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return settings from the environment, falling back to defaults."""
    return Settings(
        random_seed=_env_int("RANDOM_SEED", 42),
        train_samples_per_class=max(5, _env_int("TRAIN_SAMPLES_PER_CLASS", 60)),
        image_size=max(32, _env_int("IMAGE_SIZE", 128)),
    )
