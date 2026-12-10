"""Shared fixtures: one session-trained classifier, sample images."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from crop_disease_detector.api import app
from crop_disease_detector.classifier import get_classifier
from crop_disease_detector.synthetic import CLASSES, generate_leaf_image


@pytest.fixture(scope="session")
def classifier():
    """The production classifier (synthetic training, seed 42)."""
    return get_classifier()


@pytest.fixture(scope="session")
def sample_images() -> dict[str, object]:
    """One synthetic image per class, seed disjoint from training."""
    return {name: generate_leaf_image(name, seed=555) for name in CLASSES}


@pytest.fixture(scope="session")
def client() -> TestClient:
    return TestClient(app)
