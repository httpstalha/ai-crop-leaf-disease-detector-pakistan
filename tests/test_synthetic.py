"""Synthetic image generation: determinism, shape, class validation."""

import numpy as np
import pytest
from PIL import Image

from crop_disease_detector.synthetic import (
    CLASS_INFO,
    CLASSES,
    generate_dataset,
    generate_leaf_image,
)


@pytest.mark.parametrize("class_name", CLASSES)
def test_image_shape_and_mode(class_name):
    image = generate_leaf_image(class_name, seed=1)
    assert image.mode == "RGB"
    assert image.size == (128, 128)


@pytest.mark.parametrize("class_name", CLASSES)
def test_generation_is_deterministic(class_name):
    a = np.asarray(generate_leaf_image(class_name, seed=99))
    b = np.asarray(generate_leaf_image(class_name, seed=99))
    assert np.array_equal(a, b)


def test_different_seeds_differ():
    a = np.asarray(generate_leaf_image("leaf_spot", seed=1))
    b = np.asarray(generate_leaf_image("leaf_spot", seed=2))
    assert not np.array_equal(a, b)


def test_different_classes_differ():
    a = np.asarray(generate_leaf_image("healthy", seed=5))
    b = np.asarray(generate_leaf_image("blight", seed=5))
    assert not np.array_equal(a, b)


def test_unknown_class_raises():
    with pytest.raises(ValueError, match="Unknown class"):
        generate_leaf_image("rust", seed=1)


def test_too_small_size_raises():
    with pytest.raises(ValueError, match="at least 32"):
        generate_leaf_image("healthy", seed=1, size=16)


def test_custom_size():
    image = generate_leaf_image("yellowing", seed=3, size=64)
    assert image.size == (64, 64)


def test_dataset_is_balanced():
    dataset = generate_dataset(samples_per_class=3, base_seed=10)
    assert len(dataset) == 3 * len(CLASSES)
    labels = [label for _, label in dataset]
    for class_name in CLASSES:
        assert labels.count(class_name) == 3
    assert all(isinstance(img, Image.Image) for img, _ in dataset)


def test_class_info_complete():
    assert set(CLASS_INFO) == set(CLASSES)
    for info in CLASS_INFO.values():
        assert info["display_name"]
        assert info["symptoms"]
        assert info["action_en"]
        assert info["action_roman_urdu"]
