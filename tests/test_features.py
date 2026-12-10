"""Feature extraction: HSV math, colour ratios, spot counting."""

import numpy as np
import pytest
from PIL import Image

from crop_disease_detector.features import (
    FEATURE_NAMES,
    colour_masks,
    count_spots,
    extract_features,
    feature_vector,
    rgb_to_hsv,
)


def _solid(colour, size=64):
    return Image.new("RGB", (size, size), colour)


def test_hsv_pure_green():
    hue, sat, val = rgb_to_hsv(np.array([[[0, 255, 0]]], dtype=np.float64))
    assert hue[0, 0] == pytest.approx(120.0)
    assert sat[0, 0] == pytest.approx(1.0)
    assert val[0, 0] == pytest.approx(1.0)


def test_hsv_pure_red_and_blue():
    hue, _, _ = rgb_to_hsv(np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.float64))
    assert hue[0, 0] == pytest.approx(0.0)
    assert hue[0, 1] == pytest.approx(240.0)


def test_hsv_grey_has_zero_saturation():
    _, sat, val = rgb_to_hsv(np.array([[[128, 128, 128]]], dtype=np.float64))
    assert sat[0, 0] == pytest.approx(0.0)
    assert val[0, 0] == pytest.approx(128 / 255)


def test_feature_dict_has_all_names(sample_images):
    feats = extract_features(sample_images["healthy"])
    assert tuple(feats.keys()) == FEATURE_NAMES
    assert all(isinstance(v, float) for v in feats.values())


def test_feature_vector_length_and_finite(sample_images):
    vector = feature_vector(sample_images["blight"])
    assert vector.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(vector))


def test_healthy_leaf_is_mostly_green(sample_images):
    feats = extract_features(sample_images["healthy"])
    assert feats["green_ratio"] > 0.25
    assert feats["lesion_ratio"] < 0.02
    assert feats["yellow_ratio"] == 0.0
    assert feats["brown_ratio"] == 0.0


def test_leaf_spot_has_brown_and_many_spots(sample_images):
    feats = extract_features(sample_images["leaf_spot"])
    assert feats["brown_ratio"] > 0.02
    assert feats["spot_count_norm"] > 0.1
    assert feats["lesion_ratio"] > 0.05


def test_yellowing_has_high_yellow_ratio(sample_images):
    feats = extract_features(sample_images["yellowing"])
    assert feats["yellow_ratio"] > 0.08
    assert feats["lesion_ratio"] > 0.2


def test_blight_has_dark_areas(sample_images):
    feats = extract_features(sample_images["blight"])
    assert feats["dark_ratio"] > 0.03
    assert feats["lesion_ratio"] > 0.15


def test_solid_green_image_features():
    feats = extract_features(_solid((40, 160, 40)))
    assert feats["green_ratio"] == pytest.approx(1.0)
    assert feats["lesion_ratio"] == 0.0
    assert feats["green_dominance"] > 0


def test_solid_yellow_image_features():
    feats = extract_features(_solid((210, 195, 60)))
    assert feats["yellow_ratio"] == pytest.approx(1.0)


def test_count_spots_empty_mask():
    assert count_spots(np.zeros((64, 64), dtype=bool)) == 0


def test_count_spots_separate_blobs():
    mask = np.zeros((64, 64), dtype=bool)
    mask[4:10, 4:10] = True
    mask[30:38, 30:38] = True
    mask[50:54, 8:12] = True
    assert count_spots(mask) == 3


def test_count_spots_connected_blob_counts_once():
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:30, 10:30] = True
    assert count_spots(mask) == 1


def test_colour_masks_are_boolean():
    hue, sat, val = rgb_to_hsv(np.full((8, 8, 3), 100, dtype=np.float64))
    masks = colour_masks(hue, sat, val)
    assert set(masks) == {"green", "yellow", "brown", "dark"}
    assert all(m.dtype == bool for m in masks.values())


def test_ratios_within_unit_interval(sample_images):
    for image in sample_images.values():
        feats = extract_features(image)
        for name in ("green_ratio", "yellow_ratio", "brown_ratio",
                     "dark_ratio", "lesion_ratio", "leaf_coverage",
                     "lesion_cell_ratio", "edge_density"):
            assert 0.0 <= feats[name] <= 1.0, name
