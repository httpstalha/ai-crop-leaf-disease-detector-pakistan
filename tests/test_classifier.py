"""Classifier: training, prediction, severity, recommendations."""

import numpy as np
import pytest

from crop_disease_detector.classifier import (
    GaussianNBClassifier,
    severity_from_lesion_ratio,
    train_on_synthetic,
)
from crop_disease_detector.config import Settings
from crop_disease_detector.features import feature_vector
from crop_disease_detector.synthetic import CLASSES, generate_leaf_image
from tests.profiles import held_out_images


@pytest.mark.parametrize("class_name", CLASSES)
def test_predicts_each_class(classifier, class_name):
    image = generate_leaf_image(class_name, seed=555)
    prediction = classifier.predict_image(image)
    assert prediction.predicted_class == class_name
    assert prediction.confidence > 0.5


def test_held_out_accuracy_is_high(classifier):
    images = held_out_images()
    correct = sum(
        classifier.predict_image(img).predicted_class == label
        for img, label in images
    )
    assert correct / len(images) >= 0.9


def test_scores_sum_to_one(classifier, sample_images):
    prediction = classifier.predict_image(sample_images["leaf_spot"])
    assert set(prediction.scores) == set(CLASSES)
    assert sum(prediction.scores.values()) == pytest.approx(1.0)
    assert prediction.confidence == max(prediction.scores.values())


def test_prediction_has_recommendations_both_languages(classifier, sample_images):
    for image in sample_images.values():
        prediction = classifier.predict_image(image)
        assert prediction.recommended_action_en
        assert prediction.recommended_action_roman_urdu
        assert prediction.display_name


def test_healthy_severity_is_none(classifier, sample_images):
    prediction = classifier.predict_image(sample_images["healthy"])
    assert prediction.severity == "none"
    assert prediction.lesion_ratio < 0.02


@pytest.mark.parametrize("ratio,expected", [
    (0.0, "none"), (0.05, "low"), (0.15, "moderate"), (0.5, "high"),
])
def test_severity_thresholds(ratio, expected):
    assert severity_from_lesion_ratio(ratio, "leaf_spot") == expected


def test_severity_healthy_always_none():
    assert severity_from_lesion_ratio(0.9, "healthy") == "none"


def test_untrained_classifier_raises():
    clf = GaussianNBClassifier()
    assert not clf.is_trained
    with pytest.raises(RuntimeError, match="not trained"):
        clf.predict_scores(np.zeros(12))


def test_fit_rejects_missing_class():
    clf = GaussianNBClassifier()
    X = np.random.default_rng(0).normal(size=(4, 12))
    with pytest.raises(ValueError, match="No training samples"):
        clf.fit(X, ["healthy"] * 4)


def test_training_is_deterministic():
    settings = Settings(train_samples_per_class=10)
    a = train_on_synthetic(settings)
    b = train_on_synthetic(settings)
    vector = feature_vector(generate_leaf_image("blight", seed=31))
    assert a.predict_scores(vector) == b.predict_scores(vector)


def test_small_training_set_still_learns():
    clf = train_on_synthetic(Settings(train_samples_per_class=8))
    assert clf.is_trained
    prediction = clf.predict_image(generate_leaf_image("yellowing", seed=555))
    assert prediction.predicted_class == "yellowing"
