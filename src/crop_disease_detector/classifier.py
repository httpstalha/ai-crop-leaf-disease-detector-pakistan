"""Gaussian naive Bayes classifier in pure NumPy.

Trained at first use on procedurally generated synthetic leaf images
(fixed seed, fully offline, deterministic). This is an early-warning
prototype: a production version would train the same feature pipeline
— or a CNN — on a labelled field dataset (PlantVillage-style photos
of real Pakistani cotton/wheat/tomato/potato leaves).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image

from crop_disease_detector.config import Settings, get_settings
from crop_disease_detector.features import extract_features, feature_vector
from crop_disease_detector.synthetic import CLASS_INFO, CLASSES, generate_dataset


@dataclass
class Prediction:
    """One classification result."""

    predicted_class: str
    display_name: str
    confidence: float
    scores: dict[str, float]
    severity: str
    lesion_ratio: float
    recommended_action_en: str
    recommended_action_roman_urdu: str
    features: dict[str, float] = field(default_factory=dict)


def severity_from_lesion_ratio(lesion_ratio: float, predicted_class: str) -> str:
    """Map lesion coverage of the leaf to a severity label."""
    if predicted_class == "healthy" or lesion_ratio < 0.02:
        return "none"
    if lesion_ratio < 0.08:
        return "low"
    if lesion_ratio < 0.20:
        return "moderate"
    return "high"


class GaussianNBClassifier:
    """Gaussian naive Bayes over the colour/texture feature vector."""

    def __init__(self, classes: tuple[str, ...] = CLASSES) -> None:
        self.classes = classes
        self._means: np.ndarray | None = None
        self._vars: np.ndarray | None = None
        self._priors: np.ndarray | None = None

    @property
    def is_trained(self) -> bool:
        return self._means is not None

    def fit(self, X: np.ndarray, y: list[str]) -> "GaussianNBClassifier":
        X = np.asarray(X, dtype=np.float64)
        means, variances, priors = [], [], []
        for class_name in self.classes:
            rows = X[[i for i, label in enumerate(y) if label == class_name]]
            if len(rows) == 0:
                raise ValueError(f"No training samples for class {class_name!r}")
            means.append(rows.mean(axis=0))
            # Variance smoothing keeps the Gaussian well-defined.
            variances.append(rows.var(axis=0) + 1e-4)
            priors.append(len(rows) / len(y))
        self._means = np.array(means)
        self._vars = np.array(variances)
        self._priors = np.array(priors)
        return self

    def predict_scores(self, vector: np.ndarray) -> dict[str, float]:
        """Return per-class posterior probabilities (sum to 1)."""
        if not self.is_trained:
            raise RuntimeError("Classifier is not trained yet; call fit() first.")
        vector = np.asarray(vector, dtype=np.float64)
        log_post = (
            np.log(self._priors)
            - 0.5 * np.sum(np.log(2 * np.pi * self._vars), axis=1)
            - 0.5 * np.sum((vector - self._means) ** 2 / self._vars, axis=1)
        )
        log_post -= log_post.max()
        probs = np.exp(log_post)
        probs /= probs.sum()
        return {name: float(p) for name, p in zip(self.classes, probs)}

    def predict_image(self, image: Image.Image, size: int = 128) -> Prediction:
        feats = extract_features(image, size=size)
        vector = feature_vector(image, size=size)
        scores = self.predict_scores(vector)
        predicted = max(scores, key=scores.get)
        info = CLASS_INFO[predicted]
        return Prediction(
            predicted_class=predicted,
            display_name=info["display_name"],
            confidence=scores[predicted],
            scores=scores,
            severity=severity_from_lesion_ratio(feats["lesion_ratio"], predicted),
            lesion_ratio=feats["lesion_ratio"],
            recommended_action_en=info["action_en"],
            recommended_action_roman_urdu=info["action_roman_urdu"],
            features=feats,
        )


def train_on_synthetic(settings: Settings | None = None) -> GaussianNBClassifier:
    """Train a fresh classifier on synthetic images (deterministic)."""
    settings = settings or get_settings()
    dataset = generate_dataset(
        samples_per_class=settings.train_samples_per_class,
        base_seed=settings.random_seed,
        size=settings.image_size,
    )
    X = np.array([feature_vector(img, size=settings.image_size)
                  for img, _ in dataset])
    y = [label for _, label in dataset]
    return GaussianNBClassifier().fit(X, y)


@lru_cache(maxsize=1)
def get_classifier() -> GaussianNBClassifier:
    """Process-wide classifier singleton, trained on first use."""
    return train_on_synthetic()
