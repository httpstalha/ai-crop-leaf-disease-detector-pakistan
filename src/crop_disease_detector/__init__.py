"""AI crop leaf disease detector for Pakistani smallholder farmers.

Offline early-warning prototype: Pillow + NumPy colour/texture
features with a Gaussian naive Bayes classifier trained on
procedurally generated synthetic leaf images.
"""

from crop_disease_detector.classifier import (
    GaussianNBClassifier,
    Prediction,
    get_classifier,
    train_on_synthetic,
)
from crop_disease_detector.synthetic import CLASSES, generate_leaf_image

__version__ = "0.1.0"

__all__ = [
    "CLASSES",
    "GaussianNBClassifier",
    "Prediction",
    "generate_leaf_image",
    "get_classifier",
    "train_on_synthetic",
    "__version__",
]
