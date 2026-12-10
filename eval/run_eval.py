"""Offline evaluation on a held-out synthetic set.

Trains the classifier on synthetic images (seed 42, as in production)
and evaluates on 50 fresh synthetic images per class generated with a
completely different seed range, so no evaluation image was seen in
training. Reports accuracy, per-class precision/recall/F1 and the
confusion matrix; writes ``eval/results.json``.

IMPORTANT: these numbers measure how well the classifier recognises
the *synthetic* lesion patterns it was designed around. They are NOT
real-world field accuracy — that requires a labelled dataset of real
leaf photos.

Run from the repository root::

    python eval/run_eval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from crop_disease_detector.classifier import train_on_synthetic  # noqa: E402
from crop_disease_detector.config import Settings  # noqa: E402
from crop_disease_detector.synthetic import CLASSES, generate_dataset  # noqa: E402

EVAL_SAMPLES_PER_CLASS = 50
EVAL_BASE_SEED = 9000  # disjoint from the training seed (42)


def main() -> None:
    classifier = train_on_synthetic(Settings())
    dataset = generate_dataset(
        samples_per_class=EVAL_SAMPLES_PER_CLASS, base_seed=EVAL_BASE_SEED
    )

    confusion = {true: {pred: 0 for pred in CLASSES} for true in CLASSES}
    correct = 0
    for image, true_class in dataset:
        predicted = classifier.predict_image(image).predicted_class
        confusion[true_class][predicted] += 1
        correct += predicted == true_class

    total = len(dataset)
    accuracy = correct / total
    per_class: dict[str, dict[str, float]] = {}
    for class_name in CLASSES:
        tp = confusion[class_name][class_name]
        fp = sum(confusion[other][class_name] for other in CLASSES
                 if other != class_name)
        fn = sum(confusion[class_name][other] for other in CLASSES
                 if other != class_name)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_class[class_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": EVAL_SAMPLES_PER_CLASS,
        }

    print(f"Held-out synthetic evaluation: {total} images "
          f"({EVAL_SAMPLES_PER_CLASS}/class, seed {EVAL_BASE_SEED})")
    print(f"Accuracy: {accuracy:.4f} ({correct}/{total})")
    for class_name in CLASSES:
        m = per_class[class_name]
        print(f"  {class_name:<12} precision={m['precision']:.4f} "
              f"recall={m['recall']:.4f} f1={m['f1']:.4f}")
    print("Confusion matrix (rows=true, cols=predicted):")
    print("             " + " ".join(f"{c:>12}" for c in CLASSES))
    for true_class in CLASSES:
        print(f"  {true_class:<11}" + " ".join(
            f"{confusion[true_class][pred]:>12}" for pred in CLASSES))
    print("Note: synthetic-data accuracy only — not real-world field accuracy.")

    results = {
        "dataset": "held-out synthetic (disjoint seed)",
        "eval_base_seed": EVAL_BASE_SEED,
        "samples_per_class": EVAL_SAMPLES_PER_CLASS,
        "total_images": total,
        "accuracy": round(accuracy, 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
    }
    out = Path(__file__).resolve().parent / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
