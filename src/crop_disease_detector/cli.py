"""Command-line interface.

Examples:
    crop-disease-detector classes
    crop-disease-detector demo --class leaf_spot --seed 7 --save leaf.png
    crop-disease-detector predict leaf.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from crop_disease_detector.classifier import Prediction, get_classifier
from crop_disease_detector.config import get_settings
from crop_disease_detector.synthetic import CLASS_INFO, CLASSES, generate_leaf_image


def _print_prediction(prediction: Prediction, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps({
            "predicted_class": prediction.predicted_class,
            "display_name": prediction.display_name,
            "confidence": round(prediction.confidence, 4),
            "scores": {k: round(v, 4) for k, v in prediction.scores.items()},
            "severity": prediction.severity,
            "lesion_ratio": round(prediction.lesion_ratio, 4),
            "recommended_action_en": prediction.recommended_action_en,
            "recommended_action_roman_urdu":
                prediction.recommended_action_roman_urdu,
        }, indent=2))
        return
    print(f"Prediction : {prediction.display_name} ({prediction.predicted_class})")
    print(f"Confidence : {prediction.confidence:.1%}")
    print(f"Severity   : {prediction.severity} "
          f"(lesion coverage {prediction.lesion_ratio:.1%} of leaf)")
    print("Scores     : " + ", ".join(
        f"{name}={score:.3f}" for name, score in prediction.scores.items()))
    print(f"Action     : {prediction.recommended_action_en}")
    print(f"Roman Urdu : {prediction.recommended_action_roman_urdu}")
    print("Note: prototype trained on synthetic images — early warning "
          "only, not a substitute for an agriculture expert.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crop-disease-detector",
        description="Offline crop leaf disease early-warning prototype "
                    "for Pakistani smallholder farmers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("classes", help="List detectable classes and actions")

    demo = sub.add_parser("demo", help="Predict on a synthetic sample leaf")
    demo.add_argument("--class", dest="class_name", default="leaf_spot",
                      choices=list(CLASSES), help="Synthetic class to generate")
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--save", type=Path, default=None,
                      help="Also save the generated sample image to this path")
    demo.add_argument("--json", action="store_true", help="Print JSON output")

    predict = sub.add_parser("predict", help="Predict on a leaf photo file")
    predict.add_argument("image", type=Path, help="Path to a JPEG/PNG leaf photo")
    predict.add_argument("--json", action="store_true", help="Print JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()

    if args.command == "classes":
        for name in CLASSES:
            info = CLASS_INFO[name]
            print(f"{name} — {info['display_name']}")
            print(f"  Symptoms: {info['symptoms']}")
            print(f"  Action  : {info['action_en']}")
        return 0

    if args.command == "demo":
        image = generate_leaf_image(args.class_name, seed=args.seed,
                                    size=settings.image_size)
        if args.save is not None:
            image.save(args.save)
            print(f"Saved synthetic {args.class_name} sample to {args.save}")
        print(f"True class : {args.class_name} (synthetic demo image)")
        prediction = get_classifier().predict_image(image, size=settings.image_size)
        _print_prediction(prediction, as_json=args.json)
        return 0

    if args.command == "predict":
        if not args.image.is_file():
            print(f"Error: image file not found: {args.image}", file=sys.stderr)
            return 2
        try:
            image = Image.open(args.image)
            image.load()
        except OSError as exc:
            print(f"Error: could not open image {args.image}: {exc}",
                  file=sys.stderr)
            return 2
        prediction = get_classifier().predict_image(image, size=settings.image_size)
        _print_prediction(prediction, as_json=args.json)
        return 0

    return 1  # pragma: no cover - argparse enforces valid commands


if __name__ == "__main__":
    raise SystemExit(main())
