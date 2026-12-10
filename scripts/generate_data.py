"""Generate the committed sample images + manifest under ``data/``.

Writes 3 synthetic PNGs per class (128x128, small) into
``data/samples/`` and a ``data/sample_manifest.csv`` describing them.

Run from the repository root::

    python scripts/generate_data.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from crop_disease_detector.synthetic import CLASSES, generate_leaf_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "data" / "samples"
MANIFEST = ROOT / "data" / "sample_manifest.csv"
SAMPLES_PER_CLASS = 3
BASE_SEED = 123


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for class_name in CLASSES:
        for i in range(SAMPLES_PER_CLASS):
            seed = BASE_SEED + i
            image = generate_leaf_image(class_name, seed=seed)
            filename = f"{class_name}_{i + 1}.png"
            image.save(SAMPLES_DIR / filename)
            rows.append({
                "filename": f"samples/{filename}",
                "class_name": class_name,
                "seed": seed,
                "width": image.width,
                "height": image.height,
                "source": "synthetic (procedurally generated)",
            })
            print(f"Wrote data/samples/{filename}")
    with MANIFEST.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {MANIFEST.relative_to(ROOT)} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
