# 🌿 AI Crop Leaf Disease Detector — Pakistan

[![CI](https://github.com/httpstalha/ai-crop-leaf-disease-detector-pakistan/actions/workflows/ci.yml/badge.svg)](https://github.com/httpstalha/ai-crop-leaf-disease-detector-pakistan/actions/workflows/ci.yml)

An **offline early-warning prototype** that looks at a crop leaf photo and flags likely disease — healthy, leaf spot, yellowing, or blight — with a severity estimate and a recommended next step in English and Roman Urdu. Built for Pakistani smallholder farmers growing cotton, wheat, tomato and potato, where leaf diseases are often spotted too late and a whole season's yield is lost.

> ⚠️ **Honesty first:** this is a demo / early-warning prototype trained on **procedurally generated synthetic leaf images**, not on real field photos. It is **not a substitute for an agriculture expert**, and the evaluation numbers below measure recognition of the synthetic patterns only — they are **not real-world accuracy**. A production version would train on a labelled field dataset (PlantVillage-style photos of real Pakistani crop leaves, collected with agriculture officers) and be validated in the field before any farmer relies on it.

## Table of contents

- [The problem](#the-problem)
- [Features](#features)
- [How it works](#how-it-works)
- [Classes and recommended actions](#classes-and-recommended-actions)
- [Quickstart](#quickstart)
- [API](#api)
- [Evaluation](#evaluation)
- [Project structure](#project-structure)
- [Tech stack](#tech-stack)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Author](#author)

## The problem

Agriculture employs a large share of Pakistan's workforce, and most farms are small. A cotton or tomato grower typically notices leaf spot, yellowing (nutrient deficiency / mosaic) or blight only when damage is already visible across the field — by then treatment is expensive and yield loss is locked in. Agriculture officers cannot visit every farm every week, and rural connectivity is unreliable, so the tool has to work **fully offline** on modest hardware.

This project shows the shape of a solution: photograph a leaf (filling most of the frame), get an instant likely-disease flag plus severity, and know whether to scout again, remove infected leaves, check soil/water, or contact an agriculture officer the same day.

## Features

| Feature | Detail |
|---|---|
| Offline vision, no heavy deps | Pillow + NumPy only — no OpenCV, PyTorch or TensorFlow, no downloads, no external APIs |
| Colour/texture features | Manual HSV conversion; green/yellow/brown/dark pixel ratios, lesion coverage, connected-component spot count, grid analysis, edge density |
| Pure-NumPy classifier | Gaussian naive Bayes trained in memory at startup on synthetic images (fixed seed, deterministic) |
| Severity estimate | Lesion coverage of the leaf → none / low / moderate / high |
| Bilingual advice | Recommended action in English **and Roman Urdu** for every class |
| Three interfaces | FastAPI REST API, Streamlit UI, and a CLI (`classes`, `demo`, `predict`) |
| Reproducible | Seeded synthetic data generation; held-out evaluation with a disjoint seed |
| Tested | 73 pytest tests; CI runs tests + offline evaluation on every push |

## How it works

```mermaid
flowchart LR
    A["Leaf photo<br/>(leaf fills frame)"] --> B["Resize to 128x128<br/>Pillow"]
    B --> C["HSV colour ratios<br/>+ spot count + texture<br/>NumPy features"]
    C --> D["Gaussian naive Bayes<br/>trained on synthetic leaves"]
    D --> E["Class + confidence<br/>+ severity"]
    E --> F["Recommended action<br/>English + Roman Urdu"]
```

1. **Synthetic training data** — `synthetic.py` procedurally draws a green leaf ellipse on a desaturated soil-like background and paints class-specific lesions: many small brown spots (leaf spot), large yellow patches (yellowing), a few large dark necrotic areas (blight), or none (healthy). Generation is deterministic per `(class, seed)`.
2. **Feature extraction** — `features.py` converts RGB → HSV with vectorised NumPy math, buckets pixels into green/yellow/brown/dark, counts lesion spots via connected components, and adds grid/edge-density texture statistics: a 12-number feature vector.
3. **Classification** — `classifier.py` implements Gaussian naive Bayes in pure NumPy, trained at first use on 60 synthetic images per class (seed 42). Prediction returns per-class scores, confidence, a severity label from lesion coverage, and the bilingual recommended action.

## Classes and recommended actions

| Class | Symptoms | Recommended action (summary) |
|---|---|---|
| `healthy` | Uniform green leaf, no spots or dead areas | Keep normal watering/fertiliser schedule; scout twice a week |
| `leaf_spot` | Many small brown spots across the leaf | Remove badly infected leaves, keep foliage dry, show a sample to the agriculture officer before spraying |
| `yellowing` | Large yellow patches, leaf losing green colour | Check soil moisture first; soil test / officer advice before adding fertiliser |
| `blight` | Large dark, dead (necrotic) areas | Can spread fast — isolate/remove infected plants and contact an agriculture officer the same day |

Every prediction includes the full action text in English and Roman Urdu, e.g. for blight: *"Blight ho sakta hai — yeh nami walay mausam mein tezi se phailta hai…"*

## Quickstart

Requires Python 3.12+.

```bash
git clone https://github.com/httpstalha/ai-crop-leaf-disease-detector-pakistan.git
cd ai-crop-leaf-disease-detector-pakistan
pip install -r requirements.txt
```

**CLI** (no server needed):

```bash
PYTHONPATH=src python -m crop_disease_detector.cli classes
PYTHONPATH=src python -m crop_disease_detector.cli demo --class leaf_spot --seed 7
PYTHONPATH=src python -m crop_disease_detector.cli demo --class blight --save sample.png
PYTHONPATH=src python -m crop_disease_detector.cli predict sample.png
```

Example `demo` output:

```text
True class : leaf_spot (synthetic demo image)
Prediction : Leaf spot (leaf_spot)
Confidence : 100.0%
Severity   : moderate (lesion coverage 17.6% of leaf)
Scores     : healthy=0.000, leaf_spot=1.000, yellowing=0.000, blight=0.000
Action     : Possible leaf spot disease. Remove badly infected leaves, ...
Roman Urdu : Leaf spot bimari ho sakti hai. ...
```

**API:**

```bash
PYTHONPATH=src uvicorn crop_disease_detector.api:app --host 0.0.0.0 --port 8000
# then open http://localhost:8000/docs
```

**Streamlit UI** (upload a leaf photo or pick a synthetic sample):

```bash
streamlit run app.py
```

**Docker:**

```bash
docker compose up --build
# API on http://localhost:8000, UI on http://localhost:8501
```

**Tests and evaluation:**

```bash
python -m pytest -q
python eval/run_eval.py
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status, model-trained flag, class list |
| `GET` | `/classes` | Class catalogue: symptoms + actions (EN + Roman Urdu) |
| `POST` | `/predict` | Base64 leaf photo → prediction |
| `POST` | `/predict/sample` | Synthetic demo image for a class → prediction + image |

Example request:

```bash
curl -X POST http://localhost:8000/predict/sample \
  -H "Content-Type: application/json" \
  -d '{"class_name": "leaf_spot", "seed": 7}'
```

Example response (image field truncated):

```json
{
  "predicted_class": "leaf_spot",
  "display_name": "Leaf spot",
  "confidence": 1.0,
  "scores": {"healthy": 0.0, "leaf_spot": 1.0, "yellowing": 0.0, "blight": 0.0},
  "severity": "moderate",
  "lesion_ratio": 0.176,
  "recommended_action_en": "Possible leaf spot disease. Remove badly infected leaves, ...",
  "recommended_action_roman_urdu": "Leaf spot bimari ho sakti hai. ...",
  "disclaimer": "Prototype trained on synthetic images — early warning only, not a substitute for an agriculture expert.",
  "true_class": "leaf_spot",
  "image_base64": "iVBORw0KGgo..."
}
```

For a real photo, send `POST /predict` with `{"image_base64": "<base64 JPEG/PNG>"}` — the leaf should fill most of the frame, on a plain background if possible.

## Evaluation

`python eval/run_eval.py` trains on synthetic images (seed 42) and evaluates on a **held-out synthetic set**: 50 fresh images per class (200 total) generated with a disjoint seed (9000), so no evaluation image was seen in training.

| Metric | Result |
|---|---|
| Accuracy (held-out synthetic) | **1.0000 (200/200)** |
| Healthy precision / recall / F1 | 1.0000 / 1.0000 / 1.0000 |
| Leaf spot precision / recall / F1 | 1.0000 / 1.0000 / 1.0000 |
| Yellowing precision / recall / F1 | 1.0000 / 1.0000 / 1.0000 |
| Blight precision / recall / F1 | 1.0000 / 1.0000 / 1.0000 |

Confusion matrix: perfectly diagonal (50/50 per class, zero cross-class errors).

**Read this correctly:** a perfect score here only proves the feature pipeline cleanly separates the four synthetic lesion patterns it was designed around. Real leaves vary in lighting, background, crop, growth stage and disease appearance, so real-world accuracy is unknown and would certainly be lower. Measuring it requires labelled field photos — see the roadmap.

## Project structure

```text
ai-crop-leaf-disease-detector-pakistan/
├── app.py                          # Streamlit UI
├── data/
│   ├── README.md                   # data provenance (all synthetic)
│   ├── sample_manifest.csv         # sample image catalogue
│   └── samples/                    # 3 synthetic PNGs per class
├── eval/
│   └── run_eval.py                 # held-out synthetic evaluation
├── scripts/
│   └── generate_data.py            # regenerates data/samples + manifest
├── src/crop_disease_detector/
│   ├── __init__.py
│   ├── api.py                      # FastAPI app
│   ├── classifier.py               # Gaussian naive Bayes (pure NumPy)
│   ├── cli.py                      # argparse CLI
│   ├── config.py                   # env-based settings
│   ├── features.py                 # HSV ratios, spot count, texture
│   ├── schemas.py                  # pydantic models
│   └── synthetic.py                # procedural synthetic leaf images
├── tests/                          # 73 pytest tests
├── .env.example
├── .github/workflows/ci.yml
├── docker-compose.yml
├── Dockerfile
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Tech stack

- **Python 3.12**, src-layout package
- **Pillow + NumPy** for all image processing and ML (no OpenCV / deep-learning frameworks)
- **FastAPI + pydantic** for the REST API, **uvicorn** as the server
- **Streamlit** for the demo UI
- **pytest** for tests, **GitHub Actions** for CI (tests + evaluation)
- **Docker / docker-compose** for one-command deployment

## Limitations and roadmap

**Limitations**

- Trained only on synthetic images with one leaf shape and a soil-like background; real photos with cluttered backgrounds, shadows, multiple leaves, or different crops will confuse it.
- Four generic symptom classes only — it cannot name a specific pathogen or distinguish look-alike nutrient deficiencies.
- Colour thresholds assume roughly daylight-balanced photos.
- Advice is generic first-response guidance, not a prescription; chemical treatment decisions belong to an agriculture officer.

**Roadmap to a real deployment**

1. Collect a labelled field dataset with agriculture officers: phone photos of real cotton/wheat/tomato/potato leaves per class, varied lighting and backgrounds (PlantVillage-style protocol, Pakistan-specific crops).
2. Benchmark this feature pipeline against a small CNN (e.g. MobileNet) on that dataset; keep whichever validates better on held-out farms, not just held-out photos.
3. Add leaf segmentation/background removal and per-crop models.
4. Package for offline Android use (on-device inference) with Roman Urdu / Sindhi / Pashto UI text.
5. Field pilot with an agriculture extension office before any wider rollout.

## Author

**Muhammad Talha Mazhar** — building AI & automation projects with Python.
GitHub: [@httpstalha](https://github.com/httpstalha)

Part of a daily project series solving real market problems with end-to-end, tested, documented code.

## License

MIT — see [LICENSE](LICENSE).
