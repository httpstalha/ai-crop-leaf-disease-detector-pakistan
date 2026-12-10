"""FastAPI app: leaf disease early-warning prototype.

Endpoints:
    GET  /health          service + model status
    GET  /classes         class catalogue with symptoms and actions
    POST /predict         base64 leaf photo -> prediction
    POST /predict/sample  synthetic demo image -> prediction + image
"""

from __future__ import annotations

import base64
import binascii
import io

from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError

from crop_disease_detector.classifier import Prediction, get_classifier
from crop_disease_detector.config import get_settings
from crop_disease_detector.schemas import (
    ClassInfoResponse,
    HealthResponse,
    PredictRequest,
    PredictionResponse,
    SamplePredictRequest,
    SamplePredictionResponse,
)
from crop_disease_detector.synthetic import CLASS_INFO, CLASSES, generate_leaf_image

app = FastAPI(
    title="AI Crop Leaf Disease Detector — Pakistan",
    description=(
        "Offline early-warning prototype for Pakistani smallholder "
        "farmers. Trained on synthetic leaf images; not a substitute "
        "for an agriculture expert."
    ),
    version="0.1.0",
)


def _to_response(prediction: Prediction) -> PredictionResponse:
    return PredictionResponse(
        predicted_class=prediction.predicted_class,
        display_name=prediction.display_name,
        confidence=round(prediction.confidence, 4),
        scores={k: round(v, 4) for k, v in prediction.scores.items()},
        severity=prediction.severity,
        lesion_ratio=round(prediction.lesion_ratio, 4),
        recommended_action_en=prediction.recommended_action_en,
        recommended_action_roman_urdu=prediction.recommended_action_roman_urdu,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_trained=get_classifier().is_trained,
        classes=list(CLASSES),
    )


@app.get("/classes", response_model=list[ClassInfoResponse])
def classes() -> list[ClassInfoResponse]:
    return [
        ClassInfoResponse(
            class_name=name,
            display_name=CLASS_INFO[name]["display_name"],
            symptoms=CLASS_INFO[name]["symptoms"],
            recommended_action_en=CLASS_INFO[name]["action_en"],
            recommended_action_roman_urdu=CLASS_INFO[name]["action_roman_urdu"],
        )
        for name in CLASSES
    ]


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictRequest) -> PredictionResponse:
    raw = request.image_base64.split(",", 1)[-1]  # tolerate data: URLs
    try:
        image_bytes = base64.b64decode(raw, validate=True)
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
    except (binascii.Error, UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=422,
                            detail="image_base64 is not a valid image")
    settings = get_settings()
    prediction = get_classifier().predict_image(image, size=settings.image_size)
    return _to_response(prediction)


@app.post("/predict/sample", response_model=SamplePredictionResponse)
def predict_sample(request: SamplePredictRequest) -> SamplePredictionResponse:
    if request.class_name not in CLASSES:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown class {request.class_name!r}. "
                   f"Valid classes: {', '.join(CLASSES)}",
        )
    settings = get_settings()
    image = generate_leaf_image(request.class_name, seed=request.seed,
                                size=settings.image_size)
    prediction = get_classifier().predict_image(image, size=settings.image_size)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    base = _to_response(prediction)
    return SamplePredictionResponse(
        **base.model_dump(),
        true_class=request.class_name,
        image_base64=base64.b64encode(buffer.getvalue()).decode("ascii"),
    )
