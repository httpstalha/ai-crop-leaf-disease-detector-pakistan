"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Base64-encoded leaf photo (JPEG/PNG). Leaf should fill the frame."""

    image_base64: str = Field(..., min_length=1,
                              description="Base64-encoded JPEG/PNG image bytes")


class SamplePredictRequest(BaseModel):
    """Demo prediction on a procedurally generated synthetic leaf."""

    class_name: str = Field(..., description="healthy | leaf_spot | yellowing | blight")
    seed: int = Field(default=7, description="Seed for the synthetic image")


class PredictionResponse(BaseModel):
    predicted_class: str
    display_name: str
    confidence: float
    scores: dict[str, float]
    severity: str
    lesion_ratio: float
    recommended_action_en: str
    recommended_action_roman_urdu: str
    disclaimer: str = (
        "Prototype trained on synthetic images — early warning only, "
        "not a substitute for an agriculture expert."
    )


class SamplePredictionResponse(PredictionResponse):
    true_class: str
    image_base64: str


class ClassInfoResponse(BaseModel):
    class_name: str
    display_name: str
    symptoms: str
    recommended_action_en: str
    recommended_action_roman_urdu: str


class HealthResponse(BaseModel):
    status: str
    model_trained: bool
    classes: list[str]
