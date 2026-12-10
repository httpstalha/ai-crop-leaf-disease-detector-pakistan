"""API endpoints via TestClient."""

import base64
import io

import pytest

from crop_disease_detector.synthetic import CLASSES, generate_leaf_image


def _b64(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_trained"] is True
    assert body["classes"] == list(CLASSES)


def test_classes_catalogue(client):
    response = client.get("/classes")
    assert response.status_code == 200
    body = response.json()
    assert [c["class_name"] for c in body] == list(CLASSES)
    for entry in body:
        assert entry["symptoms"]
        assert entry["recommended_action_en"]
        assert entry["recommended_action_roman_urdu"]


@pytest.mark.parametrize("class_name", CLASSES)
def test_predict_base64_image(client, class_name):
    image = generate_leaf_image(class_name, seed=555)
    response = client.post("/predict", json={"image_base64": _b64(image)})
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] == class_name
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body["scores"]) == set(CLASSES)
    assert body["severity"] in {"none", "low", "moderate", "high"}
    assert "synthetic" in body["disclaimer"]


def test_predict_accepts_data_url(client):
    image = generate_leaf_image("healthy", seed=555)
    response = client.post(
        "/predict", json={"image_base64": f"data:image/png;base64,{_b64(image)}"}
    )
    assert response.status_code == 200
    assert response.json()["predicted_class"] == "healthy"


def test_predict_invalid_base64_rejected(client):
    response = client.post("/predict", json={"image_base64": "!!!not-base64!!!"})
    assert response.status_code == 422


def test_predict_non_image_rejected(client):
    junk = base64.b64encode(b"this is not an image").decode("ascii")
    response = client.post("/predict", json={"image_base64": junk})
    assert response.status_code == 422


def test_predict_missing_field_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


@pytest.mark.parametrize("class_name", CLASSES)
def test_predict_sample(client, class_name):
    response = client.post(
        "/predict/sample", json={"class_name": class_name, "seed": 555}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["true_class"] == class_name
    assert body["predicted_class"] == class_name
    # Returned image is valid base64 PNG bytes.
    raw = base64.b64decode(body["image_base64"])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"


def test_predict_sample_unknown_class(client):
    response = client.post("/predict/sample", json={"class_name": "rust"})
    assert response.status_code == 422
