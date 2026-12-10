"""Streamlit UI for the crop leaf disease detector prototype.

Run:  streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from crop_disease_detector.classifier import get_classifier  # noqa: E402
from crop_disease_detector.synthetic import CLASSES, generate_leaf_image  # noqa: E402

st.set_page_config(page_title="Crop Leaf Disease Detector — Pakistan",
                   page_icon="🌿", layout="centered")
st.title("🌿 AI Crop Leaf Disease Detector — Pakistan")
st.caption(
    "Early-warning prototype for Pakistani smallholder farmers (cotton, "
    "wheat, tomato, potato). Upload a leaf photo — leaf filling most of "
    "the frame — or try a synthetic sample."
)
st.warning(
    "Prototype trained on synthetic images. This is an early-warning aid "
    "only, NOT a substitute for an agriculture expert. Confirm with your "
    "local agriculture officer before spraying anything."
)


@st.cache_resource
def load_classifier():
    return get_classifier()


classifier = load_classifier()

mode = st.radio("Image source", ["Upload leaf photo", "Synthetic sample"],
                horizontal=True)
image: Image.Image | None = None
true_class: str | None = None

if mode == "Upload leaf photo":
    uploaded = st.file_uploader("Leaf photo (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
else:
    col1, col2 = st.columns(2)
    true_class = col1.selectbox("Synthetic class", list(CLASSES))
    seed = col2.number_input("Seed", min_value=0, max_value=99999, value=7)
    image = generate_leaf_image(true_class, seed=int(seed))

if image is not None:
    st.image(image, caption="Leaf image", width=320)
    prediction = classifier.predict_image(image)
    if true_class:
        st.caption(f"True class (synthetic): **{true_class}**")

    col1, col2, col3 = st.columns(3)
    col1.metric("Prediction", prediction.display_name)
    col2.metric("Confidence", f"{prediction.confidence:.1%}")
    col3.metric("Severity", prediction.severity.title())
    st.caption(f"Lesion coverage: {prediction.lesion_ratio:.1%} of the leaf area")

    st.subheader("Class scores")
    st.bar_chart(prediction.scores)

    st.subheader("Recommended action")
    st.write(prediction.recommended_action_en)
    st.write(f"**Roman Urdu:** {prediction.recommended_action_roman_urdu}")
