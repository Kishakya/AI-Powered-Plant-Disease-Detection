from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from app.plant_disease_predictor import (
    CLASS_NAMES,
    display_label,
    find_model_file,
    load_keras_model,
    predict_disease,
)


ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"


st.set_page_config(
    page_title="Plant Disease Detection",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading plant disease model...")
def cached_model(model_path: str):
    return load_keras_model(Path(model_path))


def render_header() -> None:
    st.title("Plant Disease Detection System")
    st.caption(
        "Upload a pepper, potato, or tomato leaf image to classify the plant condition using the trained MobileNetV2 model."
    )


def render_model_help() -> None:
    st.warning("No trained model file was found in the `models/` folder.")
    st.markdown(
        """
        Add your best trained model from the notebook, for example:

        - `models/modelD_best.h5`
        - `models/modelB_best.h5`
        - `models/plant_disease_model.keras`

        The app will automatically load the first `.keras` or `.h5` model it finds.
        """
    )


def render_supported_classes() -> None:
    with st.expander("Supported disease classes", expanded=False):
        for class_name in CLASS_NAMES:
            st.write(f"- {display_label(class_name)}")


def render_prediction(results: list[dict[str, float | str]]) -> None:
    best = results[0]
    confidence = float(best["confidence"])

    st.subheader(str(best["label"]))
    st.metric("Confidence", f"{confidence * 100:.2f}%")
    st.progress(confidence)

    chart_data = pd.DataFrame(
        {
            "Class": [str(item["label"]) for item in results],
            "Confidence": [float(item["confidence"]) for item in results],
        }
    )
    st.bar_chart(chart_data, x="Class", y="Confidence", height=320)

    st.dataframe(
        chart_data.assign(Confidence=lambda frame: (frame["Confidence"] * 100).round(2)),
        hide_index=True,
        use_container_width=True,
    )


def main() -> None:
    render_header()

    model_path = find_model_file(MODELS_DIR)
    render_supported_classes()

    left, right = st.columns([0.95, 1.05], gap="large")

    with left:
        uploaded_file = st.file_uploader(
            "Upload leaf image",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=False,
        )

        if uploaded_file is None:
            st.info("Choose a clear leaf image to begin.")
        else:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded image", use_container_width=True)

    with right:
        if model_path is None:
            render_model_help()
            return

        st.success(f"Model loaded: `{model_path.name}`")

        if uploaded_file is None:
            st.empty()
            return

        with st.spinner("Analyzing leaf image..."):
            model = cached_model(str(model_path))
            results = predict_disease(model, image)

        render_prediction(results)


if __name__ == "__main__":
    main()
