from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_SIZE = (224, 224)
CLASS_NAMES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Tomato_Early_blight",
    "Tomato_healthy",
]


def display_label(class_name: str) -> str:
    """Convert dataset folder names into readable labels."""
    return (
        class_name.replace("___", " - ")
        .replace("__", " ")
        .replace("_", " ")
        .strip()
        .title()
    )


def find_model_file(models_dir: Path) -> Path | None:
    for pattern in ("*.keras", "*.h5"):
        matches = sorted(models_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def load_keras_model(model_path: Path):
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False)


def prepare_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def predict_disease(model, image: Image.Image) -> list[dict[str, float | str]]:
    batch = prepare_image(image)
    probabilities = model.predict(batch, verbose=0)[0]
    ranked_indices = np.argsort(probabilities)[::-1]

    return [
        {
            "class_name": CLASS_NAMES[index],
            "label": display_label(CLASS_NAMES[index]),
            "confidence": float(probabilities[index]),
        }
        for index in ranked_indices
    ]
