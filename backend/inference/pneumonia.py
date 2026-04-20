"""
MediCare AI — Pneumonia Inference Module
"""

import io
import numpy as np
from pathlib import Path
from PIL import Image
from tensorflow import keras

from backend.inference.probability_utils import clip_unit_probability

MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "pneumonia_model.keras"
IMG_SIZE = 224


class PneumoniaClassifier:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run training first.")
        self.model = keras.models.load_model(str(MODEL_PATH))

    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img, dtype=np.float32)
        arr = keras.applications.resnet50.preprocess_input(arr)
        return np.expand_dims(arr, axis=0)

    def predict(self, image_bytes: bytes) -> dict:
        x = self.preprocess(image_bytes)
        raw_prob = float(self.model.predict(x, verbose=0)[0][0])
        prob = clip_unit_probability(raw_prob)
        prediction = "PNEUMONIA" if raw_prob > 0.5 else "NORMAL"
        confidence = prob if prediction == "PNEUMONIA" else 1 - prob

        if prediction == "PNEUMONIA":
            rec = "Patterns consistent with pneumonia detected. Please consult a healthcare provider for chest examination, possible blood tests, and treatment options."
        else:
            rec = "No pneumonia indicators detected. Continue routine health monitoring."

        return {
            "prediction": prediction,
            "confidence": confidence,
            "probability_pneumonia": prob,
            "recommendation": rec,
        }
