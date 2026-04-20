"""
MediCare AI — Lung Disease Inference Module
Loads the trained EfficientNetB3 model and predicts on new chest X-ray images.
"""

import io
import numpy as np
from pathlib import Path
from PIL import Image
from tensorflow import keras

from backend.inference.probability_utils import normalize_probabilities_for_display

MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "lung_disease_model.keras"
IMG_SIZE = 299
CLASS_NAMES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]

RECOMMENDATIONS = {
    "COVID": "The scan shows patterns consistent with COVID-19. Please consult a healthcare provider immediately for PCR testing and clinical evaluation.",
    "Lung_Opacity": "Lung opacity detected, which may indicate fluid, infection, or inflammation. Further diagnostic imaging and clinical evaluation are recommended.",
    "Normal": "No significant abnormalities detected. Continue routine health monitoring.",
    "Viral Pneumonia": "Patterns consistent with viral pneumonia detected. Please consult a healthcare provider for further evaluation and treatment.",
}


class LungDiseaseClassifier:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run training first.")
        self.model = keras.models.load_model(str(MODEL_PATH))

    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img, dtype=np.float32)
        # Apply same EfficientNet preprocessing as training
        arr = keras.applications.efficientnet.preprocess_input(arr)
        return np.expand_dims(arr, axis=0)

    def predict(self, image_bytes: bytes) -> dict:
        x = self.preprocess(image_bytes)
        raw_probs = self.model.predict(x, verbose=0)[0]
        probs = normalize_probabilities_for_display(raw_probs)
        pred_idx = int(np.argmax(raw_probs))
        pred_class = CLASS_NAMES[pred_idx]

        return {
            "prediction": pred_class,
            "confidence": float(probs[pred_idx]),
            "confidence_scores": {
                cls: float(probs[i]) for i, cls in enumerate(CLASS_NAMES)
            },
            "recommendation": RECOMMENDATIONS[pred_class],
        }
