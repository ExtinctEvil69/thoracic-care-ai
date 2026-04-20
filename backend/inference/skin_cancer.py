"""
MediCare AI — Skin Cancer Classification Inference (v2 - HAM10000 7-class)
EfficientNetB0 transfer learning, 7 skin lesion types
"""

import io
import numpy as np
import pickle
from pathlib import Path
from PIL import Image
from tensorflow import keras

from backend.inference.probability_utils import normalize_probabilities_for_display

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models"
DEFAULT_IMG_SIZE = 300

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_FULL_NAMES = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}

# Risk classification: dangerous vs benign
HIGH_RISK_CLASSES = {"mel", "bcc", "akiec"}


class SkinCancerClassifier:
    def __init__(self):
        model_path = MODEL_DIR / "skin_cancer_v2_model.keras"
        if not model_path.exists():
            # Fall back to checkpoint if final model not yet saved
            model_path = MODEL_DIR / "skin_cancer_v2_checkpoint.keras"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. Run training first."
            )

        self.model = keras.models.load_model(str(model_path), compile=False)
        input_shape = self.model.input_shape
        self.img_size = input_shape[1] if input_shape and len(input_shape) >= 3 else DEFAULT_IMG_SIZE

        # Load metadata if available
        meta_path = MODEL_DIR / "skin_cancer_v2_classes.pkl"
        if meta_path.exists():
            with open(meta_path, "rb") as f:
                self.meta = pickle.load(f)
        else:
            self.meta = {}

    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((self.img_size, self.img_size))
        arr = np.array(img, dtype=np.float32)
        arr = keras.applications.efficientnet.preprocess_input(arr)
        return np.expand_dims(arr, axis=0)

    def predict(self, image_bytes: bytes) -> dict:
        x = self.preprocess(image_bytes)
        raw_probs = self.model.predict(x, verbose=0)[0]
        probs = normalize_probabilities_for_display(raw_probs)

        # Build per-class probabilities
        class_probs = {}
        for i, name in enumerate(CLASS_NAMES):
            class_probs[name] = round(float(probs[i]) * 100, 1)

        # Top prediction
        top_idx = int(np.argmax(raw_probs))
        top_class = CLASS_NAMES[top_idx]
        top_confidence = round(float(probs[top_idx]) * 100, 1)
        top_full_name = CLASS_FULL_NAMES[top_class]

        # Risk level based on predicted class and confidence
        is_dangerous = top_class in HIGH_RISK_CLASSES
        if is_dangerous and top_confidence >= 50:
            risk_level = "High"
            recommendation = (
                f"The lesion is classified as {top_full_name} with {top_confidence}% confidence. "
                "This is a potentially dangerous condition. Please consult a dermatologist promptly "
                "for professional evaluation and possible biopsy."
            )
        elif is_dangerous or top_confidence < 50:
            risk_level = "Medium"
            recommendation = (
                f"The lesion is classified as {top_full_name} with {top_confidence}% confidence. "
                "Some concerning features detected. Consider scheduling a dermatologist appointment "
                "for closer evaluation."
            )
        else:
            risk_level = "Low"
            recommendation = (
                f"The lesion is classified as {top_full_name} with {top_confidence}% confidence. "
                "The lesion appears benign. Continue regular skin self-examinations and annual "
                "dermatologist visits."
            )

        return {
            "predicted_class": top_class,
            "predicted_class_name": top_full_name,
            "confidence": top_confidence,
            "risk_level": risk_level,
            "class_probabilities": class_probs,
            "recommendation": recommendation,
        }
