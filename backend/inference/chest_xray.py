"""
MediCare AI — Chest X-ray Multi-Label Inference Module
Screens for 14 chest conditions from a single X-ray.
"""

import io
import numpy as np
import joblib
from pathlib import Path
from PIL import Image
from tensorflow import keras

from backend.inference.probability_utils import clip_unit_probability

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models"
IMG_SIZE = 224

CONDITION_INFO = {
    "Atelectasis": "Partial or complete collapse of the lung or a section of the lung.",
    "Cardiomegaly": "Enlarged heart, which may indicate heart failure or other cardiac conditions.",
    "Consolidation": "Region of lung tissue filled with fluid instead of air, often seen in pneumonia.",
    "Edema": "Excess fluid in the lungs, commonly associated with heart failure.",
    "Effusion": "Abnormal accumulation of fluid in the pleural space around the lungs.",
    "Emphysema": "Damage to the air sacs (alveoli) in the lungs, commonly linked to COPD.",
    "Fibrosis": "Scarring of lung tissue that can impair breathing.",
    "Hernia": "Protrusion of an organ through the chest wall or diaphragm visible on X-ray.",
    "Infiltration": "Substance denser than air (fluid, cells) within lung tissue.",
    "Mass": "A lesion in the lung larger than 3cm, requiring further evaluation.",
    "Nodule": "A small rounded opacity in the lung, typically less than 3cm.",
    "Pleural_Thickening": "Thickening of the pleural lining around the lungs.",
    "Pneumonia": "Infection causing inflammation and fluid in lung air sacs.",
    "Pneumothorax": "Collapsed lung due to air leaking into the space around the lung.",
}


class ChestXrayClassifier:
    def __init__(self):
        model_path = MODEL_DIR / "chest_xray_model.keras"
        pathologies_path = MODEL_DIR / "chest_xray_pathologies.pkl"

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}. Run training first.")
        if not pathologies_path.exists():
            raise FileNotFoundError(f"Pathologies list not found: {pathologies_path}.")

        self.model = keras.models.load_model(str(model_path), compile=False)
        self.pathologies = joblib.load(str(pathologies_path))

    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img, dtype=np.float32)
        arr = keras.applications.efficientnet.preprocess_input(arr)
        return np.expand_dims(arr, axis=0)

    def predict(self, image_bytes: bytes) -> dict:
        x = self.preprocess(image_bytes)
        probs = self.model.predict(x, verbose=0)[0]

        # Build findings list
        findings = []
        for i, pathology in enumerate(self.pathologies):
            prob = clip_unit_probability(float(probs[i]))
            if prob >= 0.3:  # Report conditions above 30% threshold
                findings.append({
                    "condition": pathology,
                    "probability": round(prob * 100, 1),
                    "description": CONDITION_INFO.get(pathology, ""),
                })

        # Sort by probability descending
        findings.sort(key=lambda x: x["probability"], reverse=True)

        # All probabilities for the full breakdown
        all_conditions = {
            pathology: round(clip_unit_probability(float(probs[i])) * 100, 1)
            for i, pathology in enumerate(self.pathologies)
        }

        # Overall assessment
        max_prob = max(float(p) for p in probs)
        num_findings = len(findings)

        if num_findings == 0:
            summary = "No significant abnormalities detected."
            risk_level = "Normal"
            rec = "The chest X-ray appears within normal limits. Continue routine health monitoring and scheduled check-ups."
        elif num_findings <= 2 and max_prob < 0.6:
            summary = f"{num_findings} potential finding(s) detected with moderate confidence."
            risk_level = "Mild"
            rec = "Some potential abnormalities detected. Consider follow-up with a radiologist for confirmation."
        elif num_findings <= 3 and max_prob < 0.8:
            summary = f"{num_findings} finding(s) detected."
            risk_level = "Moderate"
            rec = "Multiple findings detected. Please consult a pulmonologist or radiologist for detailed evaluation."
        else:
            summary = f"{num_findings} significant finding(s) detected."
            risk_level = "Significant"
            rec = "Significant findings detected. Prompt medical consultation with a specialist is recommended."

        return {
            "summary": summary,
            "risk_level": risk_level,
            "findings": findings,
            "all_conditions": all_conditions,
            "recommendation": rec,
        }
