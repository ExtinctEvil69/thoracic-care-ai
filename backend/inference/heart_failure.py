"""
MediCare AI — Heart Failure Inference Module
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from backend.inference.probability_utils import clip_unit_probability

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models"

CONTINUOUS_FEATURES = [
    "age", "creatinine_phosphokinase", "ejection_fraction",
    "platelets", "serum_creatinine", "serum_sodium", "time",
    "creatinine_x_ef", "age_x_creatinine", "time_x_ef",
]


class HeartFailurePredictor:
    def __init__(self):
        model_path = MODEL_DIR / "heart_failure_model.pkl"
        scaler_path = MODEL_DIR / "heart_failure_scaler.pkl"
        features_path = MODEL_DIR / "heart_failure_features.pkl"

        for p in [model_path, scaler_path, features_path]:
            if not p.exists():
                raise FileNotFoundError(f"Not found: {p}. Run training first.")

        self.model = joblib.load(str(model_path))
        self.scaler = joblib.load(str(scaler_path))
        self.feature_names = joblib.load(str(features_path))

    def predict(self, data: dict) -> dict:
        df = pd.DataFrame([data])

        df["creatinine_x_ef"] = df["serum_creatinine"] * df["ejection_fraction"]
        df["age_x_creatinine"] = df["age"] * df["serum_creatinine"]
        df["time_x_ef"] = df["time"] * df["ejection_fraction"]

        # Ensure correct column order
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_names]

        # Scale continuous features
        df_scaled = df.copy()
        df_scaled[CONTINUOUS_FEATURES] = self.scaler.transform(df[CONTINUOUS_FEATURES])

        # Predict
        death_prob = float(self.model.predict_proba(df_scaled)[0][1])
        survival_prob = 1 - death_prob
        display_survival_prob = clip_unit_probability(survival_prob)

        if survival_prob > 0.75:
            risk_level = "Low"
            rec = "Clinical indicators suggest a favorable prognosis. Continue current treatment plan and regular follow-ups with your cardiologist."
        elif survival_prob > 0.5:
            risk_level = "Moderate"
            rec = "Some concerning indicators present. Discuss treatment optimization with your cardiologist, including medication adjustments and lifestyle modifications."
        elif survival_prob > 0.3:
            risk_level = "High"
            rec = "Multiple concerning clinical indicators. Urgent consultation with a cardiologist is recommended for aggressive treatment planning."
        else:
            risk_level = "Critical"
            rec = "Critical risk indicators detected. Immediate medical attention and specialist consultation strongly recommended."

        # Key factors based on input values
        key_factors = []
        ef = data.get("ejection_fraction", 38)
        if ef < 30:
            key_factors.append({
                "feature": "Ejection Fraction",
                "impact": f"{ef}% (very low)",
                "direction": "high_risk",
                "score": 90.0,
            })
        elif ef < 40:
            key_factors.append({
                "feature": "Ejection Fraction",
                "impact": f"{ef}% (below normal)",
                "direction": "high_risk",
                "score": 72.0,
            })

        sc = data.get("serum_creatinine", 1.1)
        if sc > 1.5:
            key_factors.append({
                "feature": "Serum Creatinine",
                "impact": f"{sc} mg/dL (elevated)",
                "direction": "high_risk",
                "score": 68.0,
            })

        ss = data.get("serum_sodium", 137)
        if ss < 135:
            key_factors.append({
                "feature": "Serum Sodium",
                "impact": f"{ss} mEq/L (low)",
                "direction": "high_risk",
                "score": 58.0,
            })

        age = data.get("age", 60)
        if age > 70:
            key_factors.append({
                "feature": "Age",
                "impact": f"{age} years",
                "direction": "high_risk",
                "score": 52.0,
            })

        time_val = data.get("time", 100)
        if time_val > 200:
            key_factors.append({
                "feature": "Follow-up Period",
                "impact": f"{time_val} days (long follow-up)",
                "direction": "protective",
                "score": 55.0,
            })

        if not key_factors:
            key_factors.append({
                "feature": "Overall Profile",
                "impact": "Within normal ranges",
                "direction": "protective",
                "score": 40.0,
            })

        return {
            "survival_probability": round(display_survival_prob, 4),
            "risk_level": risk_level,
            "key_factors": key_factors[:3],
            "recommendation": rec,
        }
