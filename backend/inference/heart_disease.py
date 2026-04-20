"""
MediCare AI — Heart Disease Risk Inference Module
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from backend.inference.probability_utils import clip_unit_probability

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models"


class HeartDiseasePredictor:
    def __init__(self):
        model_path = MODEL_DIR / "heart_disease_model.pkl"
        preprocessor_path = MODEL_DIR / "heart_disease_preprocessor.pkl"
        columns_path = MODEL_DIR / "heart_disease_columns.pkl"

        for p in [model_path, preprocessor_path, columns_path]:
            if not p.exists():
                raise FileNotFoundError(f"Not found: {p}. Run training first.")

        self.model = joblib.load(str(model_path))
        self.preprocessor = joblib.load(str(preprocessor_path))
        self.col_info = joblib.load(str(columns_path))
        self.risk_factor_count_mode = "numeric"

        if "Risk_Factor_Count" in self.col_info.get("cat_cols", []):
            cat_cols = self.preprocessor.transformers_[1][2]
            risk_idx = cat_cols.index("Risk_Factor_Count")
            categories = self.preprocessor.named_transformers_["cat"].categories_[risk_idx]
            if len(categories) > 0 and isinstance(categories[0], str):
                self.risk_factor_count_mode = "string"

    def _engineer_features(self, df):
        """Same feature engineering as training."""
        df = df.copy()
        df["BMI_Category"] = pd.cut(
            df["BMI"].astype(float),
            bins=[0, 18.5, 25, 30, 35, 40, 100],
            labels=["Underweight", "Normal", "Overweight", "Obese_I", "Obese_II", "Obese_III"],
        )
        df["Sleep_Category"] = pd.cut(
            df["SleepTime"].astype(float),
            bins=[0, 5, 7, 9, 24],
            labels=["Very_Low", "Low", "Normal", "High"],
        )
        df["Health_Score"] = df["PhysicalHealth"].astype(float) + df["MentalHealth"].astype(float)
        age_order = [
            "18-24", "25-29", "30-34", "35-39", "40-44", "45-49",
            "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older",
        ]
        age_map = {a: i for i, a in enumerate(age_order)}
        df["Age_Ordinal"] = df["AgeCategory"].map(age_map).fillna(6).astype(int)
        risk_cols = ["Smoking", "Stroke", "DiffWalking", "KidneyDisease"]
        if self.risk_factor_count_mode == "string":
            risk_parts = []
            for col in risk_cols:
                if col in df.columns:
                    risk_parts.append(df[col].fillna("No").astype(str))
                else:
                    risk_parts.append(pd.Series("No", index=df.index))
            df["Risk_Factor_Count"] = pd.concat(risk_parts, axis=1).agg("".join, axis=1)
        else:
            risk_sum = 0
            for col in risk_cols:
                if col in df.columns:
                    risk_sum = risk_sum + (df[col] == "Yes").astype(int)
            df["Risk_Factor_Count"] = risk_sum
        df["BMI_x_Age"] = df["BMI"].astype(float) * df["Age_Ordinal"].astype(float)
        df["Health_x_Sleep"] = df["Health_Score"].astype(float) * df["SleepTime"].astype(float)
        df["PhysAct_BMI"] = (df["PhysicalActivity"] == "Yes").astype(int) * df["BMI"].astype(float)
        df["BMI_x_Diabetic"] = df["BMI"].astype(float) * (df["Diabetic"] == "Yes").astype(int)
        df["PhysHealth_x_DiffWalk"] = df["PhysicalHealth"].astype(float) * (df["DiffWalking"] == "Yes").astype(int)
        return df

    def predict(self, data: dict) -> dict:
        df = pd.DataFrame([data])

        # Feature engineering (must happen before encoding)
        df = self._engineer_features(df)

        # Encode binary columns
        for col in self.col_info["binary_cols"]:
            if col in df.columns:
                df[col] = (df[col] == "Yes").astype(int)

        # Ensure all columns present
        for col in self.col_info["all_columns"]:
            if col not in df.columns:
                df[col] = 0

        df = df[self.col_info["all_columns"]]

        # Preprocess
        X = self.preprocessor.transform(df)

        # Predict
        proba = float(self.model.predict_proba(X)[0][1])
        risk_pct = proba * 100
        display_risk_pct = clip_unit_probability(proba) * 100

        if risk_pct < 30:
            risk_level = "Low"
            rec = "Your risk factors suggest a lower-than-average risk of heart disease. Maintain a healthy lifestyle with regular exercise, balanced diet, and routine check-ups."
        elif risk_pct < 60:
            risk_level = "Moderate"
            rec = "You have some risk factors for heart disease. Consider consulting your doctor about preventive measures, lifestyle modifications, and regular cardiovascular monitoring."
        else:
            risk_level = "High"
            rec = "Multiple significant risk factors detected. Please consult a cardiologist promptly for comprehensive evaluation and management planning."

        # Top risk factors
        top_factors = []
        if data.get("Smoking") == "Yes":
            top_factors.append("Smoking")
        if data.get("Stroke") == "Yes":
            top_factors.append("History of Stroke")
        if data.get("DiffWalking") == "Yes":
            top_factors.append("Difficulty Walking")
        if data.get("Diabetic") not in (None, "No"):
            top_factors.append("Diabetes")
        if data.get("KidneyDisease") == "Yes":
            top_factors.append("Kidney Disease")
        if float(data.get("BMI", 25)) > 30:
            top_factors.append(f"High BMI ({data.get('BMI')})")
        if data.get("GenHealth") in ("Fair", "Poor"):
            top_factors.append(f"Self-reported {data.get('GenHealth')} health")
        if float(data.get("PhysicalHealth", 0)) > 15:
            top_factors.append("Frequent poor physical health days")

        return {
            "risk_percentage": round(display_risk_pct, 1),
            "risk_level": risk_level,
            "top_risk_factors": top_factors[:5],
            "recommendation": rec,
        }
