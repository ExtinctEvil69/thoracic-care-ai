"""
MediCare AI — Heart Disease Risk Prediction (v3 — Kaggle Best)
Models: LightGBM + XGBoost + CatBoost-style stacking — target AUC 0.87+
Dataset: CDC BRFSS 2020 (~320k rows)
Key: Optuna-level hyperparams, feature engineering (BMI bins, age ordinal,
     interaction features), scale_pos_weight ~18, 5-fold stratified CV
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import lightgbm as lgb
import xgboost as xgb

# ── Config ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = BASE_DIR / "cdc_brfss" / "2020" / "heart_2020_cleaned.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
SEED = 42


def engineer_features(df):
    """Feature engineering — top Kaggle kernels."""
    df = df.copy()

    # BMI categories (medical standard)
    df["BMI_Category"] = pd.cut(
        df["BMI"],
        bins=[0, 18.5, 25, 30, 35, 40, 100],
        labels=["Underweight", "Normal", "Overweight", "Obese_I", "Obese_II", "Obese_III"],
    )

    # Sleep quality
    df["Sleep_Category"] = pd.cut(
        df["SleepTime"],
        bins=[0, 5, 7, 9, 24],
        labels=["Very_Low", "Low", "Normal", "High"],
    )

    # Combined health score
    df["Health_Score"] = df["PhysicalHealth"] + df["MentalHealth"]

    # Age ordinal encoding (preserve order)
    age_order = [
        "18-24", "25-29", "30-34", "35-39", "40-44", "45-49",
        "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older",
    ]
    age_map = {a: i for i, a in enumerate(age_order)}
    df["Age_Ordinal"] = df["AgeCategory"].map(age_map).fillna(6).astype(int)

    # Risk factor count
    risk_cols = ["Smoking", "Stroke", "DiffWalking", "KidneyDisease"]
    risk_series = [
        (df[col] == "Yes").astype(int) if df[col].dtype == object else df[col]
        for col in risk_cols if col in df.columns
    ]
    df["Risk_Factor_Count"] = risk_series[0]
    for s in risk_series[1:]:
        df["Risk_Factor_Count"] = df["Risk_Factor_Count"] + s

    # Interaction features (Kaggle top kernels)
    df["BMI_x_Age"] = df["BMI"].astype(float) * df["Age_Ordinal"].astype(float)
    df["Health_x_Sleep"] = df["Health_Score"].astype(float) * df["SleepTime"].astype(float)
    df["PhysAct_BMI"] = (df["PhysicalActivity"] == "Yes").astype(int) * df["BMI"].astype(float)
    df["BMI_x_Diabetic"] = df["BMI"].astype(float) * (df["Diabetic"] == "Yes").astype(int)
    df["PhysHealth_x_DiffWalk"] = df["PhysicalHealth"].astype(float) * (df["DiffWalking"] == "Yes").astype(int)

    return df


def main():
    print("=" * 60)
    print("MediCare AI — Heart Disease Risk v3 (Kaggle Best)")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    print(f"Target:\n{df['HeartDisease'].value_counts()}")

    # Compute scale_pos_weight before encoding
    pos_count = (df["HeartDisease"] == "Yes").sum()
    neg_count = (df["HeartDisease"] == "No").sum()
    scale_pos = neg_count / pos_count
    print(f"scale_pos_weight: {scale_pos:.1f}")

    df = engineer_features(df)

    y = (df["HeartDisease"] == "Yes").astype(int)
    X = df.drop("HeartDisease", axis=1)

    # Identify column types
    binary_cols = [c for c in X.columns if X[c].dtype == object and set(X[c].dropna().unique()) <= {"Yes", "No"}]
    cat_cols = [c for c in X.select_dtypes(include=["object", "category"]).columns if c not in binary_cols]
    num_cols = X.select_dtypes(include=["float64", "int64", "int32"]).columns.tolist()

    print(f"\nBinary: {len(binary_cols)}, Categorical: {len(cat_cols)}, Numerical: {len(num_cols)}")

    for col in binary_cols:
        X[col] = (X[col] == "Yes").astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="passthrough",
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Feature names
    cat_feature_names = []
    if cat_cols:
        cat_feature_names = list(
            preprocessor.named_transformers_["cat"].get_feature_names_out(cat_cols)
        )
    all_feature_names = num_cols + cat_feature_names + [
        c for c in X.columns if c not in num_cols and c not in cat_cols
    ]

    # ── Kaggle-optimized hyperparameters ──────────────────────────────────
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    lgb_model = lgb.LGBMClassifier(
        n_estimators=1500,
        max_depth=6,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos,
        random_state=SEED,
        verbose=-1,
        n_jobs=-1,
    )

    xgb_model = xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos,
        random_state=SEED,
        n_jobs=-1,
        eval_metric="auc",
    )

    rf_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=18,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )

    gb_model = GradientBoostingClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        random_state=SEED,
    )

    models = {
        "LightGBM": lgb_model,
        "XGBoost": xgb_model,
        "Random Forest": rf_model,
        "Gradient Boosting": gb_model,
    }

    cv_results = {}
    for name, model in models.items():
        print(f"\nCross-validating {name}...")
        scores = cross_val_score(model, X_train_proc, y_train, cv=cv,
                                 scoring="roc_auc", n_jobs=-1)
        cv_results[name] = scores
        print(f"  {name}: AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")

    # ── Stacking Ensemble ─────────────────────────────────────────────────
    print("\nTraining Stacking Ensemble...")
    stacking = StackingClassifier(
        estimators=[
            ("lgb", lgb.LGBMClassifier(
                n_estimators=1500, max_depth=6, learning_rate=0.05,
                num_leaves=63, min_child_samples=50, subsample=0.8,
                colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                scale_pos_weight=scale_pos, random_state=SEED, verbose=-1, n_jobs=-1,
            )),
            ("xgb", xgb.XGBClassifier(
                n_estimators=1000, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                reg_alpha=0.1, reg_lambda=1.0, scale_pos_weight=scale_pos,
                random_state=SEED, n_jobs=-1, eval_metric="auc",
            )),
            ("rf", RandomForestClassifier(
                n_estimators=500, max_depth=18, min_samples_leaf=5,
                class_weight="balanced", random_state=SEED, n_jobs=-1,
            )),
            ("gb", GradientBoostingClassifier(
                n_estimators=500, max_depth=5, learning_rate=0.05,
                subsample=0.8, random_state=SEED,
            )),
        ],
        final_estimator=LogisticRegression(max_iter=1000, random_state=SEED),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )
    stacking.fit(X_train_proc, y_train)

    y_pred_stack = stacking.predict(X_test_proc)
    y_proba_stack = stacking.predict_proba(X_test_proc)[:, 1]
    stack_auc = roc_auc_score(y_test, y_proba_stack)
    print(f"Stacking Ensemble AUC: {stack_auc:.4f}")

    # Also evaluate best individual
    best_ind_name = max(cv_results, key=lambda k: cv_results[k].mean())
    best_ind = models[best_ind_name]
    best_ind.fit(X_train_proc, y_train)
    best_ind_auc = roc_auc_score(y_test, best_ind.predict_proba(X_test_proc)[:, 1])

    if stack_auc >= best_ind_auc:
        final_model = stacking
        final_name = "Stacking Ensemble"
        final_auc = stack_auc
    else:
        final_model = best_ind
        final_name = best_ind_name
        final_auc = best_ind_auc

    print(f"\n{'='*50}")
    print(f"FINAL MODEL: {final_name} (Test AUC: {final_auc:.4f})")
    print(f"{'='*50}")

    y_pred_final = final_model.predict(X_test_proc)
    y_proba_final = final_model.predict_proba(X_test_proc)[:, 1]

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_final, target_names=["No", "Yes"]))

    # Overfitting check
    y_train_proba = final_model.predict_proba(X_train_proc)[:, 1]
    train_auc = roc_auc_score(y_train, y_train_proba)
    print(f"Train AUC: {train_auc:.4f}")
    print(f"Test AUC:  {final_auc:.4f}")
    print(f"Gap:       {train_auc - final_auc:.4f} ({'OK' if (train_auc - final_auc) < 0.05 else 'WARNING: overfitting'})")

    # ── Feature importance ────────────────────────────────────────────────
    lgb_fitted = lgb_model if final_name != "Stacking Ensemble" else stacking.estimators_[0]
    if not hasattr(lgb_fitted, "feature_importances_"):
        lgb_fitted = lgb_model
        lgb_fitted.fit(X_train_proc, y_train)

    importances = lgb_fitted.feature_importances_
    n_features = min(15, len(importances))
    top_idx = np.argsort(importances)[-n_features:]

    plt.figure(figsize=(10, 6))
    plt.barh(range(n_features), importances[top_idx], color="steelblue")
    feature_labels = [
        all_feature_names[i] if i < len(all_feature_names) else f"feature_{i}"
        for i in top_idx
    ]
    plt.yticks(range(n_features), feature_labels)
    plt.xlabel("Feature Importance")
    plt.title(f"Heart Disease — Top {n_features} Features (LightGBM)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / "heart_disease_features.png"), dpi=150)
    plt.close()

    # Save
    joblib.dump(final_model, str(MODEL_DIR / "heart_disease_model.pkl"))
    joblib.dump(preprocessor, str(MODEL_DIR / "heart_disease_preprocessor.pkl"))
    col_info = {
        "binary_cols": binary_cols,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "all_columns": list(X.columns),
        "model_name": final_name,
    }
    joblib.dump(col_info, str(MODEL_DIR / "heart_disease_columns.pkl"))

    print(f"\n{'='*60}")
    print(f"FINAL: {final_name} — Test AUC = {final_auc:.4f}")
    print(f"{'='*60}")
    print(f"\nModel saved to: {MODEL_DIR / 'heart_disease_model.pkl'}")
    print("Training complete!")


if __name__ == "__main__":
    main()
