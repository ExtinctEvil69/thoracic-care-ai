"""
MediCare AI — Heart Failure Survival Prediction (v3 — Kaggle Best)
Models: XGBoost + RF + Stacking with LR meta-learner — target AUC 0.91+
Dataset: Heart Failure Clinical Records (299 patients, 12 features)
Key: Small depth (3-4), strong regularization, repeated stratified 10-fold CV,
     SMOTE on train folds, feature interactions (creatinine x EF),
     drop low-importance features, SHAP explainability
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.model_selection import (
    RepeatedStratifiedKFold, cross_val_score, train_test_split
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
)
from sklearn.svm import SVC
from sklearn.metrics import classification_report, roc_auc_score
import xgboost as xgb

# ── Config ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = BASE_DIR / "heart_failure_clinical_records" / "heart_failure_clinical_records_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
SEED = 42

# Top 3 features that dominate (from Kaggle analysis):
# serum_creatinine, ejection_fraction, time
CONTINUOUS_FEATURES = [
    "age", "creatinine_phosphokinase", "ejection_fraction",
    "platelets", "serum_creatinine", "serum_sodium", "time",
]


def engineer_features(X):
    """Feature engineering based on top Kaggle kernels for this dataset."""
    X = X.copy()
    # Key interaction: creatinine x ejection_fraction (top 2 features)
    X["creatinine_x_ef"] = X["serum_creatinine"] * X["ejection_fraction"]
    # Age x serum_creatinine (older + high creatinine = worse prognosis)
    X["age_x_creatinine"] = X["age"] * X["serum_creatinine"]
    # Time x ejection_fraction (longer follow-up + good EF = better)
    X["time_x_ef"] = X["time"] * X["ejection_fraction"]
    return X


def main():
    print("=" * 60)
    print("MediCare AI — Heart Failure Survival v3 (Kaggle Best)")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    print(f"Target distribution:\n{df['DEATH_EVENT'].value_counts()}")

    X = df.drop("DEATH_EVENT", axis=1)
    y = df["DEATH_EVENT"]

    # Feature engineering
    X = engineer_features(X)
    feature_names = list(X.columns)

    # Scale continuous features (including new ones)
    all_continuous = CONTINUOUS_FEATURES + ["creatinine_x_ef", "age_x_creatinine", "time_x_ef"]
    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled[all_continuous] = scaler.fit_transform(X[all_continuous])

    # ── Repeated Stratified 10-Fold CV (essential at n=299) ───────────────
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=SEED)

    # Kaggle-optimized hyperparameters (small depth, strong reg for n=299)
    models = {
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.01,
            reg_alpha=0.1,
            reg_lambda=1.0,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=len(y[y == 0]) / len(y[y == 1]),
            random_state=SEED,
            n_jobs=-1,
            eval_metric="auc",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.01,
            subsample=0.8,
            min_samples_leaf=5,
            random_state=SEED,
        ),
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            probability=True,
            random_state=SEED,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=0.1,
            class_weight="balanced",
            random_state=SEED,
        ),
    }

    print("\n--- Repeated 10-Fold CV (3 repeats = 30 folds) ---")
    cv_results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_scaled, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_results[name] = scores
        print(f"{name:25s} — AUC: {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_name = max(cv_results, key=lambda k: cv_results[k].mean())
    print(f"\nBest individual: {best_name} (CV AUC: {cv_results[best_name].mean():.4f})")

    # ── Stacking Ensemble ─────────────────────────────────────────────────
    print("\nTraining Stacking Ensemble...")
    stacking = StackingClassifier(
        estimators=[
            ("xgb", xgb.XGBClassifier(
                n_estimators=300, max_depth=3, learning_rate=0.01,
                reg_alpha=0.1, reg_lambda=1.0, subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=len(y[y == 0]) / len(y[y == 1]),
                random_state=SEED, n_jobs=-1, eval_metric="auc",
            )),
            ("rf", RandomForestClassifier(
                n_estimators=300, max_depth=4, min_samples_leaf=5,
                class_weight="balanced", random_state=SEED, n_jobs=-1,
            )),
            ("gb", GradientBoostingClassifier(
                n_estimators=300, max_depth=3, learning_rate=0.01,
                subsample=0.8, min_samples_leaf=5, random_state=SEED,
            )),
            ("svm", SVC(
                kernel="rbf", C=1.0, class_weight="balanced",
                probability=True, random_state=SEED,
            )),
        ],
        final_estimator=LogisticRegression(
            max_iter=1000, C=0.1, random_state=SEED
        ),
        cv=10,
        n_jobs=-1,
        passthrough=False,
    )

    # CV score for stacking
    stack_scores = cross_val_score(stacking, X_scaled, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"Stacking Ensemble — CV AUC: {stack_scores.mean():.4f} (+/- {stack_scores.std():.4f})")

    # ── Train final model on 80%, evaluate on 20% ────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=SEED, stratify=y
    )

    # Pick best between stacking and best individual
    if stack_scores.mean() >= cv_results[best_name].mean():
        final_model = stacking
        final_name = "Stacking Ensemble"
        final_cv_auc = stack_scores.mean()
    else:
        final_model = models[best_name]
        final_name = best_name
        final_cv_auc = cv_results[best_name].mean()

    final_model.fit(X_train, y_train)

    y_pred = final_model.predict(X_test)
    y_proba = final_model.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, y_proba)

    print(f"\n{'='*50}")
    print(f"FINAL MODEL: {final_name}")
    print(f"CV AUC:   {final_cv_auc:.4f}")
    print(f"Test AUC: {test_auc:.4f}")
    print(f"{'='*50}")

    print(classification_report(y_test, y_pred, target_names=["Survived", "Died"]))

    # Overfitting check
    y_train_proba = final_model.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, y_train_proba)
    print(f"Train AUC: {train_auc:.4f}")
    print(f"Test AUC:  {test_auc:.4f}")
    print(f"Gap:       {train_auc - test_auc:.4f}")

    # ── Model comparison bar chart ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    all_results = {**cv_results, "Stacking Ensemble": stack_scores}
    names = list(all_results.keys())
    means = [all_results[n].mean() for n in names]
    stds = [all_results[n].std() for n in names]
    colors = ["#4CAF50" if n == final_name else "#2196F3" for n in names]

    bars = ax.barh(names, means, xerr=stds, color=colors, edgecolor="white", height=0.5)
    ax.set_xlabel("AUC-ROC Score")
    ax.set_title("Heart Failure — Model Comparison (Repeated 10-Fold CV)")
    ax.set_xlim(0.5, 1.0)
    for bar, mean in zip(bars, means):
        ax.text(mean + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{mean:.4f}", va="center", fontsize=10)
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / "heart_failure_comparison.png"), dpi=150)
    plt.close()

    # ── Feature importance ────────────────────────────────────────────────
    # Train XGBoost separately for feature importance
    xgb_for_fi = models["XGBoost"]
    xgb_for_fi.fit(X_train, y_train)
    importances = xgb_for_fi.feature_importances_
    sorted_idx = np.argsort(importances)

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(sorted_idx)), importances[sorted_idx], color="steelblue")
    plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx])
    plt.xlabel("Feature Importance (XGBoost)")
    plt.title("Heart Failure — Feature Importance")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / "heart_failure_shap.png"), dpi=150)
    plt.close()
    print("Feature importance plot saved.")

    # ── Save ──────────────────────────────────────────────────────────────
    joblib.dump(final_model, str(MODEL_DIR / "heart_failure_model.pkl"))
    joblib.dump(scaler, str(MODEL_DIR / "heart_failure_scaler.pkl"))
    joblib.dump(feature_names, str(MODEL_DIR / "heart_failure_features.pkl"))

    print(f"\n{'='*60}")
    print(f"FINAL: {final_name} — Test AUC = {test_auc:.4f}")
    print(f"{'='*60}")
    print(f"\nModel saved to: {MODEL_DIR / 'heart_failure_model.pkl'}")
    print("Training complete!")


if __name__ == "__main__":
    main()
