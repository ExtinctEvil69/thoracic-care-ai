"""
MediCare AI — Skin Cancer Risk Assessment Training (v2 - Kaggle optimized)
Model: EfficientNetB0 feature extractor + Isolation Forest + Autoencoder
Dataset: SIIM-ISIC Melanoma (15k train dermoscopy images)
Key improvements:
  - Use ALL 15k training images (not 5k subset)
  - Add reconstruction-error autoencoder for better anomaly scoring
  - Combine Isolation Forest + Autoencoder scores for robust risk
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ── Config ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "archive (8)"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42
MAX_TRAIN_IMAGES = 15000  # Use all training images


def load_images_from_dir(img_dir, max_images=None):
    paths = []
    for f in sorted(img_dir.iterdir()):
        if f.suffix.lower() in (".png", ".jpg", ".jpeg"):
            paths.append(str(f))
            if max_images and len(paths) >= max_images:
                break
    return paths


def create_feature_extractor():
    base = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling="avg",
    )
    base.trainable = False
    return base


def extract_features(model, image_paths):
    def parse_image(path):
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=3)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        img = keras.applications.efficientnet.preprocess_input(img)
        return img

    ds = tf.data.Dataset.from_tensor_slices(image_paths)
    ds = ds.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    features = model.predict(ds, verbose=1)
    return features


def build_autoencoder(input_dim, encoding_dim=128):
    """Simple autoencoder for reconstruction-based anomaly detection."""
    encoder_input = keras.Input(shape=(input_dim,))
    x = keras.layers.Dense(512, activation="relu")(encoder_input)
    x = keras.layers.Dropout(0.2)(x)
    x = keras.layers.Dense(256, activation="relu")(x)
    x = keras.layers.Dense(encoding_dim, activation="relu")(x)

    x = keras.layers.Dense(256, activation="relu")(x)
    x = keras.layers.Dropout(0.2)(x)
    x = keras.layers.Dense(512, activation="relu")(x)
    decoder_output = keras.layers.Dense(input_dim, activation="linear")(x)

    autoencoder = keras.Model(encoder_input, decoder_output)
    return autoencoder


def main():
    print("=" * 60)
    print("MediCare AI — Skin Cancer Risk (v2 Full Dataset + Autoencoder)")
    print("=" * 60)

    train_dir = DATA_DIR / "train"
    if not train_dir.exists():
        print(f"ERROR: {train_dir} does not exist")
        return

    train_paths = load_images_from_dir(train_dir, max_images=MAX_TRAIN_IMAGES)
    print(f"Training images: {len(train_paths)}")

    # Feature extraction
    print("\nExtracting features with EfficientNetB0...")
    extractor = create_feature_extractor()
    train_features = extract_features(extractor, train_paths)
    print(f"Feature shape: {train_features.shape}")

    # Scale features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(train_features)

    # ── Isolation Forest ────────────────────────────────────────────────────
    print("\nTraining Isolation Forest...")
    iso_forest = IsolationForest(
        n_estimators=300,
        contamination=0.1,
        max_samples="auto",
        random_state=SEED,
        n_jobs=-1,
        verbose=1,
    )
    iso_forest.fit(features_scaled)
    iso_scores = iso_forest.decision_function(features_scaled)

    # ── Autoencoder ─────────────────────────────────────────────────────────
    print("\nTraining Autoencoder for reconstruction-based anomaly detection...")
    autoencoder = build_autoencoder(features_scaled.shape[1])
    autoencoder.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="mse",
    )
    autoencoder.fit(
        features_scaled, features_scaled,
        epochs=50,
        batch_size=256,
        validation_split=0.1,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
        ],
        verbose=1,
    )

    # Compute reconstruction errors
    reconstructed = autoencoder.predict(features_scaled, verbose=0)
    recon_errors = np.mean((features_scaled - reconstructed) ** 2, axis=1)

    print(f"\nIsolation Forest scores — min: {iso_scores.min():.4f}, max: {iso_scores.max():.4f}, "
          f"mean: {iso_scores.mean():.4f}")
    print(f"Reconstruction errors — min: {recon_errors.min():.4f}, max: {recon_errors.max():.4f}, "
          f"mean: {recon_errors.mean():.4f}")

    # ── Save models ─────────────────────────────────────────────────────────
    extractor.save(str(MODEL_DIR / "skin_cancer_extractor.keras"))
    joblib.dump(iso_forest, str(MODEL_DIR / "skin_cancer_isoforest.pkl"))
    joblib.dump(scaler, str(MODEL_DIR / "skin_cancer_scaler.pkl"))
    autoencoder.save(str(MODEL_DIR / "skin_cancer_autoencoder.keras"))

    stats = {
        "iso_score_min": float(iso_scores.min()),
        "iso_score_max": float(iso_scores.max()),
        "iso_score_mean": float(iso_scores.mean()),
        "iso_score_std": float(iso_scores.std()),
        "recon_error_mean": float(recon_errors.mean()),
        "recon_error_std": float(recon_errors.std()),
        "recon_error_p95": float(np.percentile(recon_errors, 95)),
    }
    joblib.dump(stats, str(MODEL_DIR / "skin_cancer_stats.pkl"))

    # Plot score distributions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.hist(iso_scores, bins=50, edgecolor="black", alpha=0.7, color="steelblue")
    ax1.axvline(x=0, color="red", linestyle="--", label="Decision boundary")
    ax1.set_xlabel("Isolation Forest Score")
    ax1.set_ylabel("Count")
    ax1.set_title("Anomaly Score Distribution")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.hist(recon_errors, bins=50, edgecolor="black", alpha=0.7, color="coral")
    ax2.axvline(x=stats["recon_error_p95"], color="red", linestyle="--", label="95th percentile")
    ax2.set_xlabel("Reconstruction Error")
    ax2.set_ylabel("Count")
    ax2.set_title("Autoencoder Reconstruction Error")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / "skin_cancer_scores.png"), dpi=150)
    plt.close()

    print("\nAll models saved. Training complete!")


if __name__ == "__main__":
    main()
