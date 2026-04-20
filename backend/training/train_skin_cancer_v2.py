"""
MediCare AI — Skin Cancer Classification (v3 — Simplified Kaggle Best)
Dataset: HAM10000 — 10,015 dermoscopy images, 7 classes
Architecture: EfficientNetB4 (380px) — single resolution, no progressive resize
Key fixes: Standard categorical cross-entropy with class_weight dict (not custom focal),
     AdamW, cosine LR, heavy augmentation, oversampling, TTA
Target: 85-90% balanced accuracy
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, balanced_accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pickle

print(f"PID: {os.getpid()}")
print(f"TensorFlow: {tf.__version__}")
print(f"GPUs: {tf.config.list_physical_devices('GPU')}")

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "ham10000"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
IMG_DIRS = [
    DATA_DIR / "HAM10000_images_part_1",
    DATA_DIR / "HAM10000_images_part_2",
]

# ── Config ─────────────────────────────────────────────────────────────────
IMG_SIZE = 300          # Good balance for B4 (native 380 is too slow)
BATCH_SIZE = 16
EPOCHS_PHASE1 = 25
EPOCHS_PHASE2 = 30
NUM_CLASSES = 7

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_LABELS = {name: i for i, name in enumerate(CLASS_NAMES)}

CLASS_FULL_NAMES = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}

print("=" * 60)
print("MediCare AI — Skin Cancer v3 (EfficientNetB4 — Kaggle Best)")
print("=" * 60)

# ── Load metadata ──────────────────────────────────────────────────────────
meta = pd.read_csv(DATA_DIR / "HAM10000_metadata.csv")
print(f"Metadata: {len(meta)} entries")
print(f"\nClass distribution:")
print(meta["dx"].value_counts())

# ── Resolve image paths ───────────────────────────────────────────────────
def find_image(image_id: str) -> str | None:
    for d in IMG_DIRS:
        p = d / f"{image_id}.jpg"
        if p.exists():
            return str(p)
    return None

meta["path"] = meta["image_id"].apply(find_image)
meta = meta.dropna(subset=["path"])
meta["label"] = meta["dx"].map(CLASS_LABELS)
print(f"\nImages found: {len(meta)}")

# ── Train/Val/Test split (BEFORE oversampling) ───────────────────────────
train_df, temp_df = train_test_split(
    meta, test_size=0.2, stratify=meta["label"], random_state=42
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42
)

# ── Oversample ONLY training set ─────────────────────────────────────────
max_train = train_df["label"].value_counts().max()
train_parts = []
for label in range(NUM_CLASSES):
    class_df = train_df[train_df["label"] == label]
    count = len(class_df)
    if count < max_train:
        extra = class_df.sample(max_train - count, replace=True, random_state=42)
        train_parts.append(pd.concat([class_df, extra]))
    else:
        train_parts.append(class_df)
train_df_balanced = pd.concat(train_parts).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\nTrain (oversampled): {len(train_df_balanced)}, Val: {len(val_df)}, Test: {len(test_df)}")
print(f"Train class distribution:")
print(train_df_balanced["label"].value_counts().sort_index())

# ── Class weights for loss (use ORIGINAL train distribution) ──────────────
# sklearn-style: n_samples / (n_classes * n_samples_class)
from sklearn.utils.class_weight import compute_class_weight
cw = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=train_df["label"].values)
class_weight_dict = dict(enumerate(cw))
print(f"\nClass weights: {dict(zip(CLASS_NAMES, [f'{w:.2f}' for w in cw]))}")

# ── Data pipeline ─────────────────────────────────────────────────────────
def make_dataset(df, augment=False, shuffle=True):
    paths = df["path"].values
    labels = df["label"].values

    def load_and_preprocess(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        if augment:
            # Heavy augmentation for dermoscopy (proven on HAM10000)
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.random_brightness(img, 0.15)
            img = tf.image.random_contrast(img, 0.85, 1.15)
            img = tf.image.random_saturation(img, 0.8, 1.2)
            img = tf.image.random_hue(img, 0.05)
            # Random 90-degree rotation
            k = tf.random.uniform([], 0, 4, dtype=tf.int32)
            img = tf.image.rot90(img, k)
            # Random zoom/crop
            crop_frac = tf.random.uniform([], 0.85, 1.0)
            crop_size = tf.cast(tf.cast(IMG_SIZE, tf.float32) * crop_frac, tf.int32)
            img = tf.image.resize_with_crop_or_pad(img, crop_size, crop_size)
            img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        img = keras.applications.efficientnet.preprocess_input(img)
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(train_df_balanced, augment=True)
val_ds = make_dataset(val_df, augment=False, shuffle=False)
test_ds = make_dataset(test_df, augment=False, shuffle=False)

# ── Build model — EfficientNetB4 (single resolution) ─────────────────────
base = keras.applications.EfficientNetB4(
    weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base.trainable = False

x = base.output
x = keras.layers.GlobalAveragePooling2D()(x)
x = keras.layers.BatchNormalization()(x)
x = keras.layers.Dropout(0.4)(x)
x = keras.layers.Dense(512, activation="relu")(x)
x = keras.layers.BatchNormalization()(x)
x = keras.layers.Dropout(0.3)(x)
output = keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = keras.Model(inputs=base.input, outputs=output)

# ── Phase 1: Frozen base ────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Phase 1: Frozen EfficientNetB4 at {IMG_SIZE}px ({EPOCHS_PHASE1} epochs)")
print(f"{'='*60}")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"],
)

print(f"Total parameters: {model.count_params():,}")
trainable_count = sum(p.numpy().size for p in model.trainable_weights)
print(f"Trainable: {trainable_count:,}")

callbacks_p1 = [
    keras.callbacks.ModelCheckpoint(
        str(MODEL_DIR / "skin_cancer_v2_checkpoint.keras"),
        monitor="val_accuracy", mode="max", save_best_only=True, verbose=1,
    ),
    keras.callbacks.EarlyStopping(
        patience=8, restore_best_weights=True, monitor="val_accuracy", mode="max"
    ),
    keras.callbacks.ReduceLROnPlateau(
        patience=3, factor=0.5, monitor="val_accuracy", mode="max", min_lr=1e-6
    ),
]

history1 = model.fit(
    train_ds, validation_data=val_ds,
    epochs=EPOCHS_PHASE1, callbacks=callbacks_p1,
    class_weight=class_weight_dict,
    verbose=1,
)

p1_best = max(history1.history.get("val_accuracy", [0]))
print(f"\nPhase 1 best val_accuracy: {p1_best:.4f}")

# ── Phase 2: Fine-tune top layers ────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Phase 2: Fine-tuning top layers ({EPOCHS_PHASE2} epochs)")
print(f"{'='*60}")

# Unfreeze top ~40% of EfficientNetB4 layers
# Keep BatchNorm frozen (critical for fine-tuning)
for layer in base.layers[-120:]:
    if not isinstance(layer, keras.layers.BatchNormalization):
        layer.trainable = True

trainable_count = sum(p.numpy().size for p in model.trainable_weights)
print(f"Trainable params after unfreeze: {trainable_count:,}")

# Cosine decay LR for phase 2
total_steps = len(train_ds) * EPOCHS_PHASE2
cosine_lr = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=3e-5,
    decay_steps=total_steps,
    alpha=1e-7,
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=cosine_lr),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"],
)

callbacks_p2 = [
    keras.callbacks.ModelCheckpoint(
        str(MODEL_DIR / "skin_cancer_v2_checkpoint.keras"),
        monitor="val_accuracy", mode="max", save_best_only=True, verbose=1,
    ),
    keras.callbacks.EarlyStopping(
        patience=10, restore_best_weights=True, monitor="val_accuracy", mode="max"
    ),
]

history2 = model.fit(
    train_ds, validation_data=val_ds,
    epochs=EPOCHS_PHASE2, callbacks=callbacks_p2,
    class_weight=class_weight_dict,
    verbose=1,
)

# ── Test-Time Augmentation (TTA x8) ─────────────────────────────────────
print(f"\n{'='*60}")
print("Evaluating with TTA (8 augmentations)...")
print(f"{'='*60}")

# Base prediction
y_pred_probs = model.predict(test_ds, verbose=0)

# TTA predictions (using augmented data pipeline)
tta_preds = [y_pred_probs]
for i in range(7):
    tta_ds = make_dataset(test_df, augment=True, shuffle=False)
    tta_pred = model.predict(tta_ds, verbose=0)
    tta_preds.append(tta_pred)

y_pred_probs_tta = np.mean(tta_preds, axis=0)
y_pred_tta = np.argmax(y_pred_probs_tta, axis=1)
y_true = test_df["label"].values

# Metrics
test_acc = np.mean(y_pred_tta == y_true)
balanced_acc = balanced_accuracy_score(y_true, y_pred_tta)
macro_f1 = f1_score(y_true, y_pred_tta, average="macro")
weighted_f1 = f1_score(y_true, y_pred_tta, average="weighted")

print(f"\nTest Accuracy:      {test_acc:.4f}")
print(f"Balanced Accuracy:  {balanced_acc:.4f}")
print(f"Macro F1:           {macro_f1:.4f}")
print(f"Weighted F1:        {weighted_f1:.4f}")

print(f"\nClassification Report (with TTA):")
print(classification_report(y_true, y_pred_tta, target_names=CLASS_NAMES, digits=3))

cm = confusion_matrix(y_true, y_pred_tta)
print("Confusion Matrix:")
print(cm)

# Overfitting check
train_ds_eval = make_dataset(train_df_balanced, augment=False, shuffle=False)
train_loss, train_acc = model.evaluate(train_ds_eval, verbose=0)
print(f"\nTrain Accuracy: {train_acc:.4f}")
print(f"Test Accuracy:  {test_acc:.4f}")
print(f"Gap:            {train_acc - test_acc:.4f}")

# ── Save model + metadata ─────────────────────────────────────────────────
model.save(MODEL_DIR / "skin_cancer_v2_model.keras")
print(f"\nModel saved to: {MODEL_DIR / 'skin_cancer_v2_model.keras'}")

with open(MODEL_DIR / "skin_cancer_v2_classes.pkl", "wb") as f:
    pickle.dump({
        "class_names": CLASS_NAMES,
        "class_full_names": CLASS_FULL_NAMES,
        "test_accuracy": test_acc,
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "train_accuracy": train_acc,
        "img_size": IMG_SIZE,
        "architecture": "EfficientNetB4",
    }, f)

# ── Plots ──────────────────────────────────────────────────────────────────
acc1 = history1.history.get("accuracy", [])
acc2 = history2.history.get("accuracy", [])
val_acc1 = history1.history.get("val_accuracy", [])
val_acc2 = history2.history.get("val_accuracy", [])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(acc1 + acc2, label="Train")
axes[0].plot(val_acc1 + val_acc2, label="Val")
axes[0].axvline(x=len(acc1) - 0.5, color="gray", linestyle="--", alpha=0.5, label="Phase 2 start")
axes[0].set_title("Skin Cancer v3 — Accuracy (EfficientNetB4)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

per_class_acc = cm.diagonal() / cm.sum(axis=1)
bars = axes[1].barh(
    [f"{n} ({CLASS_FULL_NAMES[n][:12]})" for n in CLASS_NAMES],
    per_class_acc,
    color=["#ef4444" if n in ("mel", "bcc", "akiec") else "#10b981" for n in CLASS_NAMES],
)
axes[1].set_xlim(0, 1)
axes[1].set_title("Per-class Accuracy (with TTA)")
axes[1].set_xlabel("Accuracy")
for bar, acc in zip(bars, per_class_acc):
    axes[1].text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                 f"{acc:.1%}", va="center", fontsize=9)
axes[1].grid(alpha=0.3, axis="x")

plt.tight_layout()
plt.savefig(MODEL_DIR / "skin_cancer_v2_history.png", dpi=150)
print(f"Plot saved to: {MODEL_DIR / 'skin_cancer_v2_history.png'}")

print(f"\n{'='*60}")
print(f"FINAL: Test Accuracy = {test_acc:.4f} | Balanced = {balanced_acc:.4f} | F1 = {macro_f1:.4f}")
print(f"{'='*60}")
print("Training complete!")
