"""
MediCare AI — Pneumonia Detection (v3 — Kaggle Best)
Model: ResNet50 (Transfer Learning) — top Kaggle: 95-97%
Dataset: Chest X-ray (pre-split, binary: NORMAL vs PNEUMONIA)
Key: ResNet50 (proven best for binary chest X-ray), label smoothing,
     class weights, moderate augmentation, cosine LR, 2-phase training
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.utils.class_weight import compute_class_weight

print(f"PID: {os.getpid()}")
print(f"TensorFlow: {tf.__version__}")

# ── Config ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "pneumonia_chest_xray"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_PHASE1 = 15
EPOCHS_PHASE2 = 15
SEED = 42
LABEL_SMOOTHING = 0.05

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def load_split(split_dir):
    paths, labels = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            continue
        for f in cls_dir.iterdir():
            if f.suffix.lower() in (".png", ".jpg", ".jpeg"):
                paths.append(str(f))
                labels.append(idx)
    return np.array(paths), np.array(labels)


def create_dataset(paths, labels, augment=False):
    def parse_image(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        # ResNet50 preprocessing (caffe-style: BGR, mean subtraction)
        img = keras.applications.resnet50.preprocess_input(img)
        return img, label

    def augment_image(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, 0.08)
        img = tf.image.random_contrast(img, 0.9, 1.1)
        # Random zoom
        crop_frac = tf.random.uniform([], 0.88, 1.0)
        crop_size = tf.cast(tf.cast(IMG_SIZE, tf.float32) * crop_frac, tf.int32)
        img = tf.image.resize_with_crop_or_pad(img, crop_size, crop_size)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if augment:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model():
    """ResNet50 — Kaggle-proven best for binary pneumonia detection."""
    base = keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base.trainable = False

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dense(256, activation="relu",
                           kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = keras.layers.Dropout(0.5)(x)
    x = keras.layers.Dense(64, activation="relu",
                           kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    return model, base


def plot_roc(y_true, y_probs, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2,
             label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Pneumonia Detection — ROC Curve (ResNet50)")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"ROC curve saved to {save_path}")


def plot_history(history1, history2, save_path):
    acc = history1.history["accuracy"] + history2.history["accuracy"]
    val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
    loss = history1.history["loss"] + history2.history["loss"]
    val_loss = history1.history["val_loss"] + history2.history["val_loss"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(acc, label="Train Accuracy")
    ax1.plot(val_acc, label="Val Accuracy")
    ax1.axvline(x=len(history1.history["accuracy"]) - 1, color="gray",
                linestyle="--", alpha=0.5, label="Fine-tune start")
    ax1.set_title("Pneumonia v3 — Accuracy (ResNet50)")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(loss, label="Train Loss")
    ax2.plot(val_loss, label="Val Loss")
    ax2.axvline(x=len(history1.history["loss"]) - 1, color="gray",
                linestyle="--", alpha=0.5, label="Fine-tune start")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training history saved to {save_path}")


def main():
    print("=" * 60)
    print("MediCare AI — Pneumonia Detection v3 (ResNet50)")
    print("=" * 60)

    X_train, y_train = load_split(DATA_DIR / "train")
    X_val, y_val = load_split(DATA_DIR / "val")
    X_test, y_test = load_split(DATA_DIR / "test")

    print(f"Train: {len(X_train)} (NORMAL: {(y_train==0).sum()}, PNEUMONIA: {(y_train==1).sum()})")
    print(f"Val:   {len(X_val)}")
    print(f"Test:  {len(X_test)}")

    # Class weights (pneumonia is overrepresented in train)
    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    class_weights = {0: cw[0], 1: cw[1]}
    print(f"Class weights: {class_weights}")

    train_ds = create_dataset(X_train, y_train, augment=True)
    val_ds = create_dataset(X_val, y_val)
    test_ds = create_dataset(X_test, y_test)

    model, base = build_model()

    model_path = str(MODEL_DIR / "pneumonia_model.keras")
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=7, restore_best_weights=True, verbose=1
        ),
    ]

    # Phase 1: Frozen base
    print(f"\n{'='*50}")
    print(f"Phase 1: Frozen ResNet50 ({EPOCHS_PHASE1} epochs)")
    print(f"{'='*50}")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    history1 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=EPOCHS_PHASE1, class_weight=class_weights, callbacks=callbacks,
    )

    # Phase 2: Fine-tune
    print(f"\n{'='*50}")
    print(f"Phase 2: Fine-tuning ({EPOCHS_PHASE2} epochs)")
    print(f"{'='*50}")

    base.trainable = True
    # Freeze first 60% + BatchNorm
    freeze_until = int(len(base.layers) * 0.6)
    for layer in base.layers[:freeze_until]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False

    trainable_count = sum(1 for l in base.layers if l.trainable)
    print(f"Fine-tuning {trainable_count}/{len(base.layers)} base layers")

    # Cosine decay
    total_steps = len(train_ds) * EPOCHS_PHASE2
    cosine_lr = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-4,
        decay_steps=total_steps,
        alpha=1e-7,
    )

    model.compile(
        optimizer=keras.optimizers.Adam(cosine_lr),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    # Phase 2 callbacks: no ReduceLROnPlateau (conflicts with CosineDecay)
    callbacks_p2 = [
        keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=7, restore_best_weights=True, verbose=1
        ),
    ]
    history2 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=EPOCHS_PHASE2, class_weight=class_weights, callbacks=callbacks_p2,
    )

    # Evaluate
    print("\n--- Evaluation on test set ---")
    best_model = keras.models.load_model(model_path)
    test_loss, test_acc = best_model.evaluate(test_ds)
    print(f"\nTest Accuracy: {test_acc:.4f}")

    y_probs = best_model.predict(test_ds).flatten()
    y_pred = (y_probs > 0.5).astype(int)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=3))
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # Overfitting check
    train_loss, train_acc = best_model.evaluate(train_ds, verbose=0)
    print(f"\nTrain Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy:  {test_acc:.4f}")
    print(f"Gap:            {train_acc - test_acc:.4f}")

    plot_roc(y_test, y_probs, str(MODEL_DIR / "pneumonia_roc.png"))
    plot_history(history1, history2, str(MODEL_DIR / "pneumonia_history.png"))

    print(f"\n{'='*60}")
    print(f"FINAL: Test Accuracy = {test_acc:.4f}")
    print(f"{'='*60}")
    print(f"\nModel saved to: {model_path}")
    print("Training complete!")


if __name__ == "__main__":
    main()
