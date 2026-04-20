"""
Resume Chest X-ray v3 fine-tuning from the best saved checkpoint.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from tensorflow import keras

from backend.training.train_chest_xray import (
    EPOCHS_PHASE2,
    MODEL_DIR,
    PATHOLOGIES,
    create_dataset,
    load_data,
    weighted_bce_loss,
    compute_pos_weights,
)


def configure_phase2_trainability(model: keras.Model) -> None:
    head_layer_count = 5
    base_end = len(model.layers) - head_layer_count
    freeze_until = int(base_end * 0.6)

    for idx, layer in enumerate(model.layers):
        if idx < base_end:
            layer.trainable = idx >= freeze_until
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False
        else:
            layer.trainable = True


def main() -> None:
    print("=" * 60)
    print("MediCare AI — Chest X-ray v3 Resume (Phase 2)")
    print("=" * 60)
    print(f"TensorFlow: {tf.__version__}")
    print(f"GPUs: {tf.config.list_physical_devices('GPU')}")

    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    print("Mixed precision: float16 enabled")

    checkpoint_path = MODEL_DIR / "chest_xray_checkpoint.keras"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    df_train, df_val, df_test = load_data()
    train_ds = create_dataset(df_train, shuffle=True, augment=True)
    val_ds = create_dataset(df_val)
    test_ds = create_dataset(df_test)

    print(f"\nLoading checkpoint: {checkpoint_path}")
    model = keras.models.load_model(str(checkpoint_path), compile=False)
    configure_phase2_trainability(model)

    trainable_count = sum(1 for layer in model.layers if layer.trainable)
    print(f"Trainable layers: {trainable_count}/{len(model.layers)}")

    pos_weights = compute_pos_weights(df_train)
    loss_fn = weighted_bce_loss(pos_weights, label_smoothing=0.1)

    total_steps = len(train_ds) * EPOCHS_PHASE2
    cosine_lr = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=5e-5,
        decay_steps=total_steps,
        alpha=1e-7,
    )

    model.compile(
        optimizer=keras.optimizers.Adam(cosine_lr),
        loss=loss_fn,
        metrics=[
            keras.metrics.AUC(name="auc", multi_label=True),
            keras.metrics.BinaryAccuracy(name="acc"),
        ],
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(checkpoint_path),
            monitor="val_auc", mode="max", save_best_only=True, verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            patience=4, restore_best_weights=True, monitor="val_auc", mode="max"
        ),
    ]

    print(f"\n{'=' * 50}")
    print(f"Resume Phase 2: Fine-tuning ({EPOCHS_PHASE2} epochs)")
    print(f"{'=' * 50}")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_PHASE2,
        callbacks=callbacks,
        verbose=1,
    )

    print("\nEvaluating on test set...")
    test_results = model.evaluate(test_ds, verbose=1)
    print(f"Test Loss: {test_results[0]:.4f}")
    print(f"Test AUC:  {test_results[1]:.4f}")
    print(f"Test Acc:  {test_results[2]:.4f}")

    y_true_list, y_pred_list = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true_list.append(labels.numpy())
        y_pred_list.append(preds)
    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)

    print("\nPer-class AUC:")
    aucs = {}
    for i, pathology in enumerate(PATHOLOGIES):
        try:
            auc_score = roc_auc_score(y_true[:, i], y_pred[:, i])
            aucs[pathology] = auc_score
            print(f"  {pathology:25s}: {auc_score:.4f}")
        except ValueError:
            aucs[pathology] = 0.5
            print(f"  {pathology:25s}: N/A (single class)")
    mean_auc = np.mean(list(aucs.values()))
    print(f"\n  Mean AUC: {mean_auc:.4f}")

    train_results = model.evaluate(train_ds, verbose=0)
    print(f"\nTrain AUC: {train_results[1]:.4f}")
    print(f"Test AUC:  {test_results[1]:.4f}")
    gap = train_results[1] - test_results[1]
    print(f"Gap:       {gap:.4f} ({'OK' if gap < 0.05 else 'WARNING: possible overfitting'})")

    model.save(str(MODEL_DIR / "chest_xray_model.keras"))
    joblib.dump(PATHOLOGIES, str(MODEL_DIR / "chest_xray_pathologies.pkl"))
    print(f"\nModel saved to {MODEL_DIR / 'chest_xray_model.keras'}")

    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(h.get("auc", []), label="Train AUC")
    axes[0].plot(h.get("val_auc", []), label="Val AUC")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("AUC")
    axes[0].set_title("Chest X-ray14 v3 Resume — AUC")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(h.get("loss", []), label="Train Loss")
    axes[1].plot(h.get("val_loss", []), label="Val Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Chest X-ray14 v3 Resume — Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / "chest_xray_history.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(12, 6))
    sorted_aucs = sorted(aucs.items(), key=lambda x: x[1], reverse=True)
    names = [x[0] for x in sorted_aucs]
    values = [x[1] for x in sorted_aucs]
    colors = ["#059669" if v >= 0.8 else "#f59e0b" if v >= 0.7 else "#ef4444" for v in values]
    plt.barh(names, values, color=colors, edgecolor="black", alpha=0.8)
    plt.xlabel("AUC Score")
    plt.title(f"Chest X-ray14 v3 Resume — Per-Class AUC (Mean: {mean_auc:.4f})")
    plt.xlim(0.5, 1.0)
    plt.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / "chest_xray_per_class_auc.png"), dpi=150)
    plt.close()

    print(f"\n{'=' * 60}")
    print(f"FINAL: Mean AUC = {mean_auc:.4f}")
    print(f"{'=' * 60}")
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
