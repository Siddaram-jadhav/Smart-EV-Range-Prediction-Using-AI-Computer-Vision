"""Train a MobileNetV2 transfer-learning CNN for road surface classification.

Classes (explicit alphabetical order): ["Normal", "Rough", "Smooth"]
Preprocessing is embedded inside the model graph (Rescaling 1/127.5, offset -1.0)
so training and inference are guaranteed to match identically.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset" / "road_images"
MODELS_DIR = ROOT / "models"
KERAS_MODEL_PATH = MODELS_DIR / "road_model.keras"
H5_MODEL_PATH = MODELS_DIR / "road_model.h5"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
METRICS_PATH = MODELS_DIR / "road_metrics.json"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["Normal", "Rough", "Smooth"]
SEED = 42

DARK_BG = "#0f1f19"
CARD_BG = "#162b23"
ACCENT = "#2df598"
ACCENT2 = "#4dc9ff"
WARN = "#ff6b6b"
TEXT = "#eef5f1"


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def gather_image_paths() -> tuple[list[str], list[int]]:
    paths: list[str] = []
    labels: list[int] = []
    for idx, cls in enumerate(CLASS_NAMES):
        cls_dir = DATA_DIR / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        files = sorted(
            p for p in cls_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.stat().st_size > 1000
        )
        for p in files:
            paths.append(str(p))
            labels.append(idx)
    return paths, labels


def decode_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32)  # [0, 255]; model rescales to [-1, 1]
    return img, label


def build_dataset(paths: list[str], labels: list[int], shuffle: bool = False) -> tf.data.Dataset:
    one_hot = tf.one_hot(labels, depth=len(CLASS_NAMES))
    ds = tf.data.Dataset.from_tensor_slices((paths, one_hot))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(num_classes: int) -> tuple[keras.Model, keras.Model]:
    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="road_image")

    # Gentle, texture-preserving augmentation active only during training
    aug = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.03),
            layers.RandomZoom(0.06),
            layers.RandomTranslation(0.04, 0.04),
        ],
        name="data_augmentation",
    )(inputs)

    # MobileNetV2 expects inputs in [-1, 1]
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(aug)

    base = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.45, name="drop1")(x)
    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(1e-3),
        name="fc1",
    )(x)
    x = layers.Dropout(0.30, name="drop2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="road_class_probs")(x)

    model = keras.Model(inputs, outputs, name="DriveSenseEV_RoadCNN")
    return model, base


def save_training_curves(history: dict[str, list[float]], fine_tune_epoch: int) -> None:
    epochs = range(1, len(history["accuracy"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=130)
    fig.patch.set_facecolor(DARK_BG)
    for ax in (ax1, ax2):
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=TEXT, labelsize=8.5)
        for s in ax.spines.values():
            s.set_color("#274739")
        ax.grid(color="#213d31", linestyle="--", linewidth=0.6, alpha=0.7)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)

    ax1.plot(epochs, history["accuracy"], color=ACCENT, linewidth=2, label="Train Accuracy")
    ax1.plot(epochs, history["val_accuracy"], color=ACCENT2, linewidth=2, label="Val Accuracy")
    if fine_tune_epoch > 0:
        ax1.axvline(fine_tune_epoch + 0.5, color="#f5b942", linestyle=":", linewidth=1.4, label="Fine-Tuning Start")
    ax1.set_title("Road CNN Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(facecolor=CARD_BG, edgecolor="#274739", labelcolor=TEXT, fontsize=8)

    ax2.plot(epochs, history["loss"], color=ACCENT, linewidth=2, label="Train Loss")
    ax2.plot(epochs, history["val_loss"], color=WARN, linewidth=2, label="Val Loss")
    if fine_tune_epoch > 0:
        ax2.axvline(fine_tune_epoch + 0.5, color="#f5b942", linestyle=":", linewidth=1.4, label="Fine-Tuning Start")
    ax2.set_title("Road CNN Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Categorical Crossentropy (smoothed)")
    ax2.legend(facecolor=CARD_BG, edgecolor="#274739", labelcolor=TEXT, fontsize=8)

    fig.tight_layout()
    fig.savefig(MODELS_DIR / "road_training_curves.png", facecolor=DARK_BG)
    plt.close(fig)


def save_confusion_matrix(cm: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.5), dpi=130)
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)
    im = ax.imshow(cm, cmap="YlGn")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, color=TEXT, fontsize=9.5)
    ax.set_yticklabels(CLASS_NAMES, color=TEXT, fontsize=9.5)
    ax.set_xlabel("Predicted Class", color=TEXT)
    ax.set_ylabel("True Class", color=TEXT)
    ax.set_title("Road Surface Confusion Matrix (Test Set)", color=TEXT, pad=10)
    for s in ax.spines.values():
        s.set_color("#274739")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="#0b1812" if cm[i, j] > thresh else TEXT,
                fontsize=12, fontweight="bold",
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=TEXT)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT)
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "road_confusion_matrix.png", facecolor=DARK_BG)
    plt.close(fig)


def main() -> None:
    set_seeds()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    paths, labels = gather_image_paths()
    print(f"Found {len(paths)} road images across {CLASS_NAMES}")
    for idx, cls in enumerate(CLASS_NAMES):
        print(f"  {cls}: {sum(1 for l in labels if l == idx)}")

    # Stratified split: 75% train, 15% val, 10% test
    p_train, p_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=0.25, stratify=labels, random_state=SEED
    )
    p_val, p_test, y_val, y_test = train_test_split(
        p_temp, y_temp, test_size=0.40, stratify=y_temp, random_state=SEED
    )
    print(f"Split: train={len(p_train)}, val={len(p_val)}, test={len(p_test)}")

    ds_train = build_dataset(p_train, y_train, shuffle=True)
    ds_val = build_dataset(p_val, y_val, shuffle=False)
    ds_test = build_dataset(p_test, y_test, shuffle=False)

    # Balanced class weights
    total = len(y_train)
    class_weight = {
        idx: total / (len(CLASS_NAMES) * max(1, sum(1 for l in y_train if l == idx)))
        for idx in range(len(CLASS_NAMES))
    }

    t0 = time.time()
    model, base = build_model(len(CLASS_NAMES))

    # Phase 1: Train classification head
    print("\n=== Phase 1: Training MobileNetV2 classification head ===")
    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.06)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=8e-4),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    cb_p1 = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]
    h1 = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=14,
        class_weight=class_weight,
        callbacks=cb_p1,
        verbose=2,
    )
    p1_epochs = len(h1.history["accuracy"])
    p1_val_loss = float(model.evaluate(ds_val, verbose=0)[0])
    p1_weights = model.get_weights()

    # Phase 2: Gentle fine-tuning of top 25 MobileNetV2 layers (BN layers frozen)
    print("\n=== Phase 2: Fine-tuning top 25 MobileNetV2 layers ===")
    base.trainable = True
    for layer in base.layers[:-25]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=3e-5),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    cb_p2 = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]
    h2 = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=12,
        class_weight=class_weight,
        callbacks=cb_p2,
        verbose=2,
    )
    p2_val_loss = float(model.evaluate(ds_val, verbose=0)[0])
    if p2_val_loss > p1_val_loss:
        print(f"Phase 1 val_loss ({p1_val_loss:.4f}) beat Phase 2 ({p2_val_loss:.4f}); keeping Phase 1 weights.")
        model.set_weights(p1_weights)
    else:
        print(f"Phase 2 improved val_loss: {p1_val_loss:.4f} -> {p2_val_loss:.4f}")

    train_seconds = round(time.time() - t0, 1)

    # Combine history
    full_hist = {
        k: [float(v) for v in (h1.history[k] + h2.history[k])]
        for k in ("accuracy", "val_accuracy", "loss", "val_loss")
    }

    # Evaluate on held-out test set
    print("\n=== Evaluating on held-out test set ===")
    y_probs = model.predict(ds_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    y_true = np.array(y_test)

    acc = float(np.mean(y_pred == y_true))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)

    print(f"Test Accuracy: {acc * 100:.2f}% | Macro F1: {f1 * 100:.2f}% | Time: {train_seconds}s")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))

    # Measure single-image inference latency (warm)
    dummy = np.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)
    _ = model.predict(dummy, verbose=0)
    t_inf = time.time()
    for _ in range(5):
        _ = model.predict(dummy, verbose=0)
    avg_inf_ms = round(((time.time() - t_inf) / 5.0) * 1000.0, 1)

    # Save model (modern .keras format) + class names
    model.save(KERAS_MODEL_PATH)
    # Remove stale legacy .h5 if Keras 3 cannot serialize custom layers to HDF5
    if H5_MODEL_PATH.exists():
        try:
            H5_MODEL_PATH.unlink()
        except Exception:
            pass
    CLASS_NAMES_PATH.write_text(json.dumps(CLASS_NAMES, indent=2), encoding="utf-8")

    save_training_curves(full_hist, fine_tune_epoch=p1_epochs)
    save_confusion_matrix(cm)

    metrics = {
        "architecture": "MobileNetV2 Transfer Learning (2-phase fine-tuning)",
        "dataset_source": "rezzzq/RSCD-1million (curated Smooth / Normal / Rough subset)",
        "input_size": list(IMG_SIZE),
        "class_names": CLASS_NAMES,
        "preprocessing": "internal Rescaling(1/127.5, offset=-1.0) expecting [0, 255] RGB",
        "total_images": len(paths),
        "train_images": len(p_train),
        "val_images": len(p_val),
        "test_images": len(p_test),
        "epochs_total": len(full_hist["accuracy"]),
        "phase1_epochs": p1_epochs,
        "train_time_s": train_seconds,
        "avg_inference_ms": avg_inf_ms,
        "test_accuracy": round(acc, 4),
        "macro_precision": round(prec, 4),
        "macro_recall": round(rec, 4),
        "macro_f1": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in CLASS_NAMES
        },
        "class_counts": {cls: sum(1 for l in labels if l == i) for i, cls in enumerate(CLASS_NAMES)},
        "history": full_hist,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved Keras model -> {KERAS_MODEL_PATH}")
    print(f"Saved Road CNN metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
