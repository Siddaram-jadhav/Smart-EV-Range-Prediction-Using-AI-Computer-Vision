"""Train a Hybrid MobileNetV2 + OpenCV Texture Classifier for road conditions.

Combines:
- Deep visual embeddings from MobileNetV2 (ImageNet pretrained, 1280-d)
- Interpretable OpenCV surface texture descriptors (12-d: Laplacian variance,
  multi-scale Canny edge density, Sobel gradient stats, local contrast, HSV stats,
  and normalized roughness index)

Selects the best regularized classifier via 5-fold stratified cross-validation
on train+val and reports strictly unbiased metrics on the held-out test set.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset" / "road_images"
MODELS_DIR = ROOT / "models"
HYBRID_PATH = MODELS_DIR / "road_hybrid_clf.joblib"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
METRICS_PATH = MODELS_DIR / "road_metrics.json"
OLD_METRICS_PATH = MODELS_DIR / "road_metrics.json"

CLASS_NAMES = ["Normal", "Rough", "Smooth"]
IMG_SIZE = (224, 224)
SEED = 42

DARK_BG = "#0f1f19"
CARD_BG = "#162b23"
ACCENT = "#2df598"
ACCENT2 = "#4dc9ff"
TEXT = "#eef5f1"


def extract_rich_texture_features(pil_img: Image.Image) -> np.ndarray:
    """Extract 12 interpretable OpenCV surface roughness & color features."""
    rgb = np.array(pil_img.resize((320, 240)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap.var())
    lap_abs_mean = float(np.mean(np.abs(lap)))

    edges_low = float(np.mean(cv2.Canny(gray, 50, 120) > 0) * 100.0)
    edges_high = float(np.mean(cv2.Canny(gray, 110, 210) > 0) * 100.0)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    sobel_mean = float(np.mean(mag))
    sobel_std = float(np.std(mag))

    blur = cv2.GaussianBlur(gray.astype(np.float32), (9, 9), 0)
    local_var = float(np.mean(np.abs(gray.astype(np.float32) - blur)))

    roughness_idx = float(
        np.clip((lap_var / 900.0) * 40.0 + (edges_low / 22.0) * 35.0 + (local_var / 22.0) * 25.0, 0.0, 100.0)
    )

    h_std = float(np.std(hsv[:, :, 0]))
    s_mean = float(np.mean(hsv[:, :, 1]))
    s_std = float(np.std(hsv[:, :, 1]))
    v_std = float(np.std(hsv[:, :, 2]))

    return np.array(
        [
            np.log1p(lap_var),
            lap_abs_mean,
            edges_low,
            edges_high,
            sobel_mean,
            sobel_std,
            local_var,
            roughness_idx,
            h_std,
            s_mean,
            s_std,
            v_std,
        ],
        dtype=np.float32,
    )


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
                color=TEXT if cm[i, j] > thresh else "#10241b",
                fontsize=12, fontweight="bold",
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=TEXT)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT)
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "road_confusion_matrix.png", facecolor=DARK_BG)
    plt.close(fig)


def save_comparison_chart(cv_results: list[dict], best_name: str) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=130)
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT, labelsize=8.5)
    for s in ax.spines.values():
        s.set_color("#274739")
    ax.grid(color="#213d31", linestyle="--", linewidth=0.6, alpha=0.7)

    names = [r["name"] for r in cv_results]
    scores = [r["cv_acc"] * 100.0 for r in cv_results]
    colors = [ACCENT if r["name"] == best_name else ACCENT2 for r in cv_results]
    bars = ax.barh(names[::-1], scores[::-1], color=colors[::-1], height=0.58)
    ax.set_xlim(40, max(scores) + 10)
    ax.set_xlabel("5-Fold Stratified CV Accuracy (%)", color=TEXT)
    ax.set_title("Road Condition Classifier Comparison", color=TEXT)
    for bar, sc in zip(bars, scores[::-1]):
        ax.text(sc + 0.6, bar.get_y() + bar.get_height() / 2, f"{sc:.1f}%", va="center", color=TEXT, fontsize=9)
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "road_model_comparison.png", facecolor=DARK_BG)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Preserve CNN training history curves if available
    prev_history = None
    prev_p1_epochs = 0
    if OLD_METRICS_PATH.exists():
        try:
            old_m = json.loads(OLD_METRICS_PATH.read_text(encoding="utf-8"))
            prev_history = old_m.get("history")
            prev_p1_epochs = old_m.get("phase1_epochs", 0)
        except Exception:
            pass

    paths, labels = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        cls_dir = DATA_DIR / cls
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.stat().st_size > 1000:
                paths.append(str(p))
                labels.append(idx)

    y = np.array(labels)
    print(f"Extracting MobileNetV2 + OpenCV texture features for {len(paths)} images...")
    pil_images = [Image.open(p).convert("RGB") for p in paths]
    imgs_arr = np.stack([np.asarray(im.resize(IMG_SIZE), dtype=np.float32) for im in pil_images])
    tex_feats = np.stack([extract_rich_texture_features(im) for im in pil_images])

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        pooling="avg",
        weights="imagenet",
    )
    cnn_feats = backbone.predict(
        tf.keras.applications.mobilenet_v2.preprocess_input(imgs_arr.copy()),
        batch_size=64,
        verbose=0,
    )
    X_all = np.hstack([cnn_feats, tex_feats]).astype(np.float32)
    print(f"Combined feature matrix shape: {X_all.shape} (CNN={cnn_feats.shape[1]}, OpenCV={tex_feats.shape[1]})")

    # Exact same stratified split seed as CNN training
    idx = np.arange(len(y))
    i_tr, i_tmp = train_test_split(idx, test_size=0.25, stratify=y, random_state=SEED)
    i_va, i_te = train_test_split(i_tmp, test_size=0.40, stratify=y[i_tmp], random_state=SEED)
    i_trva = np.concatenate([i_tr, i_va])

    X_trva, y_trva = X_all[i_trva], y[i_trva]
    X_test, y_test = X_all[i_te], y[i_te]

    candidates = {
        "LogReg (alpha=100)": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.01, max_iter=1500))]),
        "LogReg (alpha=33)": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.03, max_iter=1500))]),
        "LogReg (alpha=12)": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.08, max_iter=1500))]),
        "SVM-RBF (C=1.5)": Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=1.5, probability=True, random_state=SEED))]),
        "SVM-RBF (C=3.0)": Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=3.0, probability=True, random_state=SEED))]),
        "SVM-RBF (C=5.0)": Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=5.0, probability=True, random_state=SEED))]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = []
    print("\n=== 5-Fold Stratified CV on Train+Val (972 images) ===")
    for name, pipe in candidates.items():
        scores = cross_val_score(pipe, X_trva, y_trva, cv=cv, scoring="accuracy", n_jobs=-1)
        mean_acc = float(scores.mean())
        cv_results.append({"name": name, "cv_acc": round(mean_acc, 4), "cv_std": round(float(scores.std()), 4)})
        print(f"  {name:22s}: CV Acc = {mean_acc*100:.2f}% ± {scores.std()*100:.2f}%")

    best_entry = max(cv_results, key=lambda r: r["cv_acc"])
    best_name = best_entry["name"]
    best_pipe = candidates[best_name]
    best_pipe.fit(X_trva, y_trva)

    y_pred = best_pipe.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)

    print(f"\nSelected: {best_name} (CV={best_entry['cv_acc']*100:.2f}%)")
    print(f"Held-Out Test Accuracy: {acc*100:.2f}% | Macro F1: {f1*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, zero_division=0))

    # Measure inference latency (backbone + texture + classifier)
    sample_arr = tf.keras.applications.mobilenet_v2.preprocess_input(imgs_arr[:1].copy())
    _ = backbone.predict(sample_arr, verbose=0)
    t_inf = time.time()
    for _ in range(5):
        f_c = backbone.predict(sample_arr, verbose=0)
        f_t = extract_rich_texture_features(pil_images[0]).reshape(1, -1)
        _ = best_pipe.predict_proba(np.hstack([f_c, f_t]))
    avg_inf_ms = round(((time.time() - t_inf) / 5.0) * 1000.0, 1)

    joblib.dump(
        {
            "classifier": best_pipe,
            "classifier_name": best_name,
            "class_names": CLASS_NAMES,
            "cnn_dim": int(cnn_feats.shape[1]),
            "texture_dim": int(tex_feats.shape[1]),
            "img_size": IMG_SIZE,
        },
        HYBRID_PATH,
    )
    CLASS_NAMES_PATH.write_text(json.dumps(CLASS_NAMES, indent=2), encoding="utf-8")

    save_confusion_matrix(cm)
    save_comparison_chart(cv_results, best_name)

    metrics = {
        "architecture": f"Hybrid MobileNetV2 (1280-d) + OpenCV Texture (12-d) -> {best_name}",
        "dataset_source": "rezzzq/RSCD-1million (curated Smooth / Normal / Rough subset)",
        "input_size": list(IMG_SIZE),
        "class_names": CLASS_NAMES,
        "preprocessing": "MobileNetV2 preprocess_input + 12 OpenCV texture/HSV descriptors",
        "total_images": len(paths),
        "train_images": int(len(i_trva)),
        "val_images": 0,
        "test_images": int(len(i_te)),
        "cv_folds": 5,
        "cv_accuracy": best_entry["cv_acc"],
        "cv_results": cv_results,
        "train_time_s": round(time.time() - t0, 1),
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
        "class_counts": {cls: int(np.sum(y == i)) for i, cls in enumerate(CLASS_NAMES)},
        "phase1_epochs": prev_p1_epochs,
        "history": prev_history,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved Hybrid Road model -> {HYBRID_PATH}")
    print(f"Saved updated Road metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
