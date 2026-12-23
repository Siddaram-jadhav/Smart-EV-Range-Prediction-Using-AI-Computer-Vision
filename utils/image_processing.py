"""Road surface classification (Hybrid MobileNetV2 + OpenCV) and surface overlays."""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
HYBRID_PATH = ROOT / "models" / "road_hybrid_clf.joblib"
KERAS_MODEL_PATH = ROOT / "models" / "road_model.keras"
H5_MODEL_PATH = ROOT / "models" / "road_model.h5"
CLASS_NAMES_PATH = ROOT / "models" / "class_names.json"
DEFAULT_CLASSES = ["Normal", "Rough", "Smooth"]
IMG_SIZE = (224, 224)


@lru_cache(maxsize=1)
def _load_road_pipeline() -> dict[str, Any]:
    """Load and cache the strongest available road condition classifier."""
    import tensorflow as tf

    if HYBRID_PATH.exists():
        bundle = joblib.load(HYBRID_PATH)
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
            include_top=False,
            pooling="avg",
            weights="imagenet",
        )
        return {
            "mode": "hybrid",
            "backbone": backbone,
            "classifier": bundle["classifier"],
            "class_names": bundle["class_names"],
            "model_source": f"Hybrid MobileNetV2 + OpenCV ({bundle['classifier_name']})",
        }

    if CLASS_NAMES_PATH.exists():
        class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    else:
        class_names = DEFAULT_CLASSES

    if KERAS_MODEL_PATH.exists():
        model = tf.keras.models.load_model(KERAS_MODEL_PATH)
        model_source = KERAS_MODEL_PATH.name
    elif H5_MODEL_PATH.exists():
        model = tf.keras.models.load_model(H5_MODEL_PATH)
        model_source = H5_MODEL_PATH.name
    else:
        raise FileNotFoundError(
            "No trained road model found in models/. Run scripts/train_hybrid_road_model.py or scripts/train_road_cnn.py."
        )
    return {
        "mode": "cnn",
        "model": model,
        "class_names": class_names,
        "model_source": model_source,
    }


def _read_pil_image(uploaded_image: Any) -> Image.Image:
    if isinstance(uploaded_image, Image.Image):
        return uploaded_image.convert("RGB")
    if hasattr(uploaded_image, "seek"):
        uploaded_image.seek(0)
    return Image.open(uploaded_image).convert("RGB")


def compute_texture_metrics(pil_img: Image.Image) -> dict[str, float]:
    """Extract interpretable OpenCV road-surface texture metrics."""
    rgb = np.array(pil_img.resize((320, 240)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(laplacian.var())

    edges = cv2.Canny(gray, 70, 160)
    edge_density = float(np.mean(edges > 0) * 100.0)

    blur = cv2.GaussianBlur(gray.astype(np.float32), (9, 9), 0)
    local_var = float(np.mean(np.abs(gray.astype(np.float32) - blur)))

    roughness_score = float(
        np.clip((lap_var / 900.0) * 40.0 + (edge_density / 22.0) * 35.0 + (local_var / 22.0) * 25.0, 0.0, 100.0)
    )
    return {
        "laplacian_variance": round(lap_var, 1),
        "edge_density_pct": round(edge_density, 2),
        "texture_contrast": round(local_var, 2),
        "roughness_index": round(roughness_score, 1),
    }


def extract_rich_texture_features(pil_img: Image.Image) -> np.ndarray:
    """Extract the exact 12-d OpenCV feature vector used by the hybrid classifier."""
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


def create_surface_overlay(pil_img: Image.Image, road_type: str) -> np.ndarray:
    """Create a visual overlay highlighting road edges, cracks, and texture intensity."""
    rgb = np.array(pil_img.resize((420, 315)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    edges = cv2.Canny(enhanced, 65, 155)
    edges_dilated = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)

    gx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(mag_norm, cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(rgb, 0.68, heat_rgb, 0.32, 0)

    edge_color = {
        "Smooth": (45, 245, 152),   # Emerald
        "Normal": (245, 185, 66),   # Amber
        "Rough": (255, 92, 92),     # Coral red
    }.get(road_type, (45, 245, 152))

    blended[edges_dilated > 0] = edge_color
    return blended


def analyze_road_image(uploaded_image: Any, include_overlay: bool = True) -> dict[str, Any]:
    """Run full classification + OpenCV texture analysis on one road image."""
    import tensorflow as tf

    pil_img = _read_pil_image(uploaded_image)
    pipe = _load_road_pipeline()
    class_names = pipe["class_names"]

    resized = pil_img.resize(IMG_SIZE)
    img_array = np.asarray(resized, dtype=np.float32)

    t0 = time.perf_counter()
    if pipe["mode"] == "hybrid":
        inp = tf.keras.applications.mobilenet_v2.preprocess_input(np.expand_dims(img_array.copy(), axis=0))
        cnn_feat = pipe["backbone"].predict(inp, verbose=0)
        tex_feat = extract_rich_texture_features(pil_img).reshape(1, -1)
        probs = pipe["classifier"].predict_proba(np.hstack([cnn_feat, tex_feat]))[0]
    else:
        model = pipe["model"]
        has_internal_rescale = any("rescale" in layer.name.lower() for layer in model.layers)
        if not has_internal_rescale:
            img_array = img_array / 255.0
        probs = model.predict(np.expand_dims(img_array, axis=0), verbose=0)[0]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    pred_idx = int(np.argmax(probs))
    road_type = class_names[pred_idx]
    confidence = round(float(probs[pred_idx]) * 100.0, 2)
    prob_dict = {
        cls: round(float(p) * 100.0, 2) for cls, p in zip(class_names, probs)
    }

    texture = compute_texture_metrics(pil_img)
    result: dict[str, Any] = {
        "road_type": road_type,
        "confidence": confidence,
        "probabilities": prob_dict,
        "latency_ms": latency_ms,
        "model_source": pipe["model_source"],
        "texture": texture,
        "original": pil_img,
    }
    if include_overlay:
        result["overlay"] = create_surface_overlay(pil_img, road_type)
    return result


def get_road_condition(uploaded_image: Any) -> tuple[str, float]:
    """Backward-compatible helper returning (road_type, confidence_pct)."""
    res = analyze_road_image(uploaded_image, include_overlay=False)
    return res["road_type"], res["confidence"]


def aggregate_road_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine multiple road image predictions using probability averaging."""
    if not results:
        raise ValueError("No road image results to aggregate.")

    class_keys = list(results[0]["probabilities"].keys())
    avg_probs: dict[str, float] = {}
    for cls in class_keys:
        avg_probs[cls] = round(
            sum(r["probabilities"][cls] for r in results) / len(results), 2
        )

    final_class = max(avg_probs, key=lambda k: avg_probs[k])
    counts = {cls: sum(1 for r in results if r["road_type"] == cls) for cls in class_keys}
    avg_roughness = round(sum(r["texture"]["roughness_index"] for r in results) / len(results), 1)
    total_latency = round(sum(r["latency_ms"] for r in results), 1)

    return {
        "road_surface": final_class,
        "confidence": avg_probs[final_class],
        "probabilities": avg_probs,
        "class_counts": counts,
        "avg_roughness_index": avg_roughness,
        "total_latency_ms": total_latency,
        "image_count": len(results),
    }
