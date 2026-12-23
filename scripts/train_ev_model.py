"""Train and compare ML models for EV energy consumption & range prediction."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "dataset" / "ev_range_data.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "ev_range_model.joblib"
METRICS_PATH = MODELS_DIR / "ev_metrics.json"

NUMERIC_FEATURES = [
    "battery_capacity_kwh",
    "mass_kg",
    "cd_a",
    "speed_kmh",
    "ambient_temp_c",
    "ac_on",
    "elevation_grade_pct",
    "passenger_count",
]
CATEGORICAL_FEATURES = ["road_surface"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "energy_per_km_kwh"

DARK_BG = "#0f1f19"
CARD_BG = "#162b23"
ACCENT = "#2df598"
ACCENT2 = "#4dc9ff"
TEXT = "#eef5f1"
MUTED = "#9ab0a5"


def style_ax(ax: plt.Axes, fig: plt.Figure) -> None:
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#274739")
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    ax.grid(color="#213d31", linestyle="--", linewidth=0.6, alpha=0.7)


def main() -> None:
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_CSV}. Run scripts/prepare_datasets.py first.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_CSV)
    print(f"Loaded {len(df)} rows from {DATA_CSV}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].values
    battery_energy = (df["battery_capacity_kwh"] * (df["battery_pct"] / 100.0)).values
    true_range = df["predicted_range_km"].values

    X_train, X_test, y_train, y_test, e_train, e_test, r_train, r_test = train_test_split(
        X, y, battery_energy, true_range, test_size=0.20, random_state=42
    )

    preprocessor_sparse = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )

    candidates: dict[str, Pipeline] = {
        "Polynomial Ridge (deg=2)": Pipeline(
            [
                ("prep", preprocessor_sparse),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", preprocessor_sparse),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=180,
                        max_depth=18,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Gradient Boosting (HistGB)": Pipeline(
            [
                ("prep", preprocessor_sparse),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=350,
                        learning_rate=0.06,
                        max_depth=8,
                        min_samples_leaf=15,
                        l2_regularization=0.1,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    results: list[dict] = []
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        train_sec = round(time.time() - t0, 2)

        y_pred = np.clip(pipe.predict(X_test), 0.04, 0.80)
        range_pred = e_test / y_pred

        metrics = {
            "name": name,
            "train_time_s": train_sec,
            "energy_r2": round(float(r2_score(y_test, y_pred)), 4),
            "energy_mae_wh_km": round(float(mean_absolute_error(y_test, y_pred) * 1000.0), 2),
            "energy_rmse_wh_km": round(float(root_mean_squared_error(y_test, y_pred) * 1000.0), 2),
            "range_r2": round(float(r2_score(r_test, range_pred)), 4),
            "range_mae_km": round(float(mean_absolute_error(r_test, range_pred)), 2),
            "range_rmse_km": round(float(root_mean_squared_error(r_test, range_pred)), 2),
            "range_mape_pct": round(float(mean_absolute_percentage_error(r_test, range_pred) * 100.0), 2),
        }
        results.append(metrics)
        fitted_models[name] = pipe
        print(
            f"[{name}] energy R2={metrics['energy_r2']:.4f} | MAE={metrics['energy_mae_wh_km']:.2f} Wh/km "
            f"| range R2={metrics['range_r2']:.4f} | range MAE={metrics['range_mae_km']:.2f} km "
            f"({metrics['range_mape_pct']:.2f}%) | {train_sec}s"
        )

    best_entry = max(results, key=lambda m: m["range_r2"])
    best_name = best_entry["name"]
    best_model = fitted_models[best_name]
    print(f"\nBest model selected: {best_name} (Range R2 = {best_entry['range_r2']})")

    # Save best model bundle
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_columns": FEATURE_COLUMNS,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "target_column": TARGET_COLUMN,
        },
        MODEL_PATH,
    )

    # Permutation importance on raw input features (clean & model-agnostic)
    perm = permutation_importance(best_model, X_test, y_test, n_repeats=6, random_state=42, n_jobs=-1)
    fi_items = sorted(
        [
            {"feature": col, "importance": round(float(max(0.0, imp)), 4)}
            for col, imp in zip(FEATURE_COLUMNS, perm.importances_mean)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # Plot 1: Actual vs Predicted Range
    best_y_pred = np.clip(best_model.predict(X_test), 0.04, 0.80)
    best_range_pred = e_test / best_y_pred
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=130)
    style_ax(ax, fig)
    sample_idx = np.random.default_rng(42).choice(len(r_test), size=min(600, len(r_test)), replace=False)
    ax.scatter(r_test[sample_idx], best_range_pred[sample_idx], alpha=0.55, s=18, color=ACCENT, edgecolors="none", label="Test Samples")
    lim_max = float(max(r_test.max(), best_range_pred.max()) * 1.03)
    ax.plot([0, lim_max], [0, lim_max], color=ACCENT2, linestyle="--", linewidth=1.6, label="Ideal Prediction")
    ax.set_xlabel("Actual Range (km)")
    ax.set_ylabel("Predicted Range (km)")
    ax.set_title(f"EV Range: Actual vs Predicted ({best_name})\nR² = {best_entry['range_r2']:.4f} | MAE = {best_entry['range_mae_km']:.1f} km")
    ax.legend(facecolor=CARD_BG, edgecolor="#274739", labelcolor=TEXT, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "ev_actual_vs_predicted.png", facecolor=DARK_BG)
    plt.close(fig)

    # Plot 2: Feature Importance
    label_map = {
        "speed_kmh": "Speed (km/h)",
        "road_surface": "Road Surface",
        "elevation_grade_pct": "Terrain Grade (%)",
        "ac_on": "AC / HVAC On",
        "ambient_temp_c": "Ambient Temp (°C)",
        "mass_kg": "Vehicle Mass (kg)",
        "cd_a": "Aero Drag (Cd·A)",
        "passenger_count": "Passengers",
        "battery_capacity_kwh": "Battery Capacity (kWh)",
    }
    fi_labels = [label_map.get(x["feature"], x["feature"]) for x in fi_items][::-1]
    fi_vals = [x["importance"] for x in fi_items][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=130)
    style_ax(ax, fig)
    ax.barh(fi_labels, fi_vals, color=ACCENT, height=0.62)
    ax.set_xlabel("Permutation Importance (Δ R²)")
    ax.set_title(f"Feature Importance — {best_name}")
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "ev_feature_importance.png", facecolor=DARK_BG)
    plt.close(fig)

    # Plot 3: Model comparison
    names = [m["name"].replace(" (deg=2)", "\n(deg=2)").replace(" (HistGB)", "\n(HistGB)") for m in results]
    maes = [m["range_mae_km"] for m in results]
    r2s = [m["range_r2"] for m in results]
    fig, ax1 = plt.subplots(figsize=(6.4, 4.2), dpi=130)
    style_ax(ax1, fig)
    bars = ax1.bar(names, r2s, color=[ACCENT2 if m["name"] != best_name else ACCENT for m in results], width=0.52)
    ax1.set_ylim(max(0.0, min(r2s) - 0.08), 1.02)
    ax1.set_ylabel("Range Prediction R² Score")
    ax1.set_title("EV Model Comparison (Higher R² is Better)")
    for bar, r2v, maev in zip(bars, r2s, maes):
        ax1.text(bar.get_x() + bar.get_width() / 2, r2v + 0.008, f"R²={r2v:.3f}\nMAE={maev:.1f} km", ha="center", va="bottom", color=TEXT, fontsize=8.2)
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "ev_model_comparison.png", facecolor=DARK_BG)
    plt.close(fig)

    summary = {
        "best_model": best_name,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_metrics": best_entry,
        "all_models": results,
        "feature_importance": fi_items,
        "road_surface_distribution": df["road_surface"].value_counts().to_dict(),
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved EV model -> {MODEL_PATH}")
    print(f"Saved EV metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
