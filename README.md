# ⚡ DriveSenseEV — Smart EV Range Prediction Using AI & Computer Vision

## 🚀 Live Demo

**Try DriveSenseEV Online:**

[🌐 Open Live Application](https://drivesenseev.streamlit.app)

## 💻 Source Code

[GitHub Repository](https://github.com/Siddaram-jadhav/Smart-EV-Range-Prediction-Using-AI-Computer-Vision)

DriveSenseEV analyzes road surface imagery using **MobileNetV2 Deep Learning + OpenCV texture analysis** and feeds the detected surface condition (`Smooth`, `Normal`, `Rough`) into a **trained Gradient Boosting EV range engine** to deliver realistic range estimates, optimal cruising speed, trip feasibility checks, and DC fast-charging recommendations.

---

## Key Features
- **Road Surface Classification (Hybrid Vision):** Combines 1,280-d **MobileNetV2** (ImageNet) deep embeddings with 12-d **OpenCV** texture/edge/HSV descriptors (`Laplacian`, `Canny`, `Sobel`, roughness index) to classify `Smooth`, `Normal`, and `Rough` roads.
- **OpenCV Defect & Texture Overlay:** Visualizes Sobel gradient heatmaps and Canny edge density alongside probability breakdowns per uploaded image.
- **ML-Powered EV Range Engine:** Trained on **8,000 physics-grounded EV telemetry records** across 9 EV profiles (Tata Tiago/Punch/Nexon EV, Mahindra XUV400 Pro, MG ZS EV, BYD Atto 3, Tesla Model 3 RWD, Hyundai Ioniq 5, and Standard 50 kWh EV).
- **Interactive Plotly Dashboard:** Dark forest-emerald EV theme with Speed vs Range, Energy Consumption (Wh/km U-curve), and Road Surface Impact comparison charts.
- **Trip Feasibility & Fast-Charging Planner:** Flags whether a trip is possible, computes max safe cruising speed, energy deficit, recommended stops, charge time (60 kW / 120 kW DC), estimated cost (₹), highway corridor stops, and interactive station map.
- **1-Click Built-in Demo Samples:** Includes real sample road images from `dataset/samples/` for instant testing without hunting for photos.

---

## Datasets
1. **Road Surface Images (`dataset/road_images/`):** Curated balanced subset of **1,080 real road surface images** (`360 Smooth`, `360 Normal`, `360 Rough`) downloaded from [`rezzzq/RSCD-1million`](https://huggingface.co/datasets/rezzzq/RSCD-1million) on Hugging Face. Source metadata is stored in `dataset/road_images_manifest.csv`.
2. **EV Range & Energy Telemetry (`dataset/ev_range_data.csv`):** **8,000 records** generated from vehicle dynamics physics (aerodynamic drag, rolling resistance, road roughness multipliers, drivetrain/regen efficiency, HVAC load, ambient temperature derating, terrain grade, and passenger mass).

---

## Verified Model Performance

### 1. Road Surface Classifier (`models/road_hybrid_clf.joblib`)
- **Architecture:** Hybrid MobileNetV2 (1,280-d) + OpenCV Texture/HSV (12-d) → `SVM-RBF (C=1.5)`
- **5-Fold Stratified CV Accuracy (972 train+val images):** **68.51% ± 4.27%**
- **Held-Out Test Accuracy (108 unseen images):** **61.11%** (Macro F1: **60.72%**)
  - `Smooth`: 78% F1 · `Normal`: 57% F1 · `Rough`: 47% F1
- Outperformed end-to-end MobileNetV2 fine-tuning (`56.48%`–`60.19%` test accuracy; baseline saved in `models/road_model.keras` for reference).

### 2. EV Energy & Range Model (`models/ev_range_model.joblib`)
| Model | Energy R² | Energy MAE (Wh/km) | Range R² | Range MAE (km) | MAPE |
|---|---:|---:|---:|---:|---:|
| Polynomial Ridge (deg=2) | 0.9784 | 18.05 | 0.8722 | 37.08 | 11.85% |
| Random Forest | 0.9779 | 15.89 | 0.9755 | 15.28 | 7.26% |
| **Gradient Boosting (HistGB)** *(selected)* | **0.9892** | **11.18** | **0.9799** | **14.16** | **5.66%** |

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 2. (Optional) Install dependencies if setting up fresh
pip install -r requirements.txt

# 3. Launch DriveSenseEV Dashboard
streamlit run app.py
```

---

## Retraining Pipelines

```powershell
# Rebuild datasets (downloads RSCD subset + generates EV telemetry CSV)
.\venv\Scripts\python.exe scripts\prepare_datasets.py

# Train EV Range ML models & save comparison plots
.\venv\Scripts\python.exe scripts\train_ev_model.py

# Train Hybrid MobileNetV2 + OpenCV road classifier
.\venv\Scripts\python.exe scripts\train_hybrid_road_model.py

# (Optional) Train standalone end-to-end MobileNetV2 Keras CNN baseline
.\venv\Scripts\python.exe scripts\train_road_cnn.py
```

---

## Project Structure

```text
DriveSenseEV/
├── app.py                        # Modern dark-emerald Streamlit dashboard
├── requirements.txt              # Project dependencies
├── README.md                     # Documentation
├── dataset/
│   ├── ev_range_data.csv         # 8,000-row physics-grounded EV dataset
│   ├── road_images_manifest.csv  # Source sublabel manifest for road images
│   ├── road_images/              # 1,080 real RSCD images (Smooth/Normal/Rough)
│   └── samples/                  # 1-click demo samples for the UI
├── models/
│   ├── road_hybrid_clf.joblib    # Best road classifier (Hybrid MobileNetV2+OpenCV)
│   ├── road_model.keras          # End-to-end MobileNetV2 CNN baseline
│   ├── road_metrics.json         # Road evaluation metrics & CV results
│   ├── ev_range_model.joblib     # Best EV range regressor (HistGradientBoosting)
│   ├── ev_metrics.json           # EV evaluation metrics & feature importances
│   └── *.png                     # Confusion matrix, curves, & comparison plots
├── scripts/
│   ├── prepare_datasets.py
│   ├── train_ev_model.py
│   ├── train_hybrid_road_model.py
│   └── train_road_cnn.py
└── utils/
    ├── __init__.py
    ├── image_processing.py       # Vision inference + OpenCV overlays & aggregation
    ├── prediction.py             # EV range ML inference + speed curve builder
    └── charging.py               # Charging hub directory & trip stop planner
```
