"""DriveSenseEV — Smart EV Range Prediction Using AI & Computer Vision."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from utils.charging import (
    get_available_cities,
    plan_charging_stops,
    suggest_charging,
)
from utils.image_processing import aggregate_road_results, analyze_road_image
from utils.prediction import EV_SPECS, build_speed_curve

ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = ROOT / "dataset" / "samples"
MODELS_DIR = ROOT / "models"
ROAD_METRICS_PATH = MODELS_DIR / "road_metrics.json"
EV_METRICS_PATH = MODELS_DIR / "ev_metrics.json"

st.set_page_config(
    page_title="DriveSenseEV — Smart EV Range Prediction",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- THEME & CUSTOM CSS ----------
EMERALD = "#2df598"
CYAN = "#4dc9ff"
AMBER = "#f5b942"
CORAL = "#ff6b6b"
BG_DARK = "#0d1e17"
CARD_BG = "#142a22"
BORDER = "#24493b"
TEXT_MAIN = "#eef5f1"
TEXT_MUTED = "#9bb3a8"

st.markdown(
    f"""
    <style>
    .stApp {{
        background: radial-gradient(circle at top right, #163327 0%, {BG_DARK} 52%, #091611 100%);
        color: {TEXT_MAIN};
    }}
    section[data-testid="stSidebar"] {{
        background-color: #0b1913;
        border-right: 1px solid {BORDER};
    }}
    .block-container {{
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }}
    .ds-hero {{
        background: linear-gradient(120deg, rgba(20,42,34,0.96), rgba(13,34,26,0.96));
        border: 1px solid {BORDER};
        border-left: 5px solid {EMERALD};
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.25rem;
    }}
    .ds-hero-title {{
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        color: {TEXT_MAIN};
    }}
    .ds-hero-title span {{
        color: {EMERALD};
    }}
    .ds-hero-sub {{
        color: {TEXT_MUTED};
        font-size: 0.98rem;
        margin-top: 0.35rem;
    }}
    .ds-card {{
        background: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.85rem;
    }}
    .ds-kpi {{
        background: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 1rem 1.15rem;
        text-align: left;
        height: 100%;
    }}
    .ds-kpi-label {{
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {TEXT_MUTED};
        margin-bottom: 0.35rem;
    }}
    .ds-kpi-val {{
        font-size: 1.65rem;
        font-weight: 800;
        color: {EMERALD};
        line-height: 1.15;
    }}
    .ds-kpi-sub {{
        font-size: 0.82rem;
        color: {TEXT_MUTED};
        margin-top: 0.25rem;
    }}
    .ds-badge {{
        display: inline-block;
        padding: 0.22rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }}
    .badge-smooth {{ background: rgba(45,245,152,0.16); color: {EMERALD}; border: 1px solid rgba(45,245,152,0.45); }}
    .badge-normal {{ background: rgba(245,185,66,0.16); color: {AMBER}; border: 1px solid rgba(245,185,66,0.45); }}
    .badge-rough  {{ background: rgba(255,107,107,0.16); color: {CORAL}; border: 1px solid rgba(255,107,107,0.45); }}
    .stButton > button[kind="primary"] {{
        background: linear-gradient(90deg, #2df598, #19c97b);
        color: #081812;
        font-weight: 700;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.2rem;
    }}
    .stButton > button[kind="primary"]:hover {{
        opacity: 0.92;
        color: #081812;
    }}
    div[data-testid="stMetric"] {{
        background: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def load_json(path: Path) -> dict[str, Any] | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def badge_html(label: str) -> str:
    cls_map = {"Smooth": "badge-smooth", "Normal": "badge-normal", "Rough": "badge-rough"}
    return f'<span class="ds-badge {cls_map.get(label, "badge-normal")}">{label.upper()}</span>'


def list_sample_images() -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for cls in ["Smooth", "Normal", "Rough"]:
        d = SAMPLES_DIR / cls
        if d.exists():
            out[cls] = sorted(p for p in d.glob("*.jpg"))
    return out


def plot_speed_vs_range(df: pd.DataFrame, route_distance: float, best_speed: int, best_range: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Speed"],
            y=df["Distance"],
            mode="lines+markers",
            name="Predicted Range (km)",
            line=dict(color=EMERALD, width=3.2),
            marker=dict(size=8, color=EMERALD, line=dict(width=1.5, color="#081812")),
            fill="tozeroy",
            fillcolor="rgba(45,245,152,0.10)",
            hovertemplate="<b>%{x} km/h</b><br>Range: %{y:.1f} km<extra></extra>",
        )
    )
    if route_distance > 0:
        fig.add_hline(
            y=route_distance,
            line_dash="dash",
            line_color=CORAL,
            line_width=2,
            annotation_text=f"Trip Distance ({route_distance:.0f} km)",
            annotation_position="top right",
            annotation_font_color=CORAL,
        )
    fig.add_trace(
        go.Scatter(
            x=[best_speed],
            y=[best_range],
            mode="markers+text",
            name="Optimal Speed",
            text=[f"Best: {best_speed} km/h"],
            textposition="top center",
            textfont=dict(color=CYAN, size=12),
            marker=dict(size=14, color=CYAN, symbol="star"),
            hovertemplate=f"<b>Optimal: {best_speed} km/h</b><br>Max Range: {best_range:.1f} km<extra></extra>",
        )
    )
    fig.update_layout(
        title="Speed vs Predicted EV Range",
        xaxis_title="Driving Speed (km/h)",
        yaxis_title="Estimated Range (km)",
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor="#10221b",
        font=dict(color=TEXT_MAIN),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=25, t=55, b=40),
        height=390,
    )
    fig.update_xaxes(gridcolor="#1f3b30")
    fig.update_yaxes(gridcolor="#1f3b30")
    return fig


def plot_energy_curve(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Speed"],
            y=df["Energy_Wh_km"],
            mode="lines+markers",
            name="Energy Use (Wh/km)",
            line=dict(color=CYAN, width=3),
            marker=dict(size=7, color=CYAN),
            fill="tozeroy",
            fillcolor="rgba(77,201,255,0.09)",
            hovertemplate="<b>%{x} km/h</b><br>Consumption: %{y:.1f} Wh/km<extra></extra>",
        )
    )
    min_row = df.loc[df["Energy_Wh_km"].idxmin()]
    fig.add_trace(
        go.Scatter(
            x=[min_row["Speed"]],
            y=[min_row["Energy_Wh_km"]],
            mode="markers",
            name="Lowest Energy Use",
            marker=dict(size=12, color=EMERALD, symbol="diamond"),
        )
    )
    fig.update_layout(
        title="Speed vs Energy Consumption (U-Shaped Efficiency Curve)",
        xaxis_title="Driving Speed (km/h)",
        yaxis_title="Energy Consumption (Wh/km)",
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor="#10221b",
        font=dict(color=TEXT_MAIN),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=25, t=55, b=40),
        height=350,
    )
    fig.update_xaxes(gridcolor="#1f3b30")
    fig.update_yaxes(gridcolor="#1f3b30")
    return fig


def plot_road_comparison(
    battery: float,
    ev_model: str,
    ambient_temp: float,
    ac_on: bool,
    grade: float,
    passengers: int,
    custom_cap: float | None,
    detected_road: str,
) -> go.Figure:
    fig = go.Figure()
    palette = {"Smooth": EMERALD, "Normal": AMBER, "Rough": CORAL}
    for surface in ["Smooth", "Normal", "Rough"]:
        df_s, _, _ = build_speed_curve(
            battery_pct=battery,
            road_surface=surface,
            ev_model=ev_model,
            ambient_temp_c=ambient_temp,
            ac_on=ac_on,
            elevation_grade_pct=grade,
            passenger_count=passengers,
            custom_capacity_kwh=custom_cap,
        )
        is_active = surface == detected_road
        fig.add_trace(
            go.Scatter(
                x=df_s["Speed"],
                y=df_s["Distance"],
                mode="lines+markers" if is_active else "lines",
                name=f"{surface} Road" + (" (Detected)" if is_active else ""),
                line=dict(color=palette[surface], width=3.5 if is_active else 2, dash="solid" if is_active else "dot"),
                hovertemplate=f"<b>{surface}</b> @ %{{x}} km/h: %{{y:.1f}} km<extra></extra>",
            )
        )
    fig.update_layout(
        title="Road Surface Impact Comparison (Range by Condition)",
        xaxis_title="Driving Speed (km/h)",
        yaxis_title="Estimated Range (km)",
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor="#10221b",
        font=dict(color=TEXT_MAIN),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=25, t=55, b=40),
        height=350,
    )
    fig.update_xaxes(gridcolor="#1f3b30")
    fig.update_yaxes(gridcolor="#1f3b30")
    return fig


# ---------- SESSION STATE ----------
if "nav" not in st.session_state:
    st.session_state.nav = "🔮 Trip Analyzer"
if "selected_samples" not in st.session_state:
    st.session_state.selected_samples = []
if "analysis" not in st.session_state:
    st.session_state.analysis = None

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:0.4rem 0 0.9rem 0;">
          <div style="font-size:1.55rem;font-weight:800;letter-spacing:-0.02em;">
            ⚡ DriveSense<span style="color:{EMERALD};">EV</span>
          </div>
          <div style="font-size:0.8rem;color:{TEXT_MUTED};">AI Road Vision · ML Range Engine</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    nav_options = ["🔮 Trip Analyzer", "📊 Results Dashboard", "🧠 Model Insights", "ℹ️ About"]
    if st.session_state.nav not in nav_options:
        st.session_state.nav = nav_options[0]
    nav = st.radio("Navigation", nav_options, index=nav_options.index(st.session_state.nav), label_visibility="collapsed")
    st.session_state.nav = nav

    st.divider()
    road_m = load_json(ROAD_METRICS_PATH)
    ev_m = load_json(EV_METRICS_PATH)
    st.markdown("**Model Status**")
    if road_m:
        st.success(f"CNN Road Model: {road_m['test_accuracy']*100:.1f}% acc")
    else:
        st.warning("CNN Road Model: not trained yet")
    if ev_m:
        st.success(f"EV ML Model: R² {ev_m['best_metrics']['range_r2']:.3f}")
    else:
        st.info("EV ML Model: physics fallback")

    st.caption("Built with TensorFlow · MobileNetV2 · Scikit-Learn · OpenCV · Streamlit")


# ---------- PAGE 1: TRIP ANALYZER ----------
if st.session_state.nav == "🔮 Trip Analyzer":
    st.markdown(
        """
        <div class="ds-hero">
          <div class="ds-hero-title">DriveSense<span>EV</span></div>
          <div class="ds-hero-sub">
            Upload road images (or try built-in real RSCD road samples) to classify surface roughness with MobileNetV2 CNN
            and predict accurate EV range, optimal cruising speed, trip feasibility, and fast-charging stops.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_img, col_cfg = st.columns([1.15, 1.0], gap="large")

    with col_img:
        st.markdown("### 📷 Road Surface Imagery")
        uploaded = st.file_uploader(
            "Upload one or more road surface images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            help="Supports batch processing — multiple images are combined via probability averaging.",
        )

        # Quick demo selector from real RSCD dataset samples
        samples = list_sample_images()
        if samples:
            with st.expander("✨ Try Built-in Real Road Samples (1-Click Demo)", expanded=not bool(uploaded)):
                s_cols = st.columns(3)
                for i, cls in enumerate(["Smooth", "Normal", "Rough"]):
                    with s_cols[i]:
                        st.markdown(f"**{cls} Road**")
                        cls_files = samples.get(cls, [])
                        if cls_files:
                            st.image(str(cls_files[0]), width="stretch")
                            if st.button(f"Load {cls} Sample", key=f"btn_{cls}", width="stretch"):
                                st.session_state.selected_samples = [str(cls_files[0])]
                                st.rerun()
                if st.button("Load Mixed Route (All 3 Types)", width="stretch"):
                    mixed = [str(samples[c][0]) for c in ["Smooth", "Normal", "Rough"] if samples.get(c)]
                    st.session_state.selected_samples = mixed
                    st.rerun()

        # Preview currently active images
        active_images: list[tuple[str, Any]] = []
        if uploaded:
            st.session_state.selected_samples = []
            for f in uploaded:
                active_images.append((f.name, f))
        elif st.session_state.selected_samples:
            for sp in st.session_state.selected_samples:
                p = Path(sp)
                if p.exists():
                    active_images.append((p.name, p))

        if active_images:
            st.markdown(f"**Selected Images ({len(active_images)})**")
            prev_cols = st.columns(min(3, len(active_images)))
            for idx, (name, src) in enumerate(active_images):
                with prev_cols[idx % len(prev_cols)]:
                    st.image(Image.open(src) if isinstance(src, Path) else src, caption=name, width="stretch")
        else:
            st.info("Upload road photos above or click a built-in real sample to get started.")

    with col_cfg:
        st.markdown("### ⚙️ Vehicle & Trip Parameters")

        ev_names = list(EV_SPECS.keys())
        ev_model = st.selectbox("🚙 EV Model Profile", ev_names, index=ev_names.index("Tata Nexon EV LR") if "Tata Nexon EV LR" in ev_names else 0)
        default_cap = EV_SPECS[ev_model]["capacity_kwh"]
        use_custom_cap = st.checkbox(f"Override battery capacity (default: {default_cap} kWh)")
        custom_cap = None
        if use_custom_cap:
            custom_cap = st.number_input("Custom Battery Capacity (kWh)", min_value=10.0, max_value=150.0, value=float(default_cap), step=1.0)

        battery = st.slider("🔋 Current Battery State of Charge (%)", min_value=5, max_value=100, value=75, step=1)
        st.progress(battery / 100.0)

        cities = [""] + get_available_cities()
        c1, c2 = st.columns(2)
        with c1:
            start_city = st.selectbox("📍 Start City", cities, index=cities.index("Bangalore") if "Bangalore" in cities else 0)
        with c2:
            end_city = st.selectbox("🏁 Destination", cities, index=cities.index("Mysore") if "Mysore" in cities else 0)

        distance_km = st.number_input("📏 Trip Distance (km)", min_value=1, max_value=1500, value=145, step=5)

        with st.expander("🌦️ Environment & Driving Factors", expanded=False):
            ec1, ec2 = st.columns(2)
            with ec1:
                ambient_temp = st.slider("Ambient Temp (°C)", min_value=0, max_value=48, value=28)
                elevation_grade = st.slider("Avg Road Grade (%)", min_value=-4.0, max_value=6.0, value=0.5, step=0.5)
            with ec2:
                passengers = st.slider("Passengers", min_value=1, max_value=5, value=2)
                ac_on = st.toggle("AC / HVAC Enabled", value=True)

        st.markdown("")
        run_clicked = st.button("🚀 Run AI Road & Range Analysis", type="primary", width="stretch")

        if run_clicked:
            if not active_images:
                st.warning("Please upload at least one road image or load a sample image first.")
            else:
                with st.spinner("Analyzing road surfaces with MobileNetV2 CNN & predicting EV range..."):
                    per_image_results = []
                    for name, src in active_images:
                        res = analyze_road_image(src, include_overlay=True)
                        res["name"] = name
                        per_image_results.append(res)

                    agg = aggregate_road_results(per_image_results)
                    road_surface = agg["road_surface"]

                    df_speed, ev_model_name, cap_kwh = build_speed_curve(
                        battery_pct=float(battery),
                        road_surface=road_surface,
                        route_distance_km=float(distance_km),
                        ev_model=ev_model,
                        ambient_temp_c=float(ambient_temp),
                        ac_on=ac_on,
                        elevation_grade_pct=float(elevation_grade),
                        passenger_count=int(passengers),
                        custom_capacity_kwh=custom_cap,
                    )

                    best_idx = df_speed["Distance"].idxmax()
                    best_speed = int(df_speed.loc[best_idx, "Speed"])
                    best_range = float(df_speed.loc[best_idx, "Distance"])
                    best_wh_km = float(df_speed.loc[best_idx, "Energy_Wh_km"])

                    possible_df = df_speed[df_speed["Distance"] >= float(distance_km)]
                    is_possible = not possible_df.empty
                    max_safe_speed = int(possible_df["Speed"].max()) if is_possible else None

                    plan = plan_charging_stops(
                        distance_km=float(distance_km),
                        max_range_km=best_range,
                        battery_capacity_kwh=cap_kwh,
                        battery_pct=float(battery),
                        energy_per_km_kwh=best_wh_km / 1000.0,
                        start_city=start_city,
                        end_city=end_city,
                    )

                    st.session_state.analysis = {
                        "battery": battery,
                        "capacity_kwh": cap_kwh,
                        "ev_model": ev_model,
                        "ev_ml_name": ev_model_name,
                        "start_city": start_city,
                        "end_city": end_city,
                        "distance_km": float(distance_km),
                        "ambient_temp": float(ambient_temp),
                        "ac_on": ac_on,
                        "elevation_grade": float(elevation_grade),
                        "passengers": int(passengers),
                        "custom_cap": custom_cap,
                        "per_image": per_image_results,
                        "agg": agg,
                        "df_speed": df_speed,
                        "best_speed": best_speed,
                        "best_range": best_range,
                        "best_wh_km": best_wh_km,
                        "is_possible": is_possible,
                        "max_safe_speed": max_safe_speed,
                        "charging_plan": plan,
                    }
                    st.session_state.nav = "📊 Results Dashboard"
                    st.rerun()


# ---------- PAGE 2: RESULTS DASHBOARD ----------
elif st.session_state.nav == "📊 Results Dashboard":
    a = st.session_state.analysis
    if a is None:
        st.warning("No analysis run yet. Head to **Trip Analyzer** to upload road images and run a prediction.")
        if st.button("Go to Trip Analyzer", type="primary"):
            st.session_state.nav = "🔮 Trip Analyzer"
            st.rerun()
        st.stop()

    agg = a["agg"]
    road_surface = agg["road_surface"]
    route_dist = a["distance_km"]
    remaining_kwh = a["capacity_kwh"] * (a["battery"] / 100.0)
    plan = a["charging_plan"]

    st.markdown(
        f"""
        <div class="ds-hero">
          <div class="ds-hero-title">Analysis <span>Results</span></div>
          <div class="ds-hero-sub">
            {a['ev_model']} ({a['capacity_kwh']:.1f} kWh) &nbsp;·&nbsp;
            {a['start_city'] or 'Origin'} → {a['end_city'] or 'Destination'} ({route_dist:.0f} km) &nbsp;·&nbsp;
            {a['ambient_temp']:.0f}°C &nbsp;·&nbsp; AC {'ON' if a['ac_on'] else 'OFF'} &nbsp;·&nbsp;
            Grade {a['elevation_grade']:+.1f}% &nbsp;·&nbsp; {a['passengers']} passenger(s)
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""<div class="ds-kpi">
              <div class="ds-kpi-label">Battery Remaining</div>
              <div class="ds-kpi-val">{a['battery']}%</div>
              <div class="ds-kpi-sub">{remaining_kwh:.1f} kWh usable energy</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k2:
        color_cls = {"Smooth": EMERALD, "Normal": AMBER, "Rough": CORAL}[road_surface]
        st.markdown(
            f"""<div class="ds-kpi">
              <div class="ds-kpi-label">Detected Road</div>
              <div class="ds-kpi-val" style="color:{color_cls};">{road_surface}</div>
              <div class="ds-kpi-sub">{agg['confidence']:.1f}% confidence · {agg['total_latency_ms']:.0f} ms</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""<div class="ds-kpi">
              <div class="ds-kpi-label">Max Predicted Range</div>
              <div class="ds-kpi-val">{a['best_range']:.1f} km</div>
              <div class="ds-kpi-sub">Best speed: {a['best_speed']} km/h ({a['best_wh_km']:.0f} Wh/km)</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k4:
        feas_text = "POSSIBLE" if a["is_possible"] else "CHARGE NEEDED"
        feas_col = EMERALD if a["is_possible"] else CORAL
        feas_sub = (
            f"Max safe speed: {a['max_safe_speed']} km/h"
            if a["is_possible"]
            else f"Short by {max(0.0, route_dist - a['best_range']):.1f} km"
        )
        st.markdown(
            f"""<div class="ds-kpi">
              <div class="ds-kpi-label">Trip Feasibility</div>
              <div class="ds-kpi-val" style="color:{feas_col};">{feas_text}</div>
              <div class="ds-kpi-sub">{feas_sub}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("")

    # Status banners
    if a["is_possible"]:
        st.success(
            f"✅ **Trip is POSSIBLE** on your current **{a['battery']}%** charge! "
            f"Drive at **{a['best_speed']} km/h** for maximum range (**{a['best_range']:.1f} km**), "
            f"or up to **{a['max_safe_speed']} km/h** and still reach your destination. "
            f"Estimated arrival battery (at optimal speed): **{plan['energy_arrival_pct']}%**."
        )
    else:
        st.error(
            f"❌ **Trip is NOT POSSIBLE** on a single charge ({route_dist:.0f} km required vs {a['best_range']:.1f} km max range). "
            f"Recommended top-up: **+{plan['deficit_kwh']:.1f} kWh** (~**{plan['est_charge_min_120kw']} min** at 120 kW DC or "
            f"**{plan['est_charge_min_60kw']} min** at 60 kW DC, approx. **₹{plan['est_cost_inr']:.0f}**)."
        )

    if a["battery"] < 30:
        st.warning("⚠️ **Low Battery Warning:** State of charge is below 30%. Consider charging before departing.")
    if road_surface == "Rough":
        st.warning("⚠️ **Rough Road Detected:** Higher rolling resistance and suspension damping reduce EV range significantly (~30–40% more energy per km vs smooth asphalt).")

    # Interactive Charts
    tab_charts, tab_cv, tab_charge, tab_data = st.tabs(
        ["📈 Speed & Range Charts", "👁️ Computer Vision Analysis", "⚡ Charging Planner", "📋 Data & Export"]
    )

    with tab_charts:
        st.plotly_chart(
            plot_speed_vs_range(a["df_speed"], route_dist, a["best_speed"], a["best_range"]),
            width="stretch",
        )
        cc1, cc2 = st.columns(2)
        with cc1:
            st.plotly_chart(plot_energy_curve(a["df_speed"]), width="stretch")
        with cc2:
            st.plotly_chart(
                plot_road_comparison(
                    battery=a["battery"],
                    ev_model=a["ev_model"],
                    ambient_temp=a["ambient_temp"],
                    ac_on=a["ac_on"],
                    grade=a["elevation_grade"],
                    passengers=a["passengers"],
                    custom_cap=a["custom_cap"],
                    detected_road=road_surface,
                ),
                width="stretch",
            )
        st.caption(f"Range & consumption powered by **{a['ev_ml_name']}** trained on physics-grounded EV telemetry.")

    with tab_cv:
        st.markdown(f"**Overall Aggregated Probabilities** ({agg['image_count']} image(s) · Avg Roughness Index: **{agg['avg_roughness_index']}/100**)")
        pcols = st.columns(3)
        for idx, cls in enumerate(["Smooth", "Normal", "Rough"]):
            val = agg["probabilities"].get(cls, 0.0)
            with pcols[idx]:
                st.metric(f"{cls} Probability", f"{val:.1f}%", delta=f"{agg['class_counts'].get(cls, 0)} img(s)")
                st.progress(min(1.0, val / 100.0))

        st.divider()
        st.markdown("### Per-Image Classification & OpenCV Texture Overlay")
        for res in a["per_image"]:
            st.markdown(f"**{res['name']}** &nbsp; {badge_html(res['road_type'])} &nbsp; `{res['confidence']:.1f}%` &nbsp; · `{res['latency_ms']:.1f} ms`", unsafe_allow_html=True)
            ic1, ic2, ic3 = st.columns([1, 1, 1.15])
            with ic1:
                st.image(res["original"], caption="Original Road Image", width="stretch")
            with ic2:
                st.image(res["overlay"], caption="OpenCV Sobel + Canny Defect Overlay", width="stretch")
            with ic3:
                prob_df = pd.DataFrame(
                    [{"Condition": k, "Confidence (%)": v} for k, v in res["probabilities"].items()]
                ).sort_values("Confidence (%)", ascending=False)
                st.dataframe(prob_df, hide_index=True, width="stretch")
                t = res["texture"]
                st.caption(
                    f"Laplacian Var: **{t['laplacian_variance']}** · "
                    f"Edge Density: **{t['edge_density_pct']}%** · "
                    f"Roughness Index: **{t['roughness_index']}/100**"
                )
            st.divider()

    with tab_charge:
        st.markdown("### ⚡ Fast-Charging Recommendations")
        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown(f"**Near Origin ({a['start_city'] or 'Not set'})**")
            if plan["start_stations"]:
                for stn in plan["start_stations"]:
                    st.markdown(
                        f"""<div class="ds-card">
                          <strong>{stn['name']}</strong><br>
                          <span style="color:{TEXT_MUTED};font-size:0.86rem;">{stn['area']} · {stn['power_kw']} kW DC · {stn['connectors']} · ₹{stn['cost_per_kwh']}/kWh</span>
                        </div>""",
                        unsafe_allow_html=True,
                    )
            else:
                st.info(suggest_charging(a["start_city"]))

        with ch2:
            st.markdown(f"**Near Destination ({a['end_city'] or 'Not set'})**")
            if plan["end_stations"]:
                for stn in plan["end_stations"]:
                    st.markdown(
                        f"""<div class="ds-card">
                          <strong>{stn['name']}</strong><br>
                          <span style="color:{TEXT_MUTED};font-size:0.86rem;">{stn['area']} · {stn['power_kw']} kW DC · {stn['connectors']} · ₹{stn['cost_per_kwh']}/kWh</span>
                        </div>""",
                        unsafe_allow_html=True,
                    )
            else:
                st.info(suggest_charging(a["end_city"]))

        if plan["corridor_stops"]:
            st.markdown("**🛣️ Recommended Highway Corridor Fast Chargers**")
            for stop in plan["corridor_stops"]:
                st.success(f"🔌 {stop}")

        if plan["needs_charging"]:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Energy Deficit", f"{plan['deficit_kwh']:.1f} kWh")
            m2.metric("Stops Needed", f"{plan['stops_needed']}")
            m3.metric("Est. Charge (120 kW)", f"{plan['est_charge_min_120kw']} min")
            m4.metric("Est. Cost", f"₹{plan['est_cost_inr']:.0f}")

        # Plot stations on a map if coordinates exist
        map_rows = []
        for stn in plan["start_stations"] + plan["end_stations"]:
            map_rows.append({"lat": stn["lat"], "lon": stn["lon"], "name": stn["name"]})
        if map_rows:
            st.markdown("**Station Map**")
            st.map(pd.DataFrame(map_rows), zoom=6)

    with tab_data:
        st.markdown("### Speed vs Range Breakdown Table")
        display_df = a["df_speed"].copy()
        display_df["Feasible"] = display_df["Distance"].apply(lambda d: "✅ Yes" if d >= route_dist else "❌ No")
        display_df.columns = ["Speed (km/h)", "Predicted Range (km)", "Energy (Wh/km)", "Efficiency (km/kWh)", "Est. Time (min)", "Feasible"]
        st.dataframe(display_df, width="stretch", hide_index=True)

        csv_bytes = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Download Trip Analysis CSV",
            data=csv_bytes,
            file_name="drivesenseev_trip_report.csv",
            mime="text/csv",
            type="primary",
        )

    st.markdown("")
    if st.button("⬅ Run Another Analysis"):
        st.session_state.nav = "🔮 Trip Analyzer"
        st.rerun()


# ---------- PAGE 3: MODEL INSIGHTS ----------
elif st.session_state.nav == "🧠 Model Insights":
    st.markdown(
        """
        <div class="ds-hero">
          <div class="ds-hero-title">Model <span>Insights</span></div>
          <div class="ds-hero-sub">
            Verified training metrics, evaluation plots, confusion matrices, and dataset breakdowns loaded directly from saved model artifacts.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    road_m = load_json(ROAD_METRICS_PATH)
    ev_m = load_json(EV_METRICS_PATH)

    t1, t2 = st.tabs(["👁️ Road Condition CNN (MobileNetV2)", "⚡ EV Range ML Models"])

    with t1:
        if not road_m:
            st.warning("Road CNN metrics not found. Run `scripts/train_road_cnn.py` to generate them.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Test Accuracy", f"{road_m['test_accuracy']*100:.2f}%")
            m2.metric("Macro F1 Score", f"{road_m['macro_f1']*100:.2f}%")
            m3.metric("Dataset Size", f"{road_m['total_images']} images")
            m4.metric("Inference Latency", f"{road_m['avg_inference_ms']} ms")

            st.caption(
                f"**Architecture:** {road_m['architecture']} · **Source:** {road_m['dataset_source']} · "
                f"**Split:** {road_m['train_images']} train / {road_m['val_images']} val / {road_m['test_images']} test · "
                f"**Training Time:** {road_m['train_time_s']}s"
            )

            c1, c2 = st.columns([1.35, 1.0])
            with c1:
                p_comp = MODELS_DIR / "road_model_comparison.png"
                p_curves = MODELS_DIR / "road_training_curves.png"
                if p_comp.exists():
                    st.image(str(p_comp), caption="5-Fold CV Model Comparison (Hybrid MobileNetV2 + OpenCV)", width="stretch")
                elif p_curves.exists():
                    st.image(str(p_curves), caption="Training & Validation Accuracy / Loss", width="stretch")
            with c2:
                p_cm = MODELS_DIR / "road_confusion_matrix.png"
                if p_cm.exists():
                    st.image(str(p_cm), caption="Held-Out Test Confusion Matrix", width="stretch")

            p_curves = MODELS_DIR / "road_training_curves.png"
            if p_curves.exists() and (MODELS_DIR / "road_model_comparison.png").exists():
                with st.expander("View End-to-End CNN Training Curves (Baseline Comparison)"):
                    st.image(str(p_curves), caption="Baseline MobileNetV2 End-to-End Fine-Tuning Curves", width="stretch")

            st.markdown("**Per-Class Classification Report**")
            pc_df = pd.DataFrame(
                [
                    {
                        "Class": cls,
                        "Precision": f"{vals['precision']*100:.1f}%",
                        "Recall": f"{vals['recall']*100:.1f}%",
                        "F1-Score": f"{vals['f1']*100:.1f}%",
                        "Test Support": vals["support"],
                        "Total Images": road_m["class_counts"].get(cls, 0),
                    }
                    for cls, vals in road_m["per_class"].items()
                ]
            )
            st.dataframe(pc_df, width="stretch", hide_index=True)

    with t2:
        if not ev_m:
            st.warning("EV ML metrics not found. Run `scripts/train_ev_model.py` to generate them.")
        else:
            bm = ev_m["best_metrics"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Selected Model", ev_m["best_model"].split(" (")[0])
            m2.metric("Range R² Score", f"{bm['range_r2']:.4f}")
            m3.metric("Range MAE", f"{bm['range_mae_km']:.1f} km")
            m4.metric("Range MAPE", f"{bm['range_mape_pct']:.2f}%")

            st.caption(f"Trained on **{ev_m['dataset_rows']}** physics-grounded EV telemetry records ({ev_m['train_rows']} train / {ev_m['test_rows']} test).")

            c1, c2 = st.columns(2)
            with c1:
                p_comp = MODELS_DIR / "ev_model_comparison.png"
                if p_comp.exists():
                    st.image(str(p_comp), caption="Model Comparison (R² & MAE)", width="stretch")
            with c2:
                p_avp = MODELS_DIR / "ev_actual_vs_predicted.png"
                if p_avp.exists():
                    st.image(str(p_avp), caption="Actual vs Predicted EV Range", width="stretch")

            p_fi = MODELS_DIR / "ev_feature_importance.png"
            if p_fi.exists():
                st.image(str(p_fi), caption="Permutation Feature Importance", width="stretch")

            st.markdown("**All Evaluated Models**")
            st.dataframe(pd.DataFrame(ev_m["all_models"]), width="stretch", hide_index=True)


# ---------- PAGE 4: ABOUT ----------
elif st.session_state.nav == "ℹ️ About":
    st.markdown(
        """
        <div class="ds-hero">
          <div class="ds-hero-title">About DriveSense<span>EV</span></div>
          <div class="ds-hero-sub">Smart EV Range Prediction Using AI, Deep Learning & Computer Vision</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""<div class="ds-card">
              <h3 style="color:{EMERALD};margin-top:0;">System Workflow</h3>
              <ol style="line-height:1.85;color:{TEXT_MAIN};">
                <li><strong>Upload Road Images</strong> — Batch upload or test real RSCD surface images.</li>
                <li><strong>Computer Vision Analysis</strong> — MobileNetV2 CNN classifies Smooth, Normal, or Rough surfaces + OpenCV extracts crack/edge roughness overlays.</li>
                <li><strong>ML Range Prediction</strong> — Trained regressor combines road surface, vehicle specs, speed, temp, AC, terrain grade & passengers.</li>
                <li><strong>Trip Feasibility & Charging Plan</strong> — Identifies optimal cruising speed, max safe speed, and DC fast-charging stops.</li>
              </ol>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="ds-card">
              <h3 style="color:{EMERALD};margin-top:0;">Tech Stack & Roadmap</h3>
              <ul style="line-height:1.85;color:{TEXT_MAIN};">
                <li><strong>Deep Learning:</strong> TensorFlow / Keras (MobileNetV2 Transfer Learning)</li>
                <li><strong>Machine Learning:</strong> Scikit-Learn (HistGB, Random Forest, Polynomial Ridge)</li>
                <li><strong>Computer Vision:</strong> OpenCV (CLAHE, Canny edge density, Sobel heatmap)</li>
                <li><strong>Dashboard:</strong> Streamlit + Plotly interactive visualizations</li>
              </ul>
              <p style="color:{TEXT_MUTED};font-size:0.88rem;margin-bottom:0;">
                <strong>Future Scope:</strong> Live GPS routing, real-time dashcam video streaming, weather API integration, and live charger availability.
              </p>
            </div>""",
            unsafe_allow_html=True,
        )
