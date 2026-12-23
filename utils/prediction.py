"""ML-backed EV energy consumption & range prediction with physics fallback."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EV_MODEL_PATH = ROOT / "models" / "ev_range_model.joblib"

EV_SPECS: dict[str, dict[str, float]] = {
    "Standard EV (50 kWh)": {"capacity_kwh": 50.0, "mass_kg": 1650.0, "cd_a": 0.68, "c_rr_base": 0.010, "drivetrain_eff": 0.87, "aux_kw": 0.55},
    "Tata Tiago EV LR": {"capacity_kwh": 24.0, "mass_kg": 1150.0, "cd_a": 0.64, "c_rr_base": 0.011, "drivetrain_eff": 0.85, "aux_kw": 0.45},
    "Tata Punch EV LR": {"capacity_kwh": 35.0, "mass_kg": 1350.0, "cd_a": 0.72, "c_rr_base": 0.011, "drivetrain_eff": 0.86, "aux_kw": 0.50},
    "Tata Nexon EV LR": {"capacity_kwh": 40.5, "mass_kg": 1520.0, "cd_a": 0.75, "c_rr_base": 0.0105, "drivetrain_eff": 0.86, "aux_kw": 0.55},
    "Mahindra XUV400 Pro": {"capacity_kwh": 39.4, "mass_kg": 1580.0, "cd_a": 0.76, "c_rr_base": 0.0108, "drivetrain_eff": 0.85, "aux_kw": 0.55},
    "MG ZS EV": {"capacity_kwh": 50.3, "mass_kg": 1620.0, "cd_a": 0.74, "c_rr_base": 0.0105, "drivetrain_eff": 0.86, "aux_kw": 0.60},
    "BYD Atto 3": {"capacity_kwh": 60.48, "mass_kg": 1750.0, "cd_a": 0.69, "c_rr_base": 0.0098, "drivetrain_eff": 0.88, "aux_kw": 0.55},
    "Tesla Model 3 RWD": {"capacity_kwh": 60.0, "mass_kg": 1760.0, "cd_a": 0.51, "c_rr_base": 0.0090, "drivetrain_eff": 0.90, "aux_kw": 0.48},
    "Hyundai Ioniq 5": {"capacity_kwh": 72.6, "mass_kg": 1980.0, "cd_a": 0.70, "c_rr_base": 0.0095, "drivetrain_eff": 0.89, "aux_kw": 0.58},
}

ROAD_MULTIPLIER_SUMMARY = {
    "Smooth": 0.88,
    "Normal": 1.00,
    "Rough": 1.38,
}


@lru_cache(maxsize=1)
def _load_ev_bundle() -> dict[str, Any] | None:
    if EV_MODEL_PATH.exists():
        return joblib.load(EV_MODEL_PATH)
    return None


def _physics_energy_per_km(
    speed_kmh: float,
    road_surface: str,
    spec: dict[str, float],
    ambient_temp_c: float = 28.0,
    ac_on: int = 1,
    elevation_grade_pct: float = 0.0,
    passenger_count: int = 2,
) -> float:
    rho = 1.225
    g = 9.81
    total_mass = spec["mass_kg"] + passenger_count * 72.0
    v_ms = max(speed_kmh, 5.0) / 3.6
    theta = np.arctan(elevation_grade_pct / 100.0)
    rr_mult = ROAD_MULTIPLIER_SUMMARY.get(road_surface, 1.0)
    f_roll = total_mass * g * spec["c_rr_base"] * rr_mult * np.cos(theta)
    f_aero = 0.5 * rho * spec["cd_a"] * (v_ms ** 2)
    f_grade = total_mass * g * np.sin(theta)
    p_mech_kw = (f_roll + f_aero + f_grade) * v_ms / 1000.0
    p_elec_kw = p_mech_kw / spec["drivetrain_eff"] if p_mech_kw >= 0 else p_mech_kw * 0.62

    hvac_kw = 0.0
    if ac_on:
        if ambient_temp_c > 24.0:
            hvac_kw = 0.45 + 0.075 * (ambient_temp_c - 24.0)
        elif ambient_temp_c < 18.0:
            hvac_kw = 0.55 + 0.11 * (18.0 - ambient_temp_c)
        else:
            hvac_kw = 0.35

    kwh_per_km = (p_elec_kw + spec["aux_kw"] + hvac_kw) / max(speed_kmh, 5.0)
    temp_factor = (
        1.0 + 0.011 * (15.0 - ambient_temp_c) if ambient_temp_c < 15.0
        else 1.0 + 0.006 * (ambient_temp_c - 35.0) if ambient_temp_c > 35.0
        else 1.0
    )
    extra = {"Smooth": 0.0, "Normal": 0.005, "Rough": 0.028}.get(road_surface, 0.005)
    return float(max(0.055, kwh_per_km * temp_factor + extra))


def predict_energy_per_km_batch(
    speeds: list[float],
    road_surface: str,
    ev_model: str = "Standard EV (50 kWh)",
    ambient_temp_c: float = 28.0,
    ac_on: bool = True,
    elevation_grade_pct: float = 0.0,
    passenger_count: int = 2,
    custom_capacity_kwh: float | None = None,
) -> tuple[np.ndarray, str, float]:
    """Predict energy consumption (kWh/km) across speeds using trained ML model."""
    spec = EV_SPECS.get(ev_model, EV_SPECS["Standard EV (50 kWh)"]).copy()
    if custom_capacity_kwh is not None and custom_capacity_kwh > 0:
        spec["capacity_kwh"] = float(custom_capacity_kwh)

    bundle = _load_ev_bundle()
    if bundle is not None:
        rows = pd.DataFrame(
            [
                {
                    "battery_capacity_kwh": spec["capacity_kwh"],
                    "mass_kg": spec["mass_kg"],
                    "cd_a": spec["cd_a"],
                    "speed_kmh": float(s),
                    "ambient_temp_c": float(ambient_temp_c),
                    "ac_on": int(bool(ac_on)),
                    "elevation_grade_pct": float(elevation_grade_pct),
                    "passenger_count": int(passenger_count),
                    "road_surface": road_surface,
                }
                for s in speeds
            ]
        )
        preds = np.clip(bundle["model"].predict(rows[bundle["feature_columns"]]), 0.05, 0.70)
        return preds, bundle["model_name"], spec["capacity_kwh"]

    preds = np.array(
        [
            _physics_energy_per_km(
                speed_kmh=float(s),
                road_surface=road_surface,
                spec=spec,
                ambient_temp_c=ambient_temp_c,
                ac_on=int(bool(ac_on)),
                elevation_grade_pct=elevation_grade_pct,
                passenger_count=passenger_count,
            )
            for s in speeds
        ]
    )
    return preds, "Physics Fallback", spec["capacity_kwh"]


def build_speed_curve(
    battery_pct: float,
    road_surface: str,
    route_distance_km: float = 0.0,
    ev_model: str = "Standard EV (50 kWh)",
    ambient_temp_c: float = 28.0,
    ac_on: bool = True,
    elevation_grade_pct: float = 0.0,
    passenger_count: int = 2,
    custom_capacity_kwh: float | None = None,
    speeds: list[int] | None = None,
) -> tuple[pd.DataFrame, str, float]:
    """Generate speed vs range & energy efficiency DataFrame."""
    if speeds is None:
        speeds = [20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]

    energies_kwh_km, model_name, cap_kwh = predict_energy_per_km_batch(
        speeds=[float(s) for s in speeds],
        road_surface=road_surface,
        ev_model=ev_model,
        ambient_temp_c=ambient_temp_c,
        ac_on=ac_on,
        elevation_grade_pct=elevation_grade_pct,
        passenger_count=passenger_count,
        custom_capacity_kwh=custom_capacity_kwh,
    )
    remaining_energy_kwh = cap_kwh * (battery_pct / 100.0)
    ranges_km = remaining_energy_kwh / energies_kwh_km
    travel_time_min = [(route_distance_km / s) * 60.0 if route_distance_km > 0 else 0.0 for s in speeds]

    df = pd.DataFrame(
        {
            "Speed": speeds,
            "Distance": np.round(ranges_km, 1),
            "Energy_Wh_km": np.round(energies_kwh_km * 1000.0, 1),
            "Efficiency_km_kWh": np.round(1.0 / energies_kwh_km, 2),
            "Est_Time_min": np.round(travel_time_min, 0).astype(int),
        }
    )
    return df, model_name, cap_kwh


def calculate_range(
    battery: float,
    speed: float,
    road_surface: str,
    ev_model: str = "Standard EV (50 kWh)",
    ambient_temp_c: float = 28.0,
    ac_on: bool = True,
    elevation_grade_pct: float = 0.0,
    passenger_count: int = 2,
) -> float:
    """Backward-compatible single-point range prediction (km)."""
    energies, _, cap_kwh = predict_energy_per_km_batch(
        speeds=[float(speed)],
        road_surface=road_surface,
        ev_model=ev_model,
        ambient_temp_c=ambient_temp_c,
        ac_on=ac_on,
        elevation_grade_pct=elevation_grade_pct,
        passenger_count=passenger_count,
    )
    remaining_energy = cap_kwh * (float(battery) / 100.0)
    return round(float(remaining_energy / energies[0]), 2)
