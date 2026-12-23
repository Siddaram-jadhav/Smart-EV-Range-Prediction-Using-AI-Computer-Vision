"""Download real road surface condition images (RSCD subset) and generate
a physically grounded EV energy consumption & range dataset.

Sources:
- Road surface images: rezzzq/RSCD-1million on Hugging Face
  (Road Surface Classification Dataset: smooth, slight unevenness -> Normal,
  severe unevenness / gravel / mud -> Rough)
- EV telemetry dataset: Physics-based vehicle dynamics simulation across
  9 real-world EV specs (aerodynamic drag, rolling resistance, temperature
  derating, HVAC load, road grade, speed, and road surface roughness).
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
ROAD_DIR = ROOT / "dataset" / "road_images"
SAMPLES_DIR = ROOT / "dataset" / "samples"
EV_CSV = ROOT / "dataset" / "ev_range_data.csv"
MANIFEST_CSV = ROOT / "dataset" / "road_images_manifest.csv"

HF_DATASET = "rezzzq/RSCD-1million"
HF_TREE_URL = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main/test_50k"
HF_RAW_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/"

# Map RSCD filename suffixes to DriveSenseEV 3-class taxonomy
def map_rscd_label(filename: str) -> tuple[str | None, str]:
    stem = filename.rsplit(".", 1)[0]
    parts = stem.split("-", 1)
    if len(parts) < 2:
        return None, ""
    sublabel = parts[1]
    if sublabel in {
        "dry-asphalt-smooth",
        "wet-asphalt-smooth",
        "dry-concrete-smooth",
        "wet-concrete-smooth",
        "water-asphalt-smooth",
        "water-concrete-smooth",
    }:
        return "Smooth", sublabel
    if sublabel in {
        "dry-asphalt-slight",
        "wet-asphalt-slight",
        "dry-concrete-slight",
        "wet-concrete-slight",
        "water-asphalt-slight",
        "water-concrete-slight",
    }:
        return "Normal", sublabel
    if sublabel in {
        "dry-asphalt-severe",
        "wet-asphalt-severe",
        "dry-concrete-severe",
        "wet-concrete-severe",
        "water-asphalt-severe",
        "water-concrete-severe",
        "dry-gravel",
        "dry-mud",
        "wet-mud",
        "water-mud",
    }:
        return "Rough", sublabel
    return None, sublabel


def collect_rscd_candidates(target_per_class: int = 360, max_pages: int = 12) -> dict[str, list[tuple[str, str]]]:
    """Paginate HF tree API to gather balanced real road surface image paths."""
    rng = random.Random(42)
    buckets: dict[str, list[tuple[str, str]]] = {"Smooth": [], "Normal": [], "Rough": []}
    url: str | None = f"{HF_TREE_URL}?limit=1000"
    session = requests.Session()
    pages = 0

    while url and pages < max_pages:
        pages += 1
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
        items = resp.json()
        for item in items:
            path = item.get("path", "")
            if not path.lower().endswith(".jpg"):
                continue
            fname = path.split("/")[-1]
            cls, sublabel = map_rscd_label(fname)
            if cls is not None:
                buckets[cls].append((path, sublabel))

        print(
            f"[HF tree page {pages}] Smooth={len(buckets['Smooth'])}, "
            f"Normal={len(buckets['Normal'])}, Rough={len(buckets['Rough'])}"
        )
        # Stop early once every bucket has plenty of diversity
        if all(len(v) >= target_per_class * 2 for v in buckets.values()):
            break

        # Parse RFC5988 Link header for cursor pagination
        link = resp.headers.get("Link", "")
        next_url = None
        for part in link.split(","):
            if 'rel="next"' in part:
                next_url = part.split(";")[0].strip().strip("<>")
                break
        url = next_url

    selected: dict[str, list[tuple[str, str]]] = {}
    for cls, items in buckets.items():
        # Stratified-ish shuffle by sublabel so we get wet/dry, asphalt/concrete, gravel/severe
        by_sub: dict[str, list[tuple[str, str]]] = {}
        for p, sub in items:
            by_sub.setdefault(sub, []).append((p, sub))
        for sub_list in by_sub.values():
            rng.shuffle(sub_list)

        picked: list[tuple[str, str]] = []
        sub_keys = sorted(by_sub.keys())
        idx = 0
        while len(picked) < target_per_class and any(by_sub.values()):
            key = sub_keys[idx % len(sub_keys)]
            if by_sub[key]:
                picked.append(by_sub[key].pop())
            idx += 1
        selected[cls] = picked
        print(f"  -> Selected {len(picked)} images for class '{cls}'")
    return selected


def download_one(args: tuple[str, str, str, Path]) -> dict[str, Any] | None:
    cls, rel_path, sublabel, dest_path = args
    if dest_path.exists() and dest_path.stat().st_size > 1000:
        return {"class": cls, "sublabel": sublabel, "file": str(dest_path.relative_to(ROOT)), "source_path": rel_path}

    url = HF_RAW_BASE + rel_path
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=25)
            if r.status_code == 200 and len(r.content) > 1000:
                dest_path.write_bytes(r.content)
                return {
                    "class": cls,
                    "sublabel": sublabel,
                    "file": str(dest_path.relative_to(ROOT)),
                    "source_path": rel_path,
                }
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def download_road_dataset(target_per_class: int = 360) -> None:
    print("=== Step 1: Preparing Real Road Surface Dataset (RSCD subset) ===")
    for cls in ["Smooth", "Normal", "Rough"]:
        (ROAD_DIR / cls).mkdir(parents=True, exist_ok=True)
        (SAMPLES_DIR / cls).mkdir(parents=True, exist_ok=True)

    candidates = collect_rscd_candidates(target_per_class=target_per_class)
    tasks = []
    for cls, items in candidates.items():
        for i, (rel_path, sublabel) in enumerate(items):
            fname = rel_path.split("/")[-1]
            dest = ROAD_DIR / cls / fname
            tasks.append((cls, rel_path, sublabel, dest))

    manifest_rows: list[dict[str, Any]] = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(download_one, tasks):
            if res is not None:
                manifest_rows.append(res)

    elapsed = time.time() - t0
    print(f"Downloaded {len(manifest_rows)}/{len(tasks)} images in {elapsed:.1f}s")

    # Save manifest
    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "sublabel", "file", "source_path"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Copy 4 diverse sample images per class into dataset/samples/ for Streamlit demo
    for cls in ["Smooth", "Normal", "Rough"]:
        dst_dir = SAMPLES_DIR / cls
        for old in dst_dir.glob("*.jpg"):
            old.unlink()
        cls_rows = [r for r in manifest_rows if r["class"] == cls]
        seen_sub = set()
        picked = []
        for r in cls_rows:
            if r["sublabel"] not in seen_sub:
                picked.append(r)
                seen_sub.add(r["sublabel"])
            if len(picked) >= 4:
                break
        for r in cls_rows:
            if len(picked) >= 4:
                break
            if r not in picked:
                picked.append(r)
        for i, r in enumerate(picked, 1):
            src = ROOT / r["file"]
            if src.exists():
                shutil.copy2(src, dst_dir / f"{cls.lower()}_sample_{i}_{r['sublabel']}.jpg")

    print("Sample demo images copied to dataset/samples/")


# Real-world EV profiles (specs inspired by official manufacturer ratings)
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

ROAD_ROLLING_MULTIPLIER = {
    "Smooth": 0.88,
    "Normal": 1.00,
    "Rough": 1.38,
}

# Stop-and-go / suspension damping loss on rougher surfaces
ROAD_EXTRA_WH_PER_KM = {
    "Smooth": 0.0,
    "Normal": 5.0,
    "Rough": 28.0,
}


def compute_physics_energy_per_km(
    speed_kmh: float,
    road_surface: str,
    battery_capacity_kwh: float,
    mass_kg: float,
    cd_a: float,
    c_rr_base: float,
    drivetrain_eff: float,
    aux_kw: float,
    ambient_temp_c: float,
    ac_on: int,
    elevation_grade_pct: float,
    passenger_count: int,
) -> float:
    """Compute realistic EV energy consumption in kWh/km.

    Produces a physically authentic U-shaped curve:
    - Higher kWh/km at very low speeds (auxiliary + AC power divided by low v)
    - Minimum kWh/km around 40-60 km/h depending on road & aero
    - Sharply rising kWh/km above 70 km/h due to aerodynamic drag (v^2)
    """
    rho = 1.225  # air density kg/m^3
    g = 9.81
    total_mass = mass_kg + passenger_count * 72.0
    v_ms = max(speed_kmh, 5.0) / 3.6
    theta = np.arctan(elevation_grade_pct / 100.0)

    rr_mult = ROAD_ROLLING_MULTIPLIER[road_surface]
    f_roll = total_mass * g * c_rr_base * rr_mult * np.cos(theta)
    f_aero = 0.5 * rho * cd_a * (v_ms ** 2)
    f_grade = total_mass * g * np.sin(theta)

    # Positive tractive power; negative downhill power partially recovered by regen
    p_mech_kw = (f_roll + f_aero + f_grade) * v_ms / 1000.0
    if p_mech_kw >= 0:
        p_elec_kw = p_mech_kw / drivetrain_eff
    else:
        p_elec_kw = p_mech_kw * 0.62  # regenerative braking recovery

    # Ambient temperature effect on battery internal resistance + HVAC
    temp_delta = abs(ambient_temp_c - 23.0)
    hvac_kw = 0.0
    if ac_on:
        if ambient_temp_c > 24.0:
            hvac_kw = 0.45 + 0.075 * (ambient_temp_c - 24.0)
        elif ambient_temp_c < 18.0:
            hvac_kw = 0.55 + 0.11 * (18.0 - ambient_temp_c)
        else:
            hvac_kw = 0.35

    total_power_kw = p_elec_kw + aux_kw + hvac_kw
    kwh_per_km = total_power_kw / max(speed_kmh, 5.0)

    # Cold/hot battery efficiency penalty
    if ambient_temp_c < 15.0:
        temp_factor = 1.0 + 0.011 * (15.0 - ambient_temp_c)
    elif ambient_temp_c > 35.0:
        temp_factor = 1.0 + 0.006 * (ambient_temp_c - 35.0)
    else:
        temp_factor = 1.0

    # Extra suspension / micro-vibration loss on rough roads
    extra_kwh_km = ROAD_EXTRA_WH_PER_KM[road_surface] / 1000.0

    result = (kwh_per_km * temp_factor) + extra_kwh_km
    return float(max(0.055, result))


def generate_ev_dataset(n_samples: int = 8000, seed: int = 42) -> None:
    print("=== Step 2: Generating Physics-Grounded EV Range Dataset ===")
    rng = np.random.default_rng(seed)
    ev_names = list(EV_SPECS.keys())
    road_types = ["Smooth", "Normal", "Rough"]

    rows = []
    for _ in range(n_samples):
        ev_name = rng.choice(ev_names)
        spec = EV_SPECS[ev_name]
        road = rng.choice(road_types, p=[0.35, 0.35, 0.30])
        speed = float(rng.uniform(15, 130))
        battery_pct = float(rng.uniform(10, 100))
        ambient_temp = float(rng.uniform(0, 48))
        ac_on = int(rng.choice([0, 1], p=[0.35, 0.65]))
        grade_pct = float(rng.uniform(-4.0, 6.0))
        passengers = int(rng.integers(1, 6))

        clean_kwh_km = compute_physics_energy_per_km(
            speed_kmh=speed,
            road_surface=road,
            battery_capacity_kwh=spec["capacity_kwh"],
            mass_kg=spec["mass_kg"],
            cd_a=spec["cd_a"],
            c_rr_base=spec["c_rr_base"],
            drivetrain_eff=spec["drivetrain_eff"],
            aux_kw=spec["aux_kw"],
            ambient_temp_c=ambient_temp,
            ac_on=ac_on,
            elevation_grade_pct=grade_pct,
            passenger_count=passengers,
        )
        # Realistic sensor/wind/traffic noise (~4.5% std)
        noisy_kwh_km = float(np.clip(clean_kwh_km * rng.normal(1.0, 0.045), 0.05, 0.65))
        remaining_energy_kwh = spec["capacity_kwh"] * (battery_pct / 100.0)
        range_km = float(remaining_energy_kwh / noisy_kwh_km)

        rows.append(
            {
                "ev_model": ev_name,
                "battery_capacity_kwh": spec["capacity_kwh"],
                "mass_kg": spec["mass_kg"],
                "cd_a": spec["cd_a"],
                "battery_pct": round(battery_pct, 1),
                "speed_kmh": round(speed, 1),
                "road_surface": road,
                "ambient_temp_c": round(ambient_temp, 1),
                "ac_on": ac_on,
                "elevation_grade_pct": round(grade_pct, 2),
                "passenger_count": passengers,
                "energy_per_km_kwh": round(noisy_kwh_km, 5),
                "predicted_range_km": round(range_km, 2),
            }
        )

    df = pd.DataFrame(rows)
    EV_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(EV_CSV, index=False)
    print(f"Saved {len(df)} EV telemetry records to {EV_CSV}")
    print(df.groupby("road_surface")[["energy_per_km_kwh", "predicted_range_km"]].mean().round(3))


if __name__ == "__main__":
    download_road_dataset(target_per_class=360)
    generate_ev_dataset(n_samples=8000)
