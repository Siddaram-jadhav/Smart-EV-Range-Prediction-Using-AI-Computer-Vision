"""End-to-end verification test for DriveSenseEV backend modules."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.charging import plan_charging_stops, suggest_charging
from utils.image_processing import aggregate_road_results, analyze_road_image
from utils.prediction import build_speed_curve, calculate_range

print("1. Testing Hybrid Vision Model + OpenCV Overlays...")
samples = [sorted((ROOT / "dataset" / "samples" / c).glob("*.jpg"))[0] for c in ["Smooth", "Normal", "Rough"]]
results = []
for p in samples:
    r = analyze_road_image(p, include_overlay=True)
    results.append(r)
    assert r["overlay"].shape == (315, 420, 3), f"Bad overlay shape: {r['overlay'].shape}"
    assert abs(sum(r["probabilities"].values()) - 100.0) < 0.2, f"Bad probs: {r['probabilities']}"
    print(f"   {p.name:42s} -> {r['road_type']:6s} ({r['confidence']:5.1f}%) | {r['latency_ms']:5.1f} ms | idx={r['texture']['roughness_index']}")

agg = aggregate_road_results(results)
print(f"   Aggregated: {agg['road_surface']} ({agg['confidence']:.1f}%) | counts={agg['class_counts']} | model={results[0]['model_source']}")

print("\n2. Testing EV Range ML Model...")
df_smooth, mname, cap = build_speed_curve(75, "Smooth", route_distance_km=145, ev_model="Tata Nexon EV LR")
df_rough, _, _ = build_speed_curve(75, "Rough", route_distance_km=145, ev_model="Tata Nexon EV LR")
best_s = df_smooth.loc[df_smooth["Distance"].idxmax()]
best_r = df_rough.loc[df_rough["Distance"].idxmax()]
print(f"   Model: {mname} | Cap: {cap} kWh")
print(f"   Smooth best: {best_s['Distance']:.1f} km @ {int(best_s['Speed'])} km/h ({best_s['Energy_Wh_km']:.1f} Wh/km)")
print(f"   Rough  best: {best_r['Distance']:.1f} km @ {int(best_r['Speed'])} km/h ({best_r['Energy_Wh_km']:.1f} Wh/km)")
assert calculate_range(75, 60, "Smooth") > calculate_range(75, 60, "Rough")

print("\n3. Testing Charging Planner...")
plan_ok = plan_charging_stops(145, float(best_s["Distance"]), cap, 75, float(best_s["Energy_Wh_km"]) / 1000.0, "Bangalore", "Mysore")
plan_no = plan_charging_stops(320, float(best_r["Distance"]), cap, 75, float(best_r["Energy_Wh_km"]) / 1000.0, "Bangalore", "Chennai")
assert not plan_ok["needs_charging"]
assert plan_no["needs_charging"] and plan_no["stops_needed"] >= 1
print(f"   Bangalore -> Mysore (145 km, Smooth): feasible, arrival={plan_ok['energy_arrival_pct']}%")
print(f"   Bangalore -> Chennai (320 km, Rough): deficit={plan_no['deficit_kwh']} kWh, stops={plan_no['stops_needed']}, 120kW={plan_no['est_charge_min_120kw']} min, cost=Rs.{plan_no['est_cost_inr']:.0f}")
print(f"   Primary Bangalore charger: {suggest_charging('Bangalore')}")
print("\n=== ALL BACKEND END-TO-END CHECKS PASSED ===")
