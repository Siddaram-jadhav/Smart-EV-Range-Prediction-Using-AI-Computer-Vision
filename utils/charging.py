"""EV charging station directory and smart trip charging planner."""

from __future__ import annotations

import math
from typing import Any

# Curated real-world-style Indian EV fast-charging hubs (approximate coordinates)
CHARGING_STATIONS: dict[str, list[dict[str, Any]]] = {
    "Bangalore": [
        {"name": "BESCOM MG Road Fast Hub", "area": "MG Road", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 12.9756, "lon": 77.6066, "cost_per_kwh": 14.0},
        {"name": "Zeon Electronic City Plaza", "area": "Electronic City", "power_kw": 120, "connectors": "CCS2", "lat": 12.8452, "lon": 77.6602, "cost_per_kwh": 18.0},
        {"name": "Tata Power Indiranagar Hub", "area": "Indiranagar", "power_kw": 50, "connectors": "CCS2, CHAdeMO", "lat": 12.9784, "lon": 77.6408, "cost_per_kwh": 16.0},
    ],
    "Mysore": [
        {"name": "Mysore Central EV Station", "area": "Sayyaji Rao Road", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 12.3051, "lon": 76.6551, "cost_per_kwh": 15.0},
        {"name": "Zeon Highway Stop Mandya-Mysore", "area": "Ring Road", "power_kw": 120, "connectors": "CCS2", "lat": 12.3372, "lon": 76.6197, "cost_per_kwh": 18.5},
    ],
    "Chennai": [
        {"name": "T Nagar EV Fast Hub", "area": "T Nagar", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 13.0418, "lon": 80.2341, "cost_per_kwh": 16.0},
        {"name": "Statiq OMR Tech Corridor", "area": "Sholinganallur", "power_kw": 120, "connectors": "CCS2", "lat": 12.9010, "lon": 80.2279, "cost_per_kwh": 18.0},
    ],
    "Hyderabad": [
        {"name": "Banjara Hills Charging Plaza", "area": "Banjara Hills", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 17.4156, "lon": 78.4347, "cost_per_kwh": 15.5},
        {"name": "Tata Power HITEC City Hub", "area": "Madhapur", "power_kw": 120, "connectors": "CCS2", "lat": 17.4483, "lon": 78.3915, "cost_per_kwh": 17.5},
    ],
    "Mumbai": [
        {"name": "Tata Power BKC SuperHub", "area": "Bandra Kurla Complex", "power_kw": 120, "connectors": "CCS2, Type 2", "lat": 19.0653, "lon": 72.8681, "cost_per_kwh": 19.0},
        {"name": "Jio-bp Pulse Lower Parel", "area": "Lower Parel", "power_kw": 60, "connectors": "CCS2", "lat": 18.9977, "lon": 72.8289, "cost_per_kwh": 18.0},
    ],
    "Pune": [
        {"name": "Statiq Hinjewadi IT Park Hub", "area": "Hinjewadi", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 18.5913, "lon": 73.7389, "cost_per_kwh": 16.5},
        {"name": "Tata Power Expressway Plaza", "area": "Wakad", "power_kw": 120, "connectors": "CCS2", "lat": 18.5987, "lon": 73.7618, "cost_per_kwh": 18.5},
    ],
    "Delhi": [
        {"name": "EESL Connaught Place EV Hub", "area": "Connaught Place", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 28.6315, "lon": 77.2167, "cost_per_kwh": 14.5},
        {"name": "BluSmart Aerocity Fast Plaza", "area": "Aerocity", "power_kw": 120, "connectors": "CCS2", "lat": 28.5508, "lon": 77.1206, "cost_per_kwh": 17.0},
    ],
    "Gurugram": [
        {"name": "Statiq CyberHub EV Station", "area": "DLF Cyber City", "power_kw": 120, "connectors": "CCS2, Type 2", "lat": 28.4950, "lon": 77.0895, "cost_per_kwh": 17.0},
    ],
    "Noida": [
        {"name": "Tata Power Sector 18 Hub", "area": "Sector 18", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 28.5706, "lon": 77.3210, "cost_per_kwh": 15.0},
    ],
    "Ahmedabad": [
        {"name": "Adani Total Gas SG Highway Hub", "area": "SG Highway", "power_kw": 120, "connectors": "CCS2", "lat": 23.0300, "lon": 72.5070, "cost_per_kwh": 16.0},
    ],
    "Kolkata": [
        {"name": "NKDA New Town EV Plaza", "area": "New Town", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 22.5867, "lon": 88.4775, "cost_per_kwh": 15.5},
    ],
    "Kochi": [
        {"name": "KSEB Edappally Fast Station", "area": "Edappally", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 10.0261, "lon": 76.3085, "cost_per_kwh": 14.0},
    ],
    "Jaipur": [
        {"name": "Statiq Malviya Nagar Hub", "area": "Malviya Nagar", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 26.8549, "lon": 75.8051, "cost_per_kwh": 16.0},
    ],
    "Coimbatore": [
        {"name": "Zeon Avinashi Road Fast Hub", "area": "Peelamedu", "power_kw": 120, "connectors": "CCS2", "lat": 11.0283, "lon": 77.0029, "cost_per_kwh": 17.5},
    ],
    "Indore": [
        {"name": "Tata Power Vijay Nagar Hub", "area": "Vijay Nagar", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 22.7533, "lon": 75.8937, "cost_per_kwh": 15.5},
    ],
    "Nagpur": [
        {"name": "Jio-bp Wardha Road EV Plaza", "area": "Wardha Road", "power_kw": 60, "connectors": "CCS2", "lat": 21.1045, "lon": 79.0695, "cost_per_kwh": 16.5},
    ],
    "Goa": [
        {"name": "CESL Panaji Waterfront Hub", "area": "Panaji", "power_kw": 60, "connectors": "CCS2, Type 2", "lat": 15.4989, "lon": 73.8278, "cost_per_kwh": 16.0},
    ],
}

# Popular highway corridor intermediate suggestions (normalized lowercase tuple)
CORRIDOR_STOPS: dict[tuple[str, str], list[str]] = {
    ("bangalore", "mysore"): ["Ramanagara EV Plaza (50 kW)", "Mandya Zeon Hub (120 kW)"],
    ("bangalore", "chennai"): ["Krishnagiri Highway Hub (120 kW)", "Vellore Tata Power Plaza (60 kW)"],
    ("bangalore", "hyderabad"): ["Anantapur Zeon Fast Stop (120 kW)", "Kurnool Highway Plaza (60 kW)"],
    ("mumbai", "pune"): ["Khalapur Food Mall Charger (120 kW)", "Lonavala Expressway Hub (60 kW)"],
    ("delhi", "jaipur"): ["Behror Statiq Highway Hub (120 kW)", "Shahpura Fast Stop (60 kW)"],
    ("mumbai", "goa"): ["Chiplun DC Fast Stop (60 kW)", "Ratnagiri Highway Hub (60 kW)"],
}

# Backward-compatible flat dict
charging_stations = {
    city: stations[0]["name"] for city, stations in CHARGING_STATIONS.items()
}


def get_available_cities() -> list[str]:
    """Return sorted list of supported cities."""
    return sorted(CHARGING_STATIONS.keys())


def _match_city(city: str) -> str | None:
    if not city:
        return None
    norm = city.strip().lower()
    for key in CHARGING_STATIONS:
        if key.lower() == norm or norm in key.lower():
            return key
    return None


def get_stations(city: str) -> list[dict[str, Any]]:
    """Return list of charging station dicts for the given city."""
    matched = _match_city(city)
    if matched:
        return CHARGING_STATIONS[matched]
    return []


def suggest_charging(city: str) -> str:
    """Return primary charging station name for a city (backward compatible)."""
    stations = get_stations(city)
    if stations:
        s = stations[0]
        return f"{s['name']} ({s['power_kw']} kW DC · {s['connectors']})"
    if city and city.strip():
        return f"Search CCS2 fast chargers near {city.strip()} (PlugShare / Statiq / Tata Power EZ)"
    return "Enter a city name to see nearby fast-charging hubs"


def get_corridor_stops(start_city: str, end_city: str) -> list[str]:
    """Return known highway fast-charging stops between two cities."""
    a = (start_city or "").strip().lower()
    b = (end_city or "").strip().lower()
    if (a, b) in CORRIDOR_STOPS:
        return CORRIDOR_STOPS[(a, b)]
    if (b, a) in CORRIDOR_STOPS:
        return list(reversed(CORRIDOR_STOPS[(b, a)]))
    return []


def plan_charging_stops(
    distance_km: float,
    max_range_km: float,
    battery_capacity_kwh: float,
    battery_pct: float,
    energy_per_km_kwh: float,
    start_city: str = "",
    end_city: str = "",
    reserve_pct: float = 15.0,
) -> dict[str, Any]:
    """Compute energy deficit, stops needed, fast-charge time, and cost."""
    current_energy = battery_capacity_kwh * (battery_pct / 100.0)
    reserve_energy = battery_capacity_kwh * (reserve_pct / 100.0)
    required_energy = distance_km * energy_per_km_kwh + reserve_energy

    deficit_kwh = max(0.0, required_energy - current_energy)
    usable_full_charge_kwh = max(1.0, battery_capacity_kwh * (0.80 - reserve_pct / 100.0))

    if deficit_kwh <= 0:
        return {
            "needs_charging": False,
            "deficit_kwh": 0.0,
            "stops_needed": 0,
            "est_charge_min_60kw": 0,
            "est_charge_min_120kw": 0,
            "est_cost_inr": 0.0,
            "corridor_stops": get_corridor_stops(start_city, end_city),
            "start_stations": get_stations(start_city),
            "end_stations": get_stations(end_city),
            "energy_arrival_pct": round(
                max(0.0, ((current_energy - distance_km * energy_per_km_kwh) / battery_capacity_kwh) * 100.0),
                1,
            ),
        }

    stops_needed = max(1, math.ceil(deficit_kwh / usable_full_charge_kwh))
    # Assume 90% charging efficiency
    energy_drawn_kwh = deficit_kwh / 0.90
    charge_min_60kw = int(round((energy_drawn_kwh / 55.0) * 60))
    charge_min_120kw = int(round((energy_drawn_kwh / 105.0) * 60))
    avg_tariff_inr = 16.5
    est_cost_inr = round(energy_drawn_kwh * avg_tariff_inr, 0)

    return {
        "needs_charging": True,
        "deficit_kwh": round(deficit_kwh, 2),
        "stops_needed": stops_needed,
        "est_charge_min_60kw": charge_min_60kw,
        "est_charge_min_120kw": charge_min_120kw,
        "est_cost_inr": est_cost_inr,
        "corridor_stops": get_corridor_stops(start_city, end_city),
        "start_stations": get_stations(start_city),
        "end_stations": get_stations(end_city),
        "energy_arrival_pct": 0.0,
    }
