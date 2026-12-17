from typing import Dict, Tuple, Optional, Any


# CPCB NAQI Breakpoint table: (C_low, C_high, I_low, I_high)
BREAKPOINTS = {
    "PM2.5": [(0, 30, 0, 50), (31, 60, 51, 100), (61, 90, 101, 200),
              (91, 120, 201, 300), (121, 250, 301, 400), (250, 500, 401, 500)],
    "PM10":  [(0, 50, 0, 50), (51, 100, 51, 100), (101, 250, 101, 200),
              (251, 350, 201, 300), (351, 430, 301, 400), (430, 600, 401, 500)],
    "NO2":   [(0, 40, 0, 50), (41, 80, 51, 100), (81, 180, 101, 200),
              (181, 280, 201, 300), (281, 400, 301, 400), (400, 600, 401, 500)],
    "SO2":   [(0, 40, 0, 50), (41, 80, 51, 100), (81, 380, 101, 200),
              (381, 800, 201, 300), (801, 1600, 301, 400), (1600, 2000, 401, 500)],
    "CO":    [(0, 1.0, 0, 50), (1.1, 2.0, 51, 100), (2.1, 10.0, 101, 200),
              (10.1, 17.0, 201, 300), (17.1, 34.0, 301, 400), (34.0, 50.0, 401, 500)],
    "O3":    [(0, 50, 0, 50), (51, 100, 51, 100), (101, 168, 101, 200),
              (169, 208, 201, 300), (209, 748, 301, 400), (748, 1000, 401, 500)],
}

def get_sub_index(pollutant: str, conc: float) -> Optional[float]:
    """Calculates sub-index for a single pollutant using linear interpolation."""
    if pollutant not in BREAKPOINTS or conc < 0:
        return None

    for (b_lo, b_hi, i_lo, i_hi) in BREAKPOINTS[pollutant]:
        if b_lo <= conc <= b_hi:
            return round(i_lo + ((i_hi - i_lo) / (b_hi - b_lo)) * (conc - b_lo))

    # If exceeding highest breakpoint, cap at 500
    if conc > BREAKPOINTS[pollutant][-1][1]:
        return 500.0
    return None

def get_aqi_category(aqi: float) -> Tuple[str, str]:
    """Returns the CPCB AQI Category and UI Hex Color."""
    if aqi <= 50:
        return "Good", "#00b050"
    elif aqi <= 100:
        return "Satisfactory", "#92d050"
    elif aqi <= 200:
        return "Moderate", "#fff200"
    elif aqi <= 300:
        return "Poor", "#ff7c80"
    elif aqi <= 400:
        return "Very Poor", "#c00000"
    else:
        return "Severe", "#7030a0"

def calculate_cpcb_aqi(pollutant_values: Dict[str, float]) -> Dict[str, Any]:
    """
    Enforces CPCB Sufficiency:
    1. At least 3 pollutants present.
    2. At least one must be PM2.5 or PM10.
    """
    sub_indices = {}
    for p, val in pollutant_values.items():
        idx = get_sub_index(p, val)
        if idx is not None:
            sub_indices[p] = idx

    # Data Sufficiency Checks
    has_particulate = ("PM2.5" in sub_indices) or ("PM10" in sub_indices)
    has_min_pollutants = len(sub_indices) >= 3

    if not (has_particulate and has_min_pollutants):
        return {
            "aqi": None,
            "status": "Insufficient Data (Requires 3+ pollutants including PM2.5/PM10)",
            "sub_indices": sub_indices
        }

    prominent_pollutant = max(sub_indices, key=sub_indices.get)
    overall_aqi = sub_indices[prominent_pollutant]
    category, color = get_aqi_category(overall_aqi)

    return {
        "aqi": overall_aqi,
        "category": category,
        "color": color,
        "prominent_pollutant": prominent_pollutant,
        "sub_indices": sub_indices,
        "status": "Valid"
    }
