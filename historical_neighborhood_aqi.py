"""AirPulse: build historical neighbourhood IDW estimates and rolling AQI.

Save as: modules/historical_neighborhood_aqi.py
Run from the Airpulse project root:
    python -m modules.historical_neighborhood_aqi

Inputs (read-only):
    data/historical_station_observations_cleaned.csv
    data/neighborhoods.csv
    modules/aqi_calculation.py

Outputs:
    data/historical_neighborhood_estimates.csv
    data/historical_neighborhood_aqi_subindices.csv
    data/historical_neighborhood_aqi.csv
    validation/historical_neighborhood_aqi_summary.csv

Uses the project's selected IDW power (1.0), 25 km donor radius, Person 1's
pollutant breakpoints, rolling windows and data-sufficiency rules. Historical
outputs are explicitly labelled as historical estimates, never live readings.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from modules.aqi_calculation import BREAKPOINTS, get_aqi_category


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
VALIDATION_DIR = BASE_DIR / "validation"

HISTORICAL_FILE = DATA_DIR / "historical_station_observations_cleaned.csv"
NEIGHBORHOODS_FILE = DATA_DIR / "neighborhoods.csv"

ESTIMATES_FILE = DATA_DIR / "historical_neighborhood_estimates.csv"
SUBINDICES_FILE = DATA_DIR / "historical_neighborhood_aqi_subindices.csv"
AQI_FILE = DATA_DIR / "historical_neighborhood_aqi.csv"
SUMMARY_FILE = VALIDATION_DIR / "historical_neighborhood_aqi_summary.csv"

IDW_POWER = 1.0
MAX_DISTANCE_KM = 25.0
MIN_DONOR_STATIONS = 2

SUPPORTED = ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3")
PARTICULATE = {"PM2.5", "PM10"}
EIGHT_HOUR = {"CO", "O3"}


def normalize_pollutant(value: object) -> Optional[str]:
    if pd.isna(value):
        return None
    name = str(value).strip().upper()
    name = name.replace("₂", "2").replace("₃", "3")
    name = name.replace("µ", "U").replace("Μ", "U")
    name = name.replace("MASS", "")
    name = "".join(name.split())
    aliases = {
        "PM25": "PM2.5",
        "PM2.5": "PM2.5",
        "PM10": "PM10",
        "NO2": "NO2",
        "SO2": "SO2",
        "CO": "CO",
        "O3": "O3",
    }
    return aliases.get(name)


def normalize_unit(value: object) -> str:
    if pd.isna(value):
        return ""
    unit = str(value).strip().lower()
    return unit.replace("μ", "µ").replace("³", "3").replace(" ", "")


def convert_concentration(pollutant: str, value: float, unit: str) -> Optional[float]:
    """Convert to the units expected by the existing project breakpoint table."""
    if not math.isfinite(value) or value < 0:
        return None
    if pollutant == "CO":
        if unit in {"µg/m3", "ug/m3"}:
            return value / 1000.0
        if unit == "mg/m3":
            return value
        return None
    if unit in {"µg/m3", "ug/m3"}:
        return value
    return None


def safe_sub_index(pollutant: str, concentration: float) -> Optional[int]:
    """Match the historical AQI module's breakpoint-edge handling."""
    if pollutant not in BREAKPOINTS or not math.isfinite(concentration) or concentration < 0:
        return None

    value = (
        math.floor(concentration * 10 + 1e-9) / 10.0
        if pollutant == "CO"
        else float(math.floor(concentration + 1e-9))
    )
    bands = BREAKPOINTS[pollutant]

    for index, (low, high, index_low, index_high) in enumerate(bands):
        if index < len(bands) - 1 and bands[index + 1][0] <= high:
            inside = value >= low and value < bands[index + 1][0]
        else:
            inside = value >= low and value <= high

        if inside:
            if high == low:
                return int(index_high)
            sub_index = index_low + ((index_high - index_low) / (high - low)) * (value - low)
            return int(round(sub_index))

    if value > bands[-1][1]:
        return 500
    return None


def distance_matrix_km(
    station_lat: np.ndarray,
    station_lon: np.ndarray,
    target_lat: float,
    target_lon: float,
) -> np.ndarray:
    """Vectorized haversine distances from stations to one neighbourhood."""
    earth_radius_km = 6371.0
    lat1 = np.radians(station_lat)
    lon1 = np.radians(station_lon)
    lat2 = math.radians(target_lat)
    lon2 = math.radians(target_lon)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * math.cos(lat2) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * earth_radius_km * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def load_neighborhoods() -> pd.DataFrame:
    if not NEIGHBORHOODS_FILE.is_file():
        raise FileNotFoundError(f"Missing neighbourhood file: {NEIGHBORHOODS_FILE}")
    zones = pd.read_csv(NEIGHBORHOODS_FILE, encoding="utf-8-sig")
    zones.columns = zones.columns.astype(str).str.strip().str.lower()

    required = {"zone_id", "zone_name", "latitude", "longitude"}
    missing = required - set(zones.columns)
    if missing:
        raise ValueError(f"neighborhoods.csv missing columns: {sorted(missing)}")

    for column in ("latitude", "longitude"):
        zones[column] = pd.to_numeric(zones[column], errors="coerce")
    zones = zones.dropna(subset=["zone_id", "zone_name", "latitude", "longitude"]).copy()
    if zones.empty:
        raise ValueError("No valid neighbourhood coordinates were found.")
    return zones


def load_historical_observations() -> pd.DataFrame:
    if not HISTORICAL_FILE.is_file():
        raise FileNotFoundError(
            f"Missing {HISTORICAL_FILE}. Run the historical cleaning module first."
        )

    header = pd.read_csv(HISTORICAL_FILE, nrows=0, encoding="utf-8-sig")
    available = {str(column).strip().lower() for column in header.columns}
    time_column = "datetime_to_utc" if "datetime_to_utc" in available else "timestamp"
    required = {
        time_column, "station_id", "pollutant", "value", "unit",
        "latitude", "longitude",
    }
    missing = required - available
    if missing:
        raise ValueError(f"Cleaned historical file is missing columns: {sorted(missing)}")

    usecols = list(required)
    for optional in ("station_name", "sensor_id"):
        if optional in available:
            usecols.append(optional)

    print("Loading cleaned historical observations...")
    df = pd.read_csv(
        HISTORICAL_FILE,
        usecols=usecols,
        encoding="utf-8-sig",
        low_memory=False,
        dtype={"station_id": "string"},
    )
    df.columns = df.columns.astype(str).str.strip().str.lower()

    df["timestamp_utc"] = pd.to_datetime(df[time_column], utc=True, errors="coerce").dt.floor("h")
    df["station_id"] = df["station_id"].astype("string").str.strip()
    df["pollutant"] = df["pollutant"].map(normalize_pollutant)
    df["unit_normalized"] = df["unit"].map(normalize_unit)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    df = df.dropna(subset=[
        "timestamp_utc", "station_id", "pollutant", "value", "latitude", "longitude"
    ]).copy()
    df = df[df["pollutant"].isin(SUPPORTED)].copy()

    df["concentration"] = [
        convert_concentration(p, float(v), u)
        for p, v, u in zip(df["pollutant"], df["value"], df["unit_normalized"])
    ]
    df = df.dropna(subset=["concentration"]).copy()
    df = df[df["concentration"] >= 0].copy()

    # Match Person 1's approach: de-duplicate repeated sensor/hour rows, then
    # average distinct sensors into one station/pollutant/hour observation.
    dedup_columns = ["station_id", "pollutant", "timestamp_utc"]
    if "sensor_id" in df.columns:
        df["sensor_id"] = df["sensor_id"].astype("string").fillna("")
        dedup_columns.insert(1, "sensor_id")
    df = df.drop_duplicates(subset=dedup_columns, keep="last")

    if "station_name" not in df.columns:
        df["station_name"] = "Unknown"

    station_hourly = (
        df.groupby(["timestamp_utc", "pollutant", "station_id"], as_index=False)
        .agg(
            value=("concentration", "mean"),
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
            station_name=("station_name", "first"),
        )
    )

    # Retain only stations with valid coordinates and report the actual source period.
    station_hourly = station_hourly.replace([np.inf, -np.inf], np.nan)
    station_hourly = station_hourly.dropna(subset=["value", "latitude", "longitude"])
    station_hourly = station_hourly[
        station_hourly["latitude"].between(-90, 90)
        & station_hourly["longitude"].between(-180, 180)
    ].copy()

    if station_hourly.empty:
        raise RuntimeError("No supported historical station observations remain after cleaning.")

    print(f"Station-pollutant-hour records: {len(station_hourly):,}")
    print(f"Stations: {station_hourly['station_id'].nunique():,}")
    print(f"Time range: {station_hourly['timestamp_utc'].min()} to {station_hourly['timestamp_utc'].max()}")
    print(f"Supported pollutants: {', '.join(sorted(station_hourly['pollutant'].unique()))}")
    return station_hourly


def build_historical_idw(
    station_hourly: pd.DataFrame, zones: pd.DataFrame
) -> pd.DataFrame:
    """Estimate each zone/pollutant/hour from nearby station observations."""
    rows: list[dict] = []
    snapshots = station_hourly.groupby(["timestamp_utc", "pollutant"], sort=False)
    total = snapshots.ngroups

    print(f"\nBuilding historical IDW estimates from {total:,} hourly pollutant snapshots...")
    for group_number, ((timestamp, pollutant), group) in enumerate(snapshots, start=1):
        group = group.drop_duplicates("station_id", keep="last")
        station_lat = group["latitude"].to_numpy(dtype=float)
        station_lon = group["longitude"].to_numpy(dtype=float)
        station_values = group["value"].to_numpy(dtype=float)
        station_ids = group["station_id"].astype(str).to_numpy()

        for zone in zones.itertuples(index=False):
            distances = distance_matrix_km(
                station_lat, station_lon, float(zone.latitude), float(zone.longitude)
            )
            mask = np.isfinite(distances) & (distances <= MAX_DISTANCE_KM)
            if int(mask.sum()) < MIN_DONOR_STATIONS:
                continue

            selected_distances = distances[mask]
            selected_values = station_values[mask]
            selected_ids = station_ids[mask]

            exact = np.where(selected_distances < 1e-9)[0]
            if len(exact):
                estimate = float(selected_values[exact[0]])
            else:
                weights = 1.0 / np.power(selected_distances, IDW_POWER)
                estimate = float(np.sum(weights * selected_values) / np.sum(weights))

            count = int(len(selected_ids))
            nearest = float(np.min(selected_distances))
            confidence = (
                "High" if count >= 5 and nearest <= 5.0
                else "Medium" if count >= 3 and nearest <= 15.0
                else "Low"
            )
            rows.append({
                "zone_id": str(zone.zone_id),
                "zone_name": str(zone.zone_name),
                "timestamp_utc": timestamp,
                "pollutant": pollutant,
                "estimate": estimate,
                "unit": "mg/m3" if pollutant == "CO" else "µg/m3",
                "station_count": count,
                "nearest_station_km": round(nearest, 3),
                "confidence": confidence,
                "data_type": "Historical IDW estimate",
                "idw_power": IDW_POWER,
                "max_distance_km": MAX_DISTANCE_KM,
            })

        if group_number % 5000 == 0 or group_number == total:
            print(f"Processed snapshots: {group_number:,}/{total:,}")

    estimates = pd.DataFrame(rows)
    if estimates.empty:
        raise RuntimeError(
            "No historical neighbourhood estimates were produced. "
            "Check station coordinates and the 25 km radius."
        )

    estimates = estimates.sort_values(
        ["zone_id", "pollutant", "timestamp_utc"]
    ).reset_index(drop=True)
    estimates.to_csv(ESTIMATES_FILE, index=False, encoding="utf-8-sig")
    print(f"\nHistorical IDW rows: {len(estimates):,}")
    print(f"Saved: {ESTIMATES_FILE}")
    return estimates


def build_historical_subindices(estimates: pd.DataFrame) -> pd.DataFrame:
    """Apply Person 1's rolling windows and coverage rules to each zone series."""
    frames = []
    groups = estimates.groupby(["zone_id", "zone_name", "pollutant"], sort=False)
    total = groups.ngroups

    print(f"\nCalculating rolling AQI sub-indices for {total} zone-pollutant series...")
    for group_number, ((zone_id, zone_name, pollutant), group) in enumerate(groups, start=1):
        hourly = (
            group.sort_values("timestamp_utc")
            .drop_duplicates("timestamp_utc", keep="last")
            .set_index("timestamp_utc")["estimate"]
            .astype(float)
        )

        rolling_24 = hourly.rolling("24h", closed="right", min_periods=1).agg(["mean", "count"])
        window_hours = 8 if pollutant in EIGHT_HOUR else 24
        rolling_window = (
            hourly.rolling("8h", closed="right", min_periods=1).agg(["mean", "count"])
            if window_hours == 8 else rolling_24
        )

        valid_24 = rolling_24["count"].fillna(0).astype(int)
        valid_window = rolling_window["count"].fillna(0).astype(int)

        # Same project coverage policy as historical_aqi.py:
        # >=16 observations in 24h; CO/O3 additionally need >=8 in 8h.
        coverage_ok = valid_24.ge(16)
        coverage_ok &= valid_window.ge(8 if window_hours == 8 else 16)

        sub_indices = []
        statuses = []
        for mean_value, ok in zip(rolling_window["mean"], coverage_ok):
            if pd.isna(mean_value):
                sub_indices.append(None)
                statuses.append("No rolling average")
            elif not ok:
                sub_indices.append(None)
                statuses.append("Insufficient hourly coverage")
            else:
                sub_index = safe_sub_index(pollutant, float(mean_value))
                sub_indices.append(sub_index)
                statuses.append(
                    "Calculated" if sub_index is not None
                    else "Outside configured breakpoints"
                )

        frames.append(pd.DataFrame({
            "zone_id": zone_id,
            "zone_name": zone_name,
            "timestamp_utc": hourly.index,
            "pollutant": pollutant,
            "rolling_mean": rolling_window["mean"].to_numpy(),
            "aqi_unit": "mg/m3" if pollutant == "CO" else "µg/m3",
            "window_hours": window_hours,
            "valid_hours_24h": valid_24.to_numpy(),
            "valid_hours_window": valid_window.to_numpy(),
            "sub_index": sub_indices,
            "sub_index_status": statuses,
        }))

        if group_number % 3 == 0 or group_number == total:
            print(f"Processed zone-pollutant series: {group_number}/{total}")

    if not frames:
        raise RuntimeError("No neighbourhood sub-index series could be generated.")

    subindices = pd.concat(frames, ignore_index=True)
    subindices.to_csv(SUBINDICES_FILE, index=False, encoding="utf-8-sig")
    print(f"Saved: {SUBINDICES_FILE}")
    return subindices


def build_overall_aqi(subindices: pd.DataFrame) -> pd.DataFrame:
    index_columns = ["zone_id", "zone_name", "timestamp_utc"]
    wide = subindices.pivot_table(
        index=index_columns, columns="pollutant", values="sub_index", aggfunc="first"
    ).reindex(columns=list(SUPPORTED))
    wide.columns = [f"{pollutant}_sub_index" for pollutant in wide.columns]
    result = wide.reset_index()

    aqi_values = []
    categories = []
    colors = []
    dominant = []
    statuses = []
    counts = []

    for _, row in result.iterrows():
        valid = {
            pollutant: float(row[f"{pollutant}_sub_index"])
            for pollutant in SUPPORTED
            if pd.notna(row.get(f"{pollutant}_sub_index"))
        }
        sufficient = len(valid) >= 3 and any(p in valid for p in PARTICULATE)
        counts.append(len(valid))

        if sufficient:
            prominent = max(valid, key=valid.get)
            aqi = int(valid[prominent])
            category, color = get_aqi_category(aqi)
            aqi_values.append(aqi)
            categories.append(category)
            colors.append(color)
            dominant.append(prominent)
            statuses.append("Valid")
        else:
            aqi_values.append(None)
            categories.append(None)
            colors.append(None)
            dominant.append(None)
            statuses.append("Insufficient data (requires 3+ pollutants including PM2.5/PM10)")

    result["aqi"] = aqi_values
    result["category"] = categories
    result["color"] = colors
    result["dominant_pollutant"] = dominant
    result["valid_pollutant_count"] = counts
    result["status"] = statuses
    result["method"] = "Historical IDW + Person 1 CPCB-style rolling averages and coverage checks"
    result["data_type"] = "Historical estimate"
    return result.sort_values(["zone_id", "timestamp_utc"]).reset_index(drop=True)


def write_summary(estimates: pd.DataFrame, aqi: pd.DataFrame) -> None:
    rows = []
    for zone_id, group in estimates.groupby("zone_id"):
        zone_name = str(group["zone_name"].iloc[0])
        zone_aqi = aqi[aqi["zone_id"] == zone_id] if not aqi.empty else pd.DataFrame()
        rows.append({
            "zone_id": zone_id,
            "zone_name": zone_name,
            "historical_idw_rows": len(group),
            "pollutants_estimated": int(group["pollutant"].nunique()),
            "first_estimate_utc": group["timestamp_utc"].min(),
            "last_estimate_utc": group["timestamp_utc"].max(),
            "aqi_timestamp_rows": len(zone_aqi),
            "valid_aqi_rows": int(zone_aqi["aqi"].notna().sum()) if not zone_aqi.empty else 0,
            "insufficient_aqi_rows": int(zone_aqi["aqi"].isna().sum()) if not zone_aqi.empty else 0,
        })
    pd.DataFrame(rows).to_csv(SUMMARY_FILE, index=False, encoding="utf-8-sig")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    zones = load_neighborhoods()
    station_hourly = load_historical_observations()
    estimates = build_historical_idw(station_hourly, zones)
    subindices = build_historical_subindices(estimates)
    aqi = build_overall_aqi(subindices)

    aqi.to_csv(AQI_FILE, index=False, encoding="utf-8-sig")
    write_summary(estimates, aqi)

    valid_total = int(aqi["aqi"].notna().sum()) if not aqi.empty else 0
    print("\nHISTORICAL NEIGHBOURHOOD AQI BUILD COMPLETED")
    print(f"Historical IDW estimates: {len(estimates):,}")
    print(f"Neighbourhood AQI timestamp rows: {len(aqi):,}")
    print(f"Valid historical neighbourhood AQI rows: {valid_total:,}")
    print(f"Estimates: {ESTIMATES_FILE}")
    print(f"Sub-indices: {SUBINDICES_FILE}")
    print(f"AQI history: {AQI_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    print("\nThese are historical estimates, not current live AQI readings.")


if __name__ == "__main__":
    main()
