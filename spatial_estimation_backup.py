"""
AirPulse Person 2: production hyperlocal spatial estimation (IDW).

Save as:
    Airpulse/modules/spatial_estimation.py

Run from the Airpulse project root:
    python -m modules.spatial_estimation

Inputs:
    data/observations.csv       (tab-separated OpenAQ current observations)
    data/neighborhoods.csv      (comma-separated zone coordinates)

Output:
    data/neighborhood_estimates.csv

This version:
- Uses IDW power 1.0, selected using the earlier 80% validation period.
- Uses each monitoring station once per pollutant/unit (latest valid reading),
  so multiple observations from the same station do not inflate its weight.
- Filters stale readings and distant stations.
- Calculates transparent confidence metadata using station count,
  nearest distance, median age and oldest contributing reading.
- Preserves compatible output columns used by the forecast pipeline.
"""

from __future__ import annotations

from datetime import datetime, timezone
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path
import sys

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

OBSERVATIONS_FILE = DATA_DIR / "observations.csv"
NEIGHBORHOODS_FILE = DATA_DIR / "neighborhoods.csv"
ESTIMATES_FILE = DATA_DIR / "neighborhood_estimates.csv"

# Selected from the time-ordered training comparison:
# p=1 had the lowest training MAE/RMSE for all 8 pollutant/unit groups.
IDW_POWER = 1.0

MAX_DISTANCE_KM = 25.0
MAX_AGE_MINUTES = 180.0
FUTURE_CLOCK_TOLERANCE_MINUTES = 5.0

OBSERVATION_COLUMNS = [
    "station_id",
    "latitude",
    "longitude",
    "pollutant",
    "value",
    "unit",
    "timestamp",
]


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance using the haversine formula."""
    earth_radius_km = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        sin(delta_lat / 2.0) ** 2
        + cos(lat1) * cos(lat2) * sin(delta_lon / 2.0) ** 2
    )
    a = min(1.0, max(0.0, a))
    return 2.0 * earth_radius_km * atan2(sqrt(a), sqrt(1.0 - a))


def _normalise_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read current observations (TSV) and neighbourhood coordinates (CSV)."""
    if not OBSERVATIONS_FILE.is_file():
        raise FileNotFoundError(f"Observations file not found: {OBSERVATIONS_FILE}")
    if not NEIGHBORHOODS_FILE.is_file():
        raise FileNotFoundError(f"Neighbourhood file not found: {NEIGHBORHOODS_FILE}")

    print("Loading current station observations and neighbourhoods...")

    observations = pd.read_csv(
        OBSERVATIONS_FILE,
        sep="\t",
        encoding="utf-8-sig",
        low_memory=False,
    )
    neighborhoods = pd.read_csv(
        NEIGHBORHOODS_FILE,
        encoding="utf-8-sig",
    )

    observations.columns = observations.columns.astype(str).str.strip()
    neighborhoods.columns = neighborhoods.columns.astype(str).str.strip()

    # Support a station label if present, but it is not required for IDW.
    missing = [c for c in OBSERVATION_COLUMNS if c not in observations.columns]
    if missing:
        raise ValueError(
            "observations.csv is missing required columns: " + ", ".join(missing)
        )

    zone_required = ["zone_id", "zone_name", "latitude", "longitude"]
    zone_missing = [c for c in zone_required if c not in neighborhoods.columns]
    if zone_missing:
        raise ValueError(
            "neighborhoods.csv is missing required columns: "
            + ", ".join(zone_missing)
        )

    for column in ["station_id", "pollutant", "unit"]:
        observations[column] = _normalise_text(observations[column])

    for column in ["value", "latitude", "longitude"]:
        observations[column] = pd.to_numeric(
            observations[column], errors="coerce"
        )

    observations["timestamp"] = pd.to_datetime(
        observations["timestamp"], utc=True, errors="coerce"
    )

    for column in ["latitude", "longitude"]:
        neighborhoods[column] = pd.to_numeric(
            neighborhoods[column], errors="coerce"
        )

    neighborhoods["zone_id"] = _normalise_text(neighborhoods["zone_id"])
    neighborhoods["zone_name"] = _normalise_text(neighborhoods["zone_name"])

    observations = observations.dropna(
        subset=[
            "station_id", "latitude", "longitude", "pollutant",
            "unit", "value", "timestamp",
        ]
    ).copy()

    observations = observations[
        (observations["station_id"] != "")
        & (observations["pollutant"] != "")
        & (observations["unit"] != "")
        & (observations["value"] >= 0)
        & observations["latitude"].between(-90, 90)
        & observations["longitude"].between(-180, 180)
    ].copy()

    neighborhoods = neighborhoods.dropna(
        subset=["zone_id", "zone_name", "latitude", "longitude"]
    ).copy()

    if neighborhoods.empty:
        raise ValueError("No valid neighbourhood rows were found.")

    now = pd.Timestamp.now(tz="UTC")
    observations["age_minutes"] = (
        now - observations["timestamp"]
    ).dt.total_seconds() / 60.0

    observations = observations[
        observations["age_minutes"].between(
            -FUTURE_CLOCK_TOLERANCE_MINUTES,
            MAX_AGE_MINUTES,
        )
    ].copy()

    # A station may have more than one record for a pollutant/unit.
    # Keep its most recent reading only, so station count means unique stations.
    observations = observations.sort_values("timestamp")
    observations = observations.drop_duplicates(
        subset=["station_id", "pollutant", "unit"],
        keep="last",
    )

    print(f"Usable recent station readings: {len(observations):,}")
    print(f"Unique stations: {observations['station_id'].nunique():,}")
    print(f"Neighbourhoods: {len(neighborhoods):,}")

    return observations, neighborhoods


def estimate_pollutant(
    observations: pd.DataFrame,
    zone_latitude: float,
    zone_longitude: float,
    pollutant: str,
    unit: str,
) -> dict[str, object]:
    """Estimate one pollutant/unit at one zone using unique station readings."""
    matches = observations[
        observations["pollutant"].str.casefold() == str(pollutant).casefold()
    ]
    matches = matches[
        matches["unit"].str.casefold() == str(unit).casefold()
    ].copy()

    usable: list[dict[str, object]] = []
    now = datetime.now(timezone.utc)

    for row in matches.itertuples(index=False):
        timestamp = pd.Timestamp(row.timestamp).to_pydatetime()
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)

        age_minutes = (now - timestamp).total_seconds() / 60.0
        if age_minutes < -FUTURE_CLOCK_TOLERANCE_MINUTES:
            continue
        if age_minutes > MAX_AGE_MINUTES:
            continue

        distance = distance_km(
            float(zone_latitude),
            float(zone_longitude),
            float(row.latitude),
            float(row.longitude),
        )
        if distance > MAX_DISTANCE_KM:
            continue

        usable.append(
            {
                "station_id": str(row.station_id),
                "value": float(row.value),
                "distance_km": distance,
                "timestamp": timestamp,
                "age_minutes": max(0.0, age_minutes),
            }
        )

    if not usable:
        return {
            "status": "insufficient_data",
            "estimate": None,
            "station_count": 0,
            "nearest_station_km": None,
            "confidence": "Insufficient data",
            "source_stations": [],
            "latest_source_timestamp": None,
            "median_source_age_minutes": None,
            "oldest_source_age_minutes": None,
        }

    # Exact-coordinate match takes precedence over other stations.
    exact_matches = [
        item for item in usable if float(item["distance_km"]) < 1e-9
    ]
    if exact_matches:
        estimate = sum(float(item["value"]) for item in exact_matches) / len(
            exact_matches
        )
    else:
        weights = [
            1.0 / float(item["distance_km"]) ** IDW_POWER for item in usable
        ]
        weighted_values = [
            float(item["value"]) * weight
            for item, weight in zip(usable, weights)
        ]
        estimate = sum(weighted_values) / sum(weights)

    station_count = len(usable)
    nearest_distance = min(float(item["distance_km"]) for item in usable)
    ages = [float(item["age_minutes"]) for item in usable]
    median_age = float(pd.Series(ages).median())
    oldest_age = max(ages)
    latest_timestamp = max(item["timestamp"] for item in usable)

    # Conservative, explainable confidence rules.
    if (
        station_count >= 3
        and nearest_distance <= 5.0
        and median_age <= 60.0
        and oldest_age <= MAX_AGE_MINUTES
    ):
        confidence = "High"
    elif (
        station_count >= 2
        and nearest_distance <= 15.0
        and median_age <= 120.0
        and oldest_age <= MAX_AGE_MINUTES
    ):
        confidence = "Medium"
    else:
        confidence = "Low"

    return {
        "status": "estimated",
        "estimate": estimate,
        "station_count": station_count,
        "nearest_station_km": nearest_distance,
        "confidence": confidence,
        "source_stations": [str(item["station_id"]) for item in usable],
        "latest_source_timestamp": latest_timestamp.isoformat(),
        "median_source_age_minutes": median_age,
        "oldest_source_age_minutes": oldest_age,
    }


def build_zone_estimates(
    observations: pd.DataFrame,
    neighborhoods: pd.DataFrame,
) -> pd.DataFrame:
    """Create an estimate for every neighbourhood and pollutant/unit pair."""
    if observations.empty:
        raise ValueError(
            "No recent valid station observations remain after quality, "
            "age and coordinate filtering."
        )

    pollutant_units = (
        observations[["pollutant", "unit"]]
        .drop_duplicates()
        .sort_values(["pollutant", "unit"])
    )

    results: list[dict[str, object]] = []

    for zone in neighborhoods.itertuples(index=False):
        print(f"\nEstimating {zone.zone_name} ({zone.zone_id})...")

        for pollutant_unit in pollutant_units.itertuples(index=False):
            result = estimate_pollutant(
                observations,
                float(zone.latitude),
                float(zone.longitude),
                str(pollutant_unit.pollutant),
                str(pollutant_unit.unit),
            )

            results.append(
                {
                    "zone_id": str(zone.zone_id),
                    "zone_name": str(zone.zone_name),
                    "latitude": float(zone.latitude),
                    "longitude": float(zone.longitude),
                    "pollutant": str(pollutant_unit.pollutant),
                    "unit": str(pollutant_unit.unit),
                    "idw_power": IDW_POWER,
                    "max_distance_km": MAX_DISTANCE_KM,
                    "max_age_minutes": MAX_AGE_MINUTES,
                    **result,
                }
            )

    return pd.DataFrame(results)


def main() -> None:
    observations, neighborhoods = load_data()

    print(f"\nIDW power: {IDW_POWER}")
    print(f"Maximum station distance: {MAX_DISTANCE_KM} km")
    print(f"Maximum observation age: {MAX_AGE_MINUTES:.0f} minutes")
    print("One latest reading per station/pollutant/unit is used.")

    estimates = build_zone_estimates(observations, neighborhoods)

    if estimates.empty:
        raise RuntimeError("No neighbourhood estimates were generated.")

    ESTIMATES_FILE.parent.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(ESTIMATES_FILE, index=False, encoding="utf-8-sig")

    print("\nNEIGHBOURHOOD IDW ESTIMATES")
    display_columns = [
        "zone_id",
        "zone_name",
        "pollutant",
        "unit",
        "status",
        "estimate",
        "station_count",
        "nearest_station_km",
        "confidence",
        "latest_source_timestamp",
    ]
    print(estimates[display_columns].round(3).to_string(index=False))

    print("\nCONFIDENCE COUNTS")
    print(
        estimates.groupby(["zone_id", "confidence"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    print("\nSUCCESS")
    print("Rows saved:", len(estimates))
    print("Output:", ESTIMATES_FILE)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nSPATIAL ESTIMATION FAILED: {exc}", file=sys.stderr)
        raise
