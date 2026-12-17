"""
AirPulse Person 2: hyperlocal IDW estimation with transparent freshness.

Save as:
    Airpulse/modules/spatial_estimation.py

Run from the Airpulse project root:
    python -m modules.spatial_estimation

Inputs:
    data/observations.csv (tab-separated OpenAQ observations)
    data/neighborhoods.csv (CSV zone coordinates)

Output:
    data/neighborhood_estimates.csv

Freshness policy:
- Up to 3 hours: Fresh
- More than 3 and up to 6 hours: Delayed
- Older than 6 hours: Excluded
- High confidence requires all contributing readings to be <= 3 hours old.
- Delayed readings can produce at most Medium confidence.

IDW power 1.0 was selected from the earlier-period training comparison.
One latest reading per station/pollutant/unit is used to avoid double-weighting
stations with multiple sensor records.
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

IDW_POWER = 1.0
MAX_DISTANCE_KM = 25.0
FRESH_AGE_MINUTES = 180.0
MAX_AGE_MINUTES = 360.0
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
    """Great-circle distance between two coordinates in kilometres."""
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


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load current observations and target neighbourhoods."""
    if not OBSERVATIONS_FILE.is_file():
        raise FileNotFoundError(f"Missing observations: {OBSERVATIONS_FILE}")
    if not NEIGHBORHOODS_FILE.is_file():
        raise FileNotFoundError(f"Missing neighbourhoods: {NEIGHBORHOODS_FILE}")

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

    missing_obs = [
        c for c in OBSERVATION_COLUMNS if c not in observations.columns
    ]
    if missing_obs:
        raise ValueError(
            "observations.csv missing columns: " + ", ".join(missing_obs)
        )

    zone_required = ["zone_id", "zone_name", "latitude", "longitude"]
    missing_zone = [c for c in zone_required if c not in neighborhoods.columns]
    if missing_zone:
        raise ValueError(
            "neighborhoods.csv missing columns: " + ", ".join(missing_zone)
        )

    for column in ["station_id", "pollutant", "unit"]:
        observations[column] = (
            observations[column].astype("string").str.strip()
        )

    for column in ["value", "latitude", "longitude"]:
        observations[column] = pd.to_numeric(
            observations[column], errors="coerce"
        )

    observations["timestamp"] = pd.to_datetime(
        observations["timestamp"], utc=True, errors="coerce"
    )

    neighborhoods["zone_id"] = (
        neighborhoods["zone_id"].astype("string").str.strip()
    )
    neighborhoods["zone_name"] = (
        neighborhoods["zone_name"].astype("string").str.strip()
    )
    for column in ["latitude", "longitude"]:
        neighborhoods[column] = pd.to_numeric(
            neighborhoods[column], errors="coerce"
        )

    observations = observations.dropna(
        subset=[
            "station_id", "latitude", "longitude", "pollutant",
            "value", "unit", "timestamp",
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
        raise ValueError("No valid target neighbourhoods were found.")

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

    # Keep the newest reading per station and pollutant/unit.
    # It ensures each station contributes only once to a zone estimate.
    observations = (
        observations.sort_values("timestamp")
        .drop_duplicates(
            subset=["station_id", "pollutant", "unit"],
            keep="last",
        )
    )

    print(f"Usable readings (up to 6h old): {len(observations):,}")
    print(f"Unique stations: {observations['station_id'].nunique():,}")
    print(f"Neighbourhoods: {len(neighborhoods):,}")
    print(
        "Fresh readings (<=3h):",
        int((observations["age_minutes"] <= FRESH_AGE_MINUTES).sum()),
    )
    print(
        "Delayed readings (3-6h):",
        int(
            (
                (observations["age_minutes"] > FRESH_AGE_MINUTES)
                & (observations["age_minutes"] <= MAX_AGE_MINUTES)
            ).sum()
        ),
    )

    return observations, neighborhoods


def estimate_pollutant(
    observations: pd.DataFrame,
    zone_latitude: float,
    zone_longitude: float,
    pollutant: str,
    unit: str,
) -> dict[str, object]:
    """Calculate one IDW pollutant/unit estimate at one neighbourhood."""
    matches = observations[
        observations["pollutant"].str.casefold()
        == str(pollutant).casefold()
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
            zone_latitude,
            zone_longitude,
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
            "freshness_status": "Unavailable",
            "source_stations": [],
            "latest_source_timestamp": None,
            "oldest_source_timestamp": None,
            "median_source_age_minutes": None,
            "oldest_source_age_minutes": None,
        }

    exact = [
        item for item in usable if float(item["distance_km"]) < 1e-9
    ]
    if exact:
        estimate = sum(float(item["value"]) for item in exact) / len(exact)
    else:
        weights = [
            1.0 / float(item["distance_km"]) ** IDW_POWER
            for item in usable
        ]
        estimate = sum(
            float(item["value"]) * weight
            for item, weight in zip(usable, weights)
        ) / sum(weights)

    station_count = len(usable)
    distances = [float(item["distance_km"]) for item in usable]
    ages = [float(item["age_minutes"]) for item in usable]

    nearest_distance = min(distances)
    median_age = float(pd.Series(ages).median())
    oldest_age = max(ages)
    newest_timestamp = max(item["timestamp"] for item in usable)
    oldest_timestamp = min(item["timestamp"] for item in usable)

    freshness_status = (
        "Fresh"
        if oldest_age <= FRESH_AGE_MINUTES
        else "Delayed (3-6 hours)"
    )

    # High confidence requires fresh inputs from multiple nearby stations.
    if (
        station_count >= 5
        and nearest_distance <= 5.0
        and median_age <= 60.0
        and oldest_age <= FRESH_AGE_MINUTES
    ):
        confidence = "High"
    elif (
        station_count >= 3
        and nearest_distance <= 15.0
        and median_age <= 240.0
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
        "freshness_status": freshness_status,
        "source_stations": [str(item["station_id"]) for item in usable],
        "latest_source_timestamp": newest_timestamp.isoformat(),
        "oldest_source_timestamp": oldest_timestamp.isoformat(),
        "median_source_age_minutes": median_age,
        "oldest_source_age_minutes": oldest_age,
    }


def build_zone_estimates(
    observations: pd.DataFrame,
    neighborhoods: pd.DataFrame,
) -> pd.DataFrame:
    """Build one estimate per neighbourhood and pollutant/unit combination."""
    if observations.empty:
        raise ValueError("No usable observations within the six-hour window.")

    pollutant_units = (
        observations[["pollutant", "unit"]]
        .drop_duplicates()
        .sort_values(["pollutant", "unit"])
    )

    rows: list[dict[str, object]] = []
    for zone in neighborhoods.itertuples(index=False):
        print(f"\nEstimating {zone.zone_name} ({zone.zone_id})...")
        for pair in pollutant_units.itertuples(index=False):
            result = estimate_pollutant(
                observations,
                float(zone.latitude),
                float(zone.longitude),
                str(pair.pollutant),
                str(pair.unit),
            )
            rows.append(
                {
                    "zone_id": str(zone.zone_id),
                    "zone_name": str(zone.zone_name),
                    "latitude": float(zone.latitude),
                    "longitude": float(zone.longitude),
                    "pollutant": str(pair.pollutant),
                    "unit": str(pair.unit),
                    "idw_power": IDW_POWER,
                    "max_distance_km": MAX_DISTANCE_KM,
                    "max_age_minutes": MAX_AGE_MINUTES,
                    "fresh_age_minutes": FRESH_AGE_MINUTES,
                    **result,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    observations, neighborhoods = load_data()

    print(f"\nIDW power: {IDW_POWER}")
    print(f"Maximum station distance: {MAX_DISTANCE_KM} km")
    print(
        f"Freshness policy: fresh <= {FRESH_AGE_MINUTES:.0f} min; "
        f"delayed up to {MAX_AGE_MINUTES:.0f} min"
    )
    print("Each station contributes at most once per pollutant/unit.")

    estimates = build_zone_estimates(observations, neighborhoods)
    if estimates.empty:
        raise RuntimeError("No neighbourhood estimates were generated.")

    ESTIMATES_FILE.parent.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(ESTIMATES_FILE, index=False, encoding="utf-8-sig")

    columns = [
        "zone_id",
        "zone_name",
        "pollutant",
        "unit",
        "status",
        "estimate",
        "station_count",
        "nearest_station_km",
        "confidence",
        "freshness_status",
        "median_source_age_minutes",
        "oldest_source_age_minutes",
    ]

    print("\nNEIGHBOURHOOD IDW ESTIMATES")
    print(estimates[columns].round(2).to_string(index=False))

    print("\nCONFIDENCE COUNTS")
    print(
        estimates.groupby(["zone_id", "confidence"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    print("\nFRESHNESS COUNTS")
    print(
        estimates.groupby(["zone_id", "freshness_status"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    print("\nSUCCESS")
    print("Rows saved:", len(estimates))
    print("Output:", ESTIMATES_FILE)
    print(
        "\nNOTE: Delayed estimates use inputs older than 3h but no older "
        "than 6h. Display their timestamp/freshness and do not describe "
        "them as live readings."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nSPATIAL ESTIMATION FAILED: {exc}", file=sys.stderr)
        raise
