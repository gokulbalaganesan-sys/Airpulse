"""
AirPulse Person 2: spatial IDW validation using leave-one-station-out testing.

Save as:
    Airpulse/modules/spatial_validation.py

Run from the Airpulse project root:
    python -m modules.spatial_validation

Input:
    data/historical_station_observations_cleaned.csv

Outputs:
    validation/spatial_validation_results.csv
    validation/spatial_validation_summary.csv

Method:
- Uses only structurally valid, unflagged historical observations.
- Aggregates multiple sensor rows to one station/pollutant/hour reading.
- For each hourly pollutant snapshot, hides one station.
- Predicts the hidden station's value using other stations in the same
  pollutant, unit and hourly time bucket with IDW.
- Requires at least two nearby donor stations within 25 km.
- Reports MAE, RMSE and mean bias by pollutant and unit.

This evaluates spatial interpolation at existing station locations.
It is not a validation against an independently monitored neighbourhood.
"""

from __future__ import annotations

from math import atan2, cos, radians, sin, sqrt
from pathlib import Path
import sys

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = BASE_DIR / "data" / "historical_station_observations_cleaned.csv"
VALIDATION_DIR = BASE_DIR / "validation"

DETAIL_OUTPUT = VALIDATION_DIR / "spatial_validation_results.csv"
SUMMARY_OUTPUT = VALIDATION_DIR / "spatial_validation_summary.csv"

IDW_POWER = 2.0
MAX_DISTANCE_KM = 25.0
MIN_DONOR_STATIONS = 2
PROGRESS_EVERY_GROUPS = 5000

REQUIRED_COLUMNS = [
    "timestamp",
    "station_id",
    "station_name",
    "pollutant",
    "value",
    "unit",
    "latitude",
    "longitude",
]


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance between two coordinates in kilometres."""
    earth_radius_km = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        sin(dlat / 2) ** 2
        + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    )
    a = min(1.0, max(0.0, a))
    return 2 * earth_radius_km * atan2(sqrt(a), sqrt(1 - a))


def idw_predict(
    target_lat: float,
    target_lon: float,
    donor_frame: pd.DataFrame,
) -> tuple[float | None, int, float | None]:
    """Predict one station value from donor station values."""
    donors = []

    for row in donor_frame.itertuples(index=False):
        try:
            value = float(row.value)
            latitude = float(row.latitude)
            longitude = float(row.longitude)
        except (TypeError, ValueError):
            continue

        if not np.isfinite(value) or value < 0:
            continue
        if not np.isfinite(latitude) or not np.isfinite(longitude):
            continue

        distance = distance_km(
            target_lat, target_lon, latitude, longitude
        )
        if distance <= MAX_DISTANCE_KM:
            donors.append((value, distance))

    if len(donors) < MIN_DONOR_STATIONS:
        return None, len(donors), None

    exact = [value for value, distance in donors if distance < 1e-9]
    if exact:
        estimate = float(np.mean(exact))
    else:
        weights = np.array(
            [1.0 / (distance ** IDW_POWER) for _, distance in donors],
            dtype=float,
        )
        values = np.array([value for value, _ in donors], dtype=float)
        estimate = float(np.sum(weights * values) / np.sum(weights))

    nearest_distance = min(distance for _, distance in donors)
    return estimate, len(donors), float(nearest_distance)


def load_historical_data() -> pd.DataFrame:
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(
            f"Cleaned historical data not found: {INPUT_FILE}"
        )

    print("Loading cleaned historical observations...")
    frame = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        usecols=REQUIRED_COLUMNS,
        dtype={
            "station_id": "string",
            "station_name": "string",
            "pollutant": "string",
            "unit": "string",
        },
        low_memory=False,
    )

    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"], utc=True, errors="coerce"
    )
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame["latitude"] = pd.to_numeric(frame["latitude"], errors="coerce")
    frame["longitude"] = pd.to_numeric(frame["longitude"], errors="coerce")

    for column in ["station_id", "pollutant", "unit"]:
        frame[column] = frame[column].astype("string").str.strip()

    frame = frame.dropna(
        subset=[
            "timestamp", "station_id", "pollutant", "unit",
            "value", "latitude", "longitude",
        ]
    ).copy()

    frame = frame[
        (frame["station_id"] != "")
        & (frame["pollutant"] != "")
        & (frame["unit"] != "")
        & (frame["value"] >= 0)
        & frame["latitude"].between(-90, 90)
        & frame["longitude"].between(-180, 180)
    ].copy()

    # Historical sensor hours can have slightly different timestamp minutes.
    # Round to the nearest hour so station readings can be compared in
    # approximately aligned hourly snapshots.
    frame["hour_utc"] = frame["timestamp"].dt.round("h")

    # Some stations may have multiple sensors for the same pollutant.
    # Reduce them to one station-level value per hour using the mean.
    frame = (
        frame.groupby(
            ["hour_utc", "pollutant", "unit", "station_id"],
            as_index=False,
            dropna=False,
        )
        .agg(
            value=("value", "mean"),
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
            station_name=("station_name", "first"),
        )
    )

    print(f"Station-hour pollutant rows ready: {len(frame):,}")
    print(f"Stations: {frame['station_id'].nunique():,}")
    print(f"Pollutants: {frame['pollutant'].nunique():,}")
    print(
        "Time range:",
        frame["hour_utc"].min(),
        "to",
        frame["hour_utc"].max(),
    )
    return frame


def run_validation(frame: pd.DataFrame) -> pd.DataFrame:
    print("\nRunning leave-one-station-out IDW validation...")
    results: list[dict[str, object]] = []
    groups = frame.groupby(
        ["hour_utc", "pollutant", "unit"],
        sort=False,
        dropna=False,
    )

    group_count = len(groups)
    skipped_snapshots = 0

    for group_number, ((hour, pollutant, unit), group) in enumerate(
        groups, start=1
    ):
        # Already reduced to one row per station/pollutant/hour.
        if len(group) < (MIN_DONOR_STATIONS + 1):
            skipped_snapshots += 1
            continue

        group = group.reset_index(drop=True)

        for target_index, target in group.iterrows():
            donors = group[group.index != target_index]

            estimate, donor_count, nearest_km = idw_predict(
                float(target["latitude"]),
                float(target["longitude"]),
                donors,
            )

            if estimate is None:
                continue

            actual = float(target["value"])
            error = estimate - actual

            results.append(
                {
                    "timestamp_utc": pd.Timestamp(hour).isoformat(),
                    "pollutant": str(pollutant),
                    "unit": str(unit),
                    "held_out_station_id": str(target["station_id"]),
                    "held_out_station_name": str(target["station_name"]),
                    "latitude": float(target["latitude"]),
                    "longitude": float(target["longitude"]),
                    "actual_value": actual,
                    "predicted_value": estimate,
                    "error": error,
                    "absolute_error": abs(error),
                    "squared_error": error ** 2,
                    "donor_station_count": donor_count,
                    "nearest_donor_km": nearest_km,
                    "idw_power": IDW_POWER,
                    "max_distance_km": MAX_DISTANCE_KM,
                }
            )

        if group_number % PROGRESS_EVERY_GROUPS == 0:
            print(
                f"Processed snapshots: {group_number:,}/{group_count:,} "
                f"| validation predictions: {len(results):,}"
            )

    print(f"Skipped snapshots with too few stations: {skipped_snapshots:,}")
    return pd.DataFrame(results)


def build_summary(detail: pd.DataFrame) -> pd.DataFrame:
    if detail.empty:
        return pd.DataFrame(
            columns=[
                "pollutant", "unit", "validation_points",
                "mae", "rmse", "mean_bias",
                "median_absolute_error", "mean_donor_stations",
                "mean_nearest_donor_km",
            ]
        )

    summary = (
        detail.groupby(["pollutant", "unit"], as_index=False)
        .agg(
            validation_points=("absolute_error", "count"),
            mae=("absolute_error", "mean"),
            mean_bias=("error", "mean"),
            median_absolute_error=("absolute_error", "median"),
            mean_donor_stations=("donor_station_count", "mean"),
            mean_nearest_donor_km=("nearest_donor_km", "mean"),
        )
    )

    rmse = (
        detail.assign(squared_error=detail["error"] ** 2)
        .groupby(["pollutant", "unit"])["squared_error"]
        .mean()
        .pow(0.5)
        .rename("rmse")
        .reset_index()
    )

    summary = summary.merge(rmse, on=["pollutant", "unit"], how="left")
    columns = [
        "pollutant", "unit", "validation_points", "mae", "rmse",
        "mean_bias", "median_absolute_error",
        "mean_donor_stations", "mean_nearest_donor_km",
    ]
    return summary[columns].sort_values(
        ["pollutant", "unit"]
    ).reset_index(drop=True)


def main() -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    print("AIRPULSE PERSON 2 - SPATIAL VALIDATION")
    print("=" * 64)
    print(f"IDW power: {IDW_POWER}")
    print(f"Maximum donor distance: {MAX_DISTANCE_KM} km")
    print(f"Minimum donor stations: {MIN_DONOR_STATIONS}")
    print("Validation method: leave-one-station-out, hourly snapshots")

    frame = load_historical_data()
    detail = run_validation(frame)

    if detail.empty:
        print(
            "\nNo validation predictions could be produced. "
            "This can happen when station observations do not overlap "
            "in time and space. Check pollutant/time coverage."
        )
        return

    summary = build_summary(detail)

    detail.to_csv(DETAIL_OUTPUT, index=False)
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("\nSPATIAL VALIDATION COMPLETED")
    print(f"Validation predictions: {len(detail):,}")
    print(f"Pollutant/unit combinations: {len(summary):,}")
    print(f"Detailed results: {DETAIL_OUTPUT}")
    print(f"Summary: {SUMMARY_OUTPUT}")

    print("\nMETRICS BY POLLUTANT")
    print(summary.round(3).to_string(index=False))

    overall_mae = detail["absolute_error"].mean()
    overall_rmse = np.sqrt((detail["error"] ** 2).mean())
    overall_bias = detail["error"].mean()

    print("\nOVERALL")
    print(f"MAE: {overall_mae:.3f}")
    print(f"RMSE: {overall_rmse:.3f}")
    print(f"Mean bias (predicted - actual): {overall_bias:.3f}")

    print(
        "\nInterpretation: lower MAE and RMSE indicate closer IDW estimates. "
        "Positive mean bias indicates overestimation; negative mean bias "
        "indicates underestimation."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nVALIDATION FAILED: {exc}", file=sys.stderr)
        raise
