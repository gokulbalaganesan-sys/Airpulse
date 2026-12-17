"""
AirPulse Person 2: compare IDW powers with a time-ordered validation split.

Save as:
    Airpulse/modules/spatial_power_tuning.py

Run:
    python -m modules.spatial_power_tuning

Method:
- Reads cleaned historical observations.
- Aggregates sensor readings to station/pollutant/hour.
- Uses the earliest 80% of hourly timestamps to select an IDW power
  by pollutant/unit using station holdout validation.
- Evaluates the selected power on the latest 20% of timestamps.
- Compares powers 1.0, 2.0 and 3.0.
- Requires at least two other donor stations within 25 km.

Output:
    validation/spatial_power_tuning_summary.csv

Note:
The later 20% is not used to choose the power. This gives a more honest
final test than choosing and evaluating on the same time period.
"""

from __future__ import annotations

from math import atan2, cos, radians, sin, sqrt
from pathlib import Path
import sys

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = BASE_DIR / "data" / "historical_station_observations_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "validation"
OUTPUT_FILE = OUTPUT_DIR / "spatial_power_tuning_summary.csv"

IDW_POWERS = (1.0, 2.0, 3.0)
MAX_DISTANCE_KM = 25.0
MIN_DONORS = 2
TRAIN_FRACTION = 0.80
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


def haversine_km(
    target_lat: float,
    target_lon: float,
    donor_lats: np.ndarray,
    donor_lons: np.ndarray,
) -> np.ndarray:
    earth_radius_km = 6371.0
    lat1 = radians(target_lat)
    lon1 = radians(target_lon)
    lat2 = np.radians(donor_lats)
    lon2 = np.radians(donor_lons)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2.0) ** 2
        + cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * earth_radius_km * np.arctan2(
        np.sqrt(a), np.sqrt(1.0 - a)
    )


def load_data() -> pd.DataFrame:
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"Input not found: {INPUT_FILE}")

    print("Loading cleaned historical observations...")
    df = pd.read_csv(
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

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True, errors="coerce"
    )
    for col in ["value", "latitude", "longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["station_id", "pollutant", "unit"]:
        df[col] = df[col].astype("string").str.strip()

    df = df.dropna(
        subset=[
            "timestamp", "station_id", "pollutant", "unit",
            "value", "latitude", "longitude",
        ]
    ).copy()

    df = df[
        (df["station_id"] != "")
        & (df["pollutant"] != "")
        & (df["unit"] != "")
        & (df["value"] >= 0)
        & df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    ].copy()

    df["hour_utc"] = df["timestamp"].dt.round("h")

    # Multiple sensors at the same station may measure the same pollutant.
    df = (
        df.groupby(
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

    print(f"Station-hour pollutant rows: {len(df):,}")
    print(f"Unique hourly timestamps: {df['hour_utc'].nunique():,}")
    print(f"Stations: {df['station_id'].nunique():,}")
    return df


def score_period(
    frame: pd.DataFrame,
    period_name: str,
    allowed_powers: tuple[float, ...],
    best_power_by_group: dict[tuple[str, str], float] | None = None,
) -> list[dict[str, object]]:
    """
    Leave-one-station-out scoring for one time period.

    For training, score all candidate powers.
    For testing, score only the selected power per pollutant/unit.
    """
    accumulators: dict[tuple[str, str, float], dict[str, float]] = {}

    grouped = frame.groupby(
        ["hour_utc", "pollutant", "unit"],
        sort=False,
        dropna=False,
    )
    group_count = len(grouped)
    skipped = 0

    for group_index, ((hour, pollutant, unit), group) in enumerate(
        grouped, start=1
    ):
        if len(group) < MIN_DONORS + 1:
            skipped += 1
            continue

        pollutant_key = (str(pollutant), str(unit))
        if best_power_by_group is not None:
            selected_power = best_power_by_group.get(pollutant_key)
            powers_for_this_group = (
                (selected_power,) if selected_power is not None else ()
            )
        else:
            powers_for_this_group = allowed_powers

        if not powers_for_this_group:
            continue

        group = group.reset_index(drop=True)
        lats = group["latitude"].to_numpy(dtype=float)
        lons = group["longitude"].to_numpy(dtype=float)
        values = group["value"].to_numpy(dtype=float)

        for target_idx in range(len(group)):
            donor_mask = np.ones(len(group), dtype=bool)
            donor_mask[target_idx] = False

            distances = haversine_km(
                lats[target_idx],
                lons[target_idx],
                lats[donor_mask],
                lons[donor_mask],
            )
            donor_values = values[donor_mask]

            in_radius = (
                np.isfinite(distances)
                & np.isfinite(donor_values)
                & (donor_values >= 0)
                & (distances <= MAX_DISTANCE_KM)
            )
            if int(in_radius.sum()) < MIN_DONORS:
                continue

            distances = distances[in_radius]
            donor_values = donor_values[in_radius]
            actual = values[target_idx]

            exact = distances < 1e-9
            for power in powers_for_this_group:
                key = (str(pollutant), str(unit), float(power))
                stats = accumulators.setdefault(
                    key,
                    {
                        "count": 0.0,
                        "absolute_error_sum": 0.0,
                        "squared_error_sum": 0.0,
                        "error_sum": 0.0,
                        "donor_count_sum": 0.0,
                    },
                )

                if exact.any():
                    predicted = float(np.mean(donor_values[exact]))
                else:
                    weights = 1.0 / np.power(distances, float(power))
                    predicted = float(
                        np.sum(weights * donor_values) / np.sum(weights)
                    )

                error = predicted - actual
                stats["count"] += 1
                stats["absolute_error_sum"] += abs(error)
                stats["squared_error_sum"] += error * error
                stats["error_sum"] += error
                stats["donor_count_sum"] += len(distances)

        if group_index % PROGRESS_EVERY_GROUPS == 0:
            current_predictions = sum(
                int(item["count"]) for item in accumulators.values()
            )
            print(
                f"{period_name}: processed {group_index:,}/{group_count:,} "
                f"snapshots | scored predictions: {current_predictions:,}"
            )

    output: list[dict[str, object]] = []
    for (pollutant, unit, power), stats in accumulators.items():
        count = int(stats["count"])
        if count == 0:
            continue

        output.append(
            {
                "period": period_name,
                "pollutant": pollutant,
                "unit": unit,
                "idw_power": power,
                "validation_points": count,
                "mae": stats["absolute_error_sum"] / count,
                "rmse": sqrt(stats["squared_error_sum"] / count),
                "mean_bias": stats["error_sum"] / count,
                "mean_donor_stations": stats["donor_count_sum"] / count,
            }
        )

    print(f"{period_name}: skipped snapshots with too few stations: {skipped:,}")
    return output


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("AIRPULSE PERSON 2 - IDW POWER TUNING")
    print("=" * 64)
    print("Candidate powers:", IDW_POWERS)
    print("Maximum donor distance:", MAX_DISTANCE_KM, "km")
    print("Validation split:", int(TRAIN_FRACTION * 100), "% earlier /",
          int((1 - TRAIN_FRACTION) * 100), "% later")

    data = load_data()
    timestamps = np.array(sorted(data["hour_utc"].dropna().unique()))

    if len(timestamps) < 10:
        raise ValueError("Not enough distinct hourly timestamps for time split.")

    split_index = int(len(timestamps) * TRAIN_FRACTION)
    split_index = min(max(split_index, 1), len(timestamps) - 1)
    cutoff = pd.Timestamp(timestamps[split_index])

    train = data[data["hour_utc"] < cutoff].copy()
    test = data[data["hour_utc"] >= cutoff].copy()

    print("\nTraining period:")
    print(train["hour_utc"].min(), "to", train["hour_utc"].max())
    print("Testing period:")
    print(test["hour_utc"].min(), "to", test["hour_utc"].max())

    train_rows = score_period(train, "train", IDW_POWERS)
    train_summary = pd.DataFrame(train_rows)

    if train_summary.empty:
        raise RuntimeError("No training validation results were produced.")

    # Select the power with the lowest training MAE for each pollutant/unit.
    train_summary = train_summary.sort_values(
        ["pollutant", "unit", "mae", "rmse"]
    )
    best = (
        train_summary.groupby(["pollutant", "unit"], as_index=False)
        .first()
    )
    best_power = {
        (str(row.pollutant), str(row.unit)): float(row.idw_power)
        for row in best.itertuples(index=False)
    }

    print("\nSELECTED IDW POWERS (chosen using earlier training period)")
    print(
        best[
            ["pollutant", "unit", "idw_power", "validation_points", "mae", "rmse"]
        ].round(3).to_string(index=False)
    )

    test_rows = score_period(
        test,
        "test",
        IDW_POWERS,
        best_power_by_group=best_power,
    )

    result = pd.concat(
        [train_summary, pd.DataFrame(test_rows)],
        ignore_index=True,
    )
    result.to_csv(OUTPUT_FILE, index=False)

    print("\nIDW POWER TUNING COMPLETED")
    print("Output:", OUTPUT_FILE)
    print("\nTRAINING COMPARISON")
    print(
        train_summary[
            [
                "pollutant", "unit", "idw_power",
                "validation_points", "mae", "rmse", "mean_bias",
            ]
        ].round(3).to_string(index=False)
    )

    print("\nFINAL LATER-PERIOD TEST (selected training powers only)")
    if test_rows:
        print(
            pd.DataFrame(test_rows)[
                [
                    "pollutant", "unit", "idw_power",
                    "validation_points", "mae", "rmse", "mean_bias",
                ]
            ].round(3).to_string(index=False)
        )
    else:
        print("No test predictions were produced. Check station-time overlap.")

    print(
        "\nChoose and report IDW settings using training results, and report "
        "the later-period test metrics separately. Do not combine pollutant "
        "errors with different units into one overall MAE/RMSE."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nIDW TUNING FAILED: {exc}", file=sys.stderr)
        raise
