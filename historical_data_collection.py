"""Collect OpenAQ sensor inventory and historical hourly station observations.

Run from the Airpulse project root:
    python -m modules.historical_data_collection inventory
    python -m modules.historical_data_collection download --months 12

Requires:
    pandas, requests
    .streamlit/secrets.toml containing:
        [openaq]
        api_key = "YOUR_API_KEY"

The script preserves UTC timestamps, source units, and OpenAQ flag information.
It writes comma-separated CSV files and does not modify observations.csv.
"""

from __future__ import annotations

import argparse
import time
import tomllib
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
SECRETS_FILE = BASE_DIR / ".streamlit" / "secrets.toml"
CURRENT_OBSERVATIONS_FILE = DATA_DIR / "observations.csv"
SENSOR_INVENTORY_FILE = DATA_DIR / "sensor_inventory.csv"
HISTORICAL_OUTPUT_FILE = DATA_DIR / "historical_station_observations.csv"

API_BASE = "https://api.openaq.org/v3"
PAGE_LIMIT = 1000
REQUEST_TIMEOUT = 45

# AQI pollutants plus other common gaseous/particulate pollutants when present.
# Temperature/humidity/wind are intentionally collected separately as weather data.
TARGET_PARAMETERS = {
    "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "PM1", "NO", "NOX"
}


def load_api_key() -> str:
    if not SECRETS_FILE.exists():
        raise FileNotFoundError(
            f"OpenAQ secrets file not found: {SECRETS_FILE}\n"
            "Create .streamlit/secrets.toml with [openaq] and api_key = \"...\"."
        )
    with SECRETS_FILE.open("rb") as handle:
        secrets = tomllib.load(handle)
    key = str(secrets.get("openaq", {}).get("api_key", "")).strip()
    if not key or key == "YOUR_ACTUAL_OPENAQ_API_KEY":
        raise ValueError("A real OpenAQ API key is missing from .streamlit/secrets.toml")
    return key


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"X-API-Key": load_api_key(), "Accept": "application/json"})
    return session


def api_get(session: requests.Session, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{API_BASE}/{endpoint.lstrip('/')}"
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if response.status_code == 429 or response.status_code >= 500:
                wait_seconds = min(5 * (attempt + 1), 20)
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait_seconds = min(int(retry_after), 60)
                print(f"API returned {response.status_code}; retrying in {wait_seconds}s...")
                time.sleep(wait_seconds)
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            last_error = exc
            if attempt == 3:
                break
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"OpenAQ request failed: {url}; params={params}; error={last_error}")


def utc_from_obj(value: Any) -> str | None:
    if isinstance(value, dict):
        return value.get("utc")
    if isinstance(value, str):
        return value
    return None


def canonical_parameter(parameter: dict[str, Any]) -> str | None:
    """Map OpenAQ parameter names/display names to stable labels."""
    raw = str(parameter.get("name") or parameter.get("displayName") or "").strip().lower()
    compact = (
        raw.replace("₂", "2")
        .replace("₃", "3")
        .replace(".", "")
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
        .replace("mass", "")
    )
    aliases = {
        "pm25": "PM2.5", "pm2,5": "PM2.5", "pm10": "PM10", "pm1": "PM1",
        "no2": "NO2", "nitrogendioxide": "NO2",
        "so2": "SO2", "sulfurdioxide": "SO2", "sulphurdioxide": "SO2",
        "co": "CO", "carbonmonoxide": "CO",
        "o3": "O3", "ozone": "O3", "no": "NO", "nox": "NOX",
    }
    return aliases.get(compact)


def load_station_reference() -> pd.DataFrame:
    if not CURRENT_OBSERVATIONS_FILE.exists():
        raise FileNotFoundError(
            f"Current observations file not found: {CURRENT_OBSERVATIONS_FILE}\n"
            "Run your current OpenAQ data collection first."
        )
    # Your existing observations.csv is tab-separated.
    stations = pd.read_csv(CURRENT_OBSERVATIONS_FILE, sep="\t", encoding="utf-8-sig")
    stations.columns = stations.columns.astype(str).str.strip().str.lower()
    required = {"station_id", "latitude", "longitude"}
    missing = required - set(stations.columns)
    if missing:
        raise ValueError(f"observations.csv is missing columns: {sorted(missing)}")

    if "station_name" not in stations.columns:
        stations["station_name"] = stations["station_id"].astype(str)

    for col in ("latitude", "longitude"):
        stations[col] = pd.to_numeric(stations[col], errors="coerce")

    stations = stations.dropna(subset=["station_id", "latitude", "longitude"])
    stations["station_id"] = stations["station_id"].astype(str).str.strip()
    stations = stations.drop_duplicates(subset=["station_id"])
    if stations.empty:
        raise ValueError("No station IDs with valid coordinates found in observations.csv")
    return stations[["station_id", "station_name", "latitude", "longitude"]]


def build_sensor_inventory() -> pd.DataFrame:
    stations = load_station_reference()
    session = make_session()
    inventory_rows: list[dict[str, Any]] = []

    print(f"Finding sensors for {len(stations)} OpenAQ locations...")
    for station in stations.itertuples(index=False):
        location_id = str(station.station_id)
        try:
            payload = api_get(session, f"locations/{location_id}/sensors")
            sensors = payload.get("results", [])
        except Exception as exc:
            print(f"Skipping location {location_id}: {exc}")
            continue

        for sensor in sensors:
            parameter = sensor.get("parameter") or {}
            pollutant = canonical_parameter(parameter)
            # Keep every sensor in inventory; mark which ones are in our pollutant set.
            coverage = sensor.get("coverage") or {}
            inventory_rows.append({
                "station_id": location_id,
                "station_name": station.station_name,
                "latitude": station.latitude,
                "longitude": station.longitude,
                "sensor_id": sensor.get("id"),
                "sensor_name": sensor.get("name"),
                "parameter_name": parameter.get("name"),
                "parameter_display_name": parameter.get("displayName"),
                "pollutant": pollutant or parameter.get("displayName") or parameter.get("name"),
                "unit": parameter.get("units"),
                "datetime_first_utc": utc_from_obj(sensor.get("datetimeFirst")),
                "datetime_last_utc": utc_from_obj(sensor.get("datetimeLast")),
                "observed_count": coverage.get("observedCount"),
                "expected_count": coverage.get("expectedCount"),
                "percent_coverage": coverage.get("percentCoverage"),
                "percent_complete": coverage.get("percentComplete"),
                "is_target_pollutant": pollutant in TARGET_PARAMETERS,
            })
        print(f"  Location {location_id}: {len(sensors)} sensors")
        time.sleep(0.15)

    inventory = pd.DataFrame(inventory_rows)
    if inventory.empty:
        raise RuntimeError("No sensors were returned for the locations in observations.csv")

    inventory["datetime_first_utc"] = pd.to_datetime(inventory["datetime_first_utc"], utc=True, errors="coerce")
    inventory["datetime_last_utc"] = pd.to_datetime(inventory["datetime_last_utc"], utc=True, errors="coerce")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(SENSOR_INVENTORY_FILE, index=False, encoding="utf-8-sig")

    target = inventory[inventory["is_target_pollutant"]].copy()
    print("\nSENSOR INVENTORY SAVED:", SENSOR_INVENTORY_FILE)
    print("Total sensors:", len(inventory))
    print("Target pollutant sensors:", len(target))
    if not target.empty:
        summary = target.groupby("pollutant").agg(
            sensors=("sensor_id", "nunique"),
            earliest_first_seen=("datetime_first_utc", "min"),
            latest_last_seen=("datetime_last_utc", "max"),
        )
        print("\nTARGET SENSOR SUMMARY:")
        print(summary.to_string())
    return inventory


def iso_utc(value: pd.Timestamp) -> str:
    value = pd.Timestamp(value)
    if value.tzinfo is None:
        value = value.tz_localize("UTC")
    else:
        value = value.tz_convert("UTC")
    return value.isoformat().replace("+00:00", "Z")


def fetch_sensor_hours(
    session: requests.Session,
    sensor: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[dict[str, Any]]:
    sensor_id = int(sensor["sensor_id"])
    page = 1
    rows: list[dict[str, Any]] = []

    while True:
        params = {
            "datetime_from": iso_utc(start),
            "datetime_to": iso_utc(end),
            "limit": PAGE_LIMIT,
            "page": page,
        }
        payload = api_get(session, f"sensors/{sensor_id}/hours", params)
        results = payload.get("results", [])
        meta = payload.get("meta") or {}
        if not results:
            break

        for item in results:
            # OpenAQ v3 nests the measurement time bounds under item["period"].
            # Some responses also expose the same bounds under item["coverage"],
            # so use that as a defensive fallback.
            period = item.get("period") or {}
            coverage = item.get("coverage") or {}
            dt_from = (
                utc_from_obj(period.get("datetimeFrom"))
                or utc_from_obj(coverage.get("datetimeFrom"))
            )
            dt_to = (
                utc_from_obj(period.get("datetimeTo"))
                or utc_from_obj(coverage.get("datetimeTo"))
            )
            # Keep both bounds. timestamp is the hour-end timestamp for consistency.
            timestamp = dt_to or dt_from
            if not timestamp:
                continue

            parameter = item.get("parameter") or {}
            item_unit = parameter.get("units") or sensor.get("unit")
            coords = item.get("coordinates") or {}
            value = item.get("value")
            flag_info = item.get("flagInfo") or {}
            has_flags = bool(flag_info.get("hasFlags", False))

            if value is None:
                quality_status = "missing_value"
            else:
                try:
                    numeric_value = float(value)
                    quality_status = "negative_value" if numeric_value < 0 else ("flagged_review" if has_flags else "raw_unreviewed")
                except (TypeError, ValueError):
                    quality_status = "non_numeric_value"

            rows.append({
                "timestamp": timestamp,
                "datetime_from_utc": dt_from,
                "datetime_to_utc": dt_to,
                "station_id": str(sensor["station_id"]),
                "station_name": sensor["station_name"],
                "sensor_id": sensor_id,
                "pollutant": sensor["pollutant"],
                "parameter_name": sensor["parameter_name"],
                "value": value,
                "unit": item_unit,
                "latitude": coords.get("latitude", sensor.get("latitude")),
                "longitude": coords.get("longitude", sensor.get("longitude")),
                "has_flags": has_flags,
                "quality_status": quality_status,
                "source": "OpenAQ",
            })

        found = meta.get("found")
        try:
            found_count = int(found) if found is not None else None
        except (TypeError, ValueError):
            found_count = None

        if found_count is not None:
            if page * PAGE_LIMIT >= found_count:
                break
        elif len(results) < PAGE_LIMIT:
            break

        page += 1
        time.sleep(0.12)

    return rows


def download_historical(months: int = 12) -> pd.DataFrame:
    if months < 1 or months > 60:
        raise ValueError("Choose months between 1 and 60.")
    if not SENSOR_INVENTORY_FILE.exists():
        raise FileNotFoundError(
            "sensor_inventory.csv not found. Run the inventory command first."
        )

    inventory = pd.read_csv(SENSOR_INVENTORY_FILE, encoding="utf-8-sig")
    inventory.columns = inventory.columns.astype(str).str.strip().str.lower()
    inventory = inventory[inventory["is_target_pollutant"].astype(str).str.lower().isin(["true", "1"])]
    inventory = inventory.dropna(subset=["sensor_id", "datetime_first_utc", "datetime_last_utc"])
    if inventory.empty:
        raise ValueError("No target pollutant sensors have usable first/last timestamps.")

    inventory["datetime_first_utc"] = pd.to_datetime(inventory["datetime_first_utc"], utc=True, errors="coerce")
    inventory["datetime_last_utc"] = pd.to_datetime(inventory["datetime_last_utc"], utc=True, errors="coerce")
    inventory = inventory.dropna(subset=["datetime_first_utc", "datetime_last_utc"])

    end_requested = pd.Timestamp.now(tz="UTC").floor("h")
    start_requested = end_requested - pd.DateOffset(months=months)

    session = make_session()
    all_rows: list[dict[str, Any]] = []
    total_sensors = len(inventory)
    print(f"Downloading up to {months} months of hourly data from {total_sensors} target sensors...")
    print("Requested UTC range:", start_requested, "to", end_requested)

    for number, (_, sensor) in enumerate(inventory.iterrows(), start=1):
        sensor_start = max(start_requested, sensor["datetime_first_utc"])
        sensor_end = min(end_requested, sensor["datetime_last_utc"])
        if sensor_start >= sensor_end:
            print(f"[{number}/{total_sensors}] Sensor {sensor['sensor_id']}: no overlap with requested period")
            continue

        print(
            f"[{number}/{total_sensors}] Sensor {sensor['sensor_id']} "
            f"({sensor['pollutant']}) {sensor_start.date()} to {sensor_end.date()}"
        )

        # OpenAQ recommends querying high-volume hours data in ranges of one year or less.
        chunk_start = sensor_start
        sensor_rows = 0
        while chunk_start < sensor_end:
            chunk_end = min(chunk_start + pd.Timedelta(days=364), sensor_end)
            try:
                chunk_rows = fetch_sensor_hours(session, sensor, chunk_start, chunk_end)
                all_rows.extend(chunk_rows)
                sensor_rows += len(chunk_rows)
            except Exception as exc:
                print(f"  ERROR for sensor {sensor['sensor_id']} in chunk {chunk_start} to {chunk_end}: {exc}")
            chunk_start = chunk_end
            time.sleep(0.15)

        print(f"  Records collected: {sensor_rows}")

    if not all_rows:
        raise RuntimeError("No historical hourly records were downloaded. Check sensor inventory and API response.")

    history = pd.DataFrame(all_rows)
    history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True, errors="coerce")
    history["datetime_from_utc"] = pd.to_datetime(history["datetime_from_utc"], utc=True, errors="coerce")
    history["datetime_to_utc"] = pd.to_datetime(history["datetime_to_utc"], utc=True, errors="coerce")
    history["value"] = pd.to_numeric(history["value"], errors="coerce")
    history = history.dropna(subset=["timestamp"])
    history = history.drop_duplicates(subset=["sensor_id", "timestamp"])
    history = history.sort_values(["station_id", "sensor_id", "timestamp"])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    history.to_csv(HISTORICAL_OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("\nHISTORICAL DATA SAVED:", HISTORICAL_OUTPUT_FILE)
    print("Rows:", len(history))
    print("Stations:", history["station_id"].nunique())
    print("Sensors:", history["sensor_id"].nunique())
    print("Time range UTC:", history["timestamp"].min(), "to", history["timestamp"].max())
    print("\nRecords by pollutant:")
    print(history.groupby("pollutant").agg(
        rows=("value", "size"),
        sensors=("sensor_id", "nunique"),
        valid_values=("value", "count"),
        first_time=("timestamp", "min"),
        last_time=("timestamp", "max"),
    ).to_string())
    print("\nQuality status counts:")
    print(history["quality_status"].value_counts(dropna=False).to_string())
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAQ historical data collection for AirPulse")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("inventory", help="Create sensor_inventory.csv from current station IDs")
    download_parser = subparsers.add_parser("download", help="Download historical hourly data from inventoried sensors")
    download_parser.add_argument("--months", type=int, default=12, help="Look-back period in months (default: 12)")
    args = parser.parse_args()

    if args.command == "inventory":
        build_sensor_inventory()
    elif args.command == "download":
        download_historical(months=args.months)


if __name__ == "__main__":
    main()
