
import os
import time
from pathlib import Path

import pandas as pd
import requests

# Read API key from Streamlit secrets
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"

OUTPUT_FILE = DATA_DIR / "observations.csv"

SECRETS_FILE = (
    BASE_DIR / ".streamlit" / "secrets.toml"
)

API_BASE = "https://api.openaq.org/v3"

# Bengaluru coordinates
LATITUDE = 12.9716
LONGITUDE = 77.5946

# OpenAQ maximum radius is 25 km
RADIUS_KM = 25


# --------------------------------
# 2. LOAD API KEY
# --------------------------------

def get_api_key():

    # Environment variable takes priority
    key = os.getenv("OPENAQ_API_KEY")

    if key:
        return key

    if not SECRETS_FILE.exists():
        raise FileNotFoundError(
            "OpenAQ secrets.toml file not found."
        )

    with open(SECRETS_FILE, "rb") as file:
        secrets = tomllib.load(file)

    key = secrets.get("openaq", {}).get("api_key")

    if not key:
        raise ValueError("OpenAQ API key is missing.")

    return key


# --------------------------------
# 3. NORMALIZE POLLUTANT NAMES
# --------------------------------

def normalize_pollutant(name):

    name = str(name).strip().lower()

    aliases = {
        "pm25": "PM2.5",
        "pm2.5": "PM2.5",
        "pm2_5": "PM2.5",
        "pm10": "PM10",
        "no2": "NO2",
        "so2": "SO2",
        "o3": "O3",
        "co": "CO"
    }

    return aliases.get(name, name.upper())


# --------------------------------
# 4. API REQUEST
# --------------------------------

def api_get(endpoint, headers, params=None):

    url = f"{API_BASE}/{endpoint}"

    response = requests.get(
        url,
        headers=headers,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


# --------------------------------
# 5. FIND MONITORING STATIONS
# --------------------------------

def get_stations(headers):

    params = {
        "coordinates": f"{LATITUDE},{LONGITUDE}",
        "radius": RADIUS_KM * 1000,
        "iso": "IN",
        "limit": 100,
        "page": 1
    }

    data = api_get(
        "locations",
        headers,
        params
    )

    return data.get("results", [])


# --------------------------------
# 6. FETCH LATEST OBSERVATIONS
# --------------------------------

def collect_observations():

    api_key = get_api_key()

    headers = {
        "X-API-Key": api_key
    }

    stations = get_stations(headers)

    print("Stations found:", len(stations))

    all_readings = []

    for station in stations:

        station_id = station["id"]

        station_name = station.get(
            "name", "Unknown station"
        )

        station_coordinates = (
            station.get("coordinates") or {}
        )

        # Match sensor IDs with their pollutant details
        sensors = station.get("sensors", [])

        sensor_lookup = {
            str(sensor["id"]): sensor
            for sensor in sensors
            if sensor.get("id") is not None
        }

        try:

            result = api_get(
                f"locations/{station_id}/latest",
                headers,
                {"limit": 100, "page": 1}
            )

            latest_readings = result.get(
                "results", []
            )

            for reading in latest_readings:

                sensor_id = str(
                    reading.get("sensorsId")
                )

                sensor = sensor_lookup.get(
                    sensor_id, {}
                )

                parameter_info = (
                    sensor.get("parameter") or {}
                )

                pollutant = normalize_pollutant(
                    parameter_info.get("displayName")
                    or parameter_info.get("name")
                    or sensor.get("name", "")
                )

                unit = parameter_info.get("units")

                value = reading.get("value")

                # Skip incomplete records
                if value is None or not unit:
                    continue

                value = float(value)

                if not pd.notna(value) or value < 0:
                    continue

                datetime_info = (
                    reading.get("datetime") or {}
                )

                timestamp = datetime_info.get("utc")

                if not timestamp:
                    continue

                reading_coordinates = (
                    reading.get("coordinates")
                    or station_coordinates
                )

                latitude = reading_coordinates.get(
                    "latitude"
                )

                longitude = reading_coordinates.get(
                    "longitude"
                )

                if latitude is None or longitude is None:
                    continue

                all_readings.append({

                    "station_id": str(station_id),

                    "station_name": station_name,

                    "latitude": latitude,

                    "longitude": longitude,

                    "pollutant": pollutant,

                    "value": value,

                    "unit": str(unit),

                    "timestamp": timestamp,

                    "source": "OpenAQ"

                })

        except requests.RequestException as error:

            print(
                f"Could not fetch {station_name}: {error}"
            )

        # Small delay between API requests
        time.sleep(0.1)

    return pd.DataFrame(all_readings)


# --------------------------------
# 7. SAVE OBSERVATIONS
# --------------------------------

def main():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nCollecting Bengaluru pollution data...")

    observations = collect_observations()

    if observations.empty:

        print("\nNo measurements were received.")

        print("Existing observations.csv was not overwritten.")

        return

    observations = observations.drop_duplicates(
        subset=[
            "station_id",
            "pollutant",
            "timestamp"
        ]
    )

    observations["timestamp"] = pd.to_datetime(
        observations["timestamp"],
        utc=True,
        errors="coerce"
    )

    observations = observations.dropna(
        subset=["timestamp"]
    )

    observations = observations.sort_values(
        "timestamp"
    )

    # Check freshness before saving
    now = pd.Timestamp.now(tz="UTC")

    latest_time = observations["timestamp"].max()

    age_minutes = (
        now - latest_time
    ).total_seconds() / 60

    # Save as TAB-separated to match Person 2's loader
    observations.to_csv(
        OUTPUT_FILE,
        sep="\t",
        index=False
    )

    print("\nOBSERVATIONS COLLECTED SUCCESSFULLY")

    print("Total records:", len(observations))

    print(
        "Unique stations:",
        observations["station_id"].nunique()
    )

    print(
        "Pollutants:",
        observations["pollutant"].unique()
    )

    print(
        "Latest measurement:",
        latest_time
    )

    print(
        f"Latest reading age: {age_minutes:.1f} minutes"
    )

    print("\nSaved file:", OUTPUT_FILE)

    if age_minutes > 180:
        print(
            "\nWARNING: Latest readings are older than "
            "Person 2's 180-minute freshness limit."
        )

    print("\nSample records:")

    print(observations.head().to_string(index=False))


if __name__ == "__main__":
    main()
