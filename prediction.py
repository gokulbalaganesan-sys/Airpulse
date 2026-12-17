"""AirPulse neighbourhood pollution forecasting and AQI baseline.

The 48-hour pollutant forecast currently uses a persistence baseline:
latest usable IDW PM2.5/PM10 estimate (up to 6h old) carried forward for 48 hours.
The AQI output applies Person 1's supplied CPCB breakpoint function to
latest available supported IDW pollutant estimates and carries that result
forward. It is not an independently trained future-pollution prediction.
"""

from pathlib import Path

import pandas as pd

from modules.aqi_calculation import calculate_cpcb_aqi


# ---------------------------------------------------------------------
# PROJECT PATHS
# prediction.py is stored in the Airpulse project root.
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

HISTORICAL_DATA_PATH = DATA_DIR / "neighborhood_history.csv"
ESTIMATES_PATH = DATA_DIR / "neighborhood_estimates.csv"
FORECAST_OUTPUT_PATH = DATA_DIR / "neighborhood_forecasts.csv"
AQI_FORECAST_PATH = DATA_DIR / "forecast_aqi.csv"

# Accept delayed station inputs up to six hours, but label them clearly.
FRESH_INPUT_AGE_MINUTES = 180.0
MAX_FORECAST_INPUT_AGE_MINUTES = 360.0


# ---------------------------------------------------------------------
# 1. TIMESTAMP PARSING
# Supports ISO timestamps and Excel serial date values.
# Numeric Excel serials in this project are treated as Asia/Kolkata time.
# ---------------------------------------------------------------------

def parse_timestamp_values(values):
    raw = values.astype("string").str.strip()
    numeric = pd.to_numeric(raw, errors="coerce")

    # Excel serials are commonly in this range for modern dates.
    is_excel = numeric.notna() & numeric.between(20000, 80000)

    parsed = pd.Series(
        pd.NaT,
        index=values.index,
        dtype="datetime64[ns, UTC]",
    )

    if is_excel.any():
        excel_dates = pd.to_datetime(
            numeric.loc[is_excel],
            unit="D",
            origin="1899-12-30",
            errors="coerce",
        ).dt.round("s")

        parsed.loc[is_excel] = (
            excel_dates.dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC")
        )

    other = raw.notna() & ~is_excel
    if other.any():
        parsed.loc[other] = pd.to_datetime(
            raw.loc[other],
            utc=True,
            errors="coerce",
        )

    return parsed


# ---------------------------------------------------------------------
# 2. LOAD HISTORICAL DATA
# Kept available for historical model training and validation.
# The current multi-zone forecast below starts from current IDW estimates.
# ---------------------------------------------------------------------

def load_historical_data():
    if not HISTORICAL_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Historical data file not found: {HISTORICAL_DATA_PATH}"
        )

    df = pd.read_csv(
        HISTORICAL_DATA_PATH,
        encoding="utf-8-sig",
        sep=None,
        engine="python",
    )

    df.columns = df.columns.astype(str).str.strip().str.lower()

    required = ["timestamp", "location_id"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required historical columns: {missing}")

    df["timestamp"] = parse_timestamp_values(df["timestamp"])
    df = df.dropna(subset=["timestamp"]).copy()

    for column in ["pm25", "pm10", "temperature", "humidity", "wind_speed"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
            df.loc[df[column] < 0, column] = float("nan")

    df["location_id"] = df["location_id"].astype(str).str.strip()
    df = df.sort_values(["location_id", "timestamp"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("Historical data has no valid timestamps.")

    return df


# ---------------------------------------------------------------------
# 3. PERSISTENCE BASELINE
# Repeats each pollutant's latest valid value for the requested hours.
# ---------------------------------------------------------------------

def persistence_forecast(history, hours=48):
    if hours <= 0:
        raise ValueError("Hours must be a positive integer.")

    if "timestamp" not in history.columns:
        raise ValueError("Forecast input must contain a timestamp column.")

    history = history.copy()
    history["timestamp"] = pd.to_datetime(
        history["timestamp"], utc=True, errors="coerce"
    )
    history = history.dropna(subset=["timestamp"]).sort_values("timestamp")

    if history.empty:
        raise ValueError("No valid timestamps are available for forecasting.")

    pollutants = ["pm25", "pm10"]
    latest_values = {}

    for pollutant in pollutants:
        if pollutant not in history.columns:
            continue

        history[pollutant] = pd.to_numeric(
            history[pollutant], errors="coerce"
        )
        valid_rows = history.dropna(subset=[pollutant])
        if not valid_rows.empty:
            latest_values[pollutant] = float(valid_rows.iloc[-1][pollutant])

    if not latest_values:
        raise ValueError("No valid PM2.5 or PM10 values found.")

    latest_time = history["timestamp"].max()
    rows = []

    for hour in range(1, hours + 1):
        row = {
            "forecast_time": latest_time + pd.Timedelta(hours=hour),
            "source": "Persistence baseline",
        }
        row["pm25"] = latest_values.get("pm25", float("nan"))
        row["pm10"] = latest_values.get("pm10", float("nan"))
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 4. LOAD PERSON 2'S CURRENT IDW ESTIMATES
# ---------------------------------------------------------------------


def add_oldest_contributor_age(df, now=None):
    """Calculate input age from the oldest station contributing to each IDW estimate.

    Prefer the actual oldest_source_timestamp. Fall back to the estimator's
    oldest_source_age_minutes column. Only if neither exists, use the latest
    source timestamp and explicitly mark contributor age as unverified.
    """
    result = df.copy()
    now = now or pd.Timestamp.now(tz="UTC")

    latest_age = (
        now - result["latest_source_timestamp"]
    ).dt.total_seconds() / 60.0

    if "oldest_source_timestamp" in result.columns:
        oldest_time = pd.to_datetime(
            result["oldest_source_timestamp"], utc=True, errors="coerce"
        )
        timestamp_age = (now - oldest_time).dt.total_seconds() / 60.0
    else:
        timestamp_age = pd.Series(float("nan"), index=result.index)

    if "oldest_source_age_minutes" in result.columns:
        stored_age = pd.to_numeric(
            result["oldest_source_age_minutes"], errors="coerce"
        )
    else:
        stored_age = pd.Series(float("nan"), index=result.index)

    result["input_age_minutes"] = timestamp_age.fillna(stored_age).fillna(latest_age)
    result["input_age_basis"] = "oldest contributing station"
    missing_oldest = timestamp_age.isna() & stored_age.isna()
    result.loc[missing_oldest, "input_age_basis"] = (
        "latest timestamp only; oldest contributor age unverified"
    )
    return result


def freshness_label(age_minutes):
    if pd.isna(age_minutes):
        return "Unknown contributor age"
    if age_minutes < 0:
        return "Invalid future timestamp"
    if age_minutes <= FRESH_INPUT_AGE_MINUTES:
        return "Fresh (<=3 hours)"
    if age_minutes <= MAX_FORECAST_INPUT_AGE_MINUTES:
        return "Delayed (3-6 hours)"
    return "Stale (>6 hours)"


def load_current_zone_estimates(max_age_minutes=MAX_FORECAST_INPUT_AGE_MINUTES):
    if not ESTIMATES_PATH.exists():
        raise FileNotFoundError(
            f"IDW estimates file not found: {ESTIMATES_PATH}"
        )

    df = pd.read_csv(ESTIMATES_PATH, encoding="utf-8-sig")
    df.columns = df.columns.astype(str).str.strip().str.lower()

    required = [
        "zone_id",
        "zone_name",
        "pollutant",
        "estimate",
        "unit",
        "status",
        "latest_source_timestamp",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in IDW estimates: {missing}")

    df["zone_id"] = df["zone_id"].astype(str).str.strip()
    df["zone_name"] = df["zone_name"].astype(str).str.strip()
    df["pollutant"] = df["pollutant"].astype(str).str.strip().str.upper()
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    df["estimate"] = pd.to_numeric(df["estimate"], errors="coerce")
    df["latest_source_timestamp"] = pd.to_datetime(
        df["latest_source_timestamp"], utc=True, errors="coerce"
    )

    # Only PM2.5/PM10 are forecast as pollutant concentration series.
    df = df[
        df["pollutant"].isin(["PM2.5", "PM10"])
        & (df["status"] == "estimated")
        & df["estimate"].notna()
        & (df["estimate"] >= 0)
        & df["latest_source_timestamp"].notna()
    ].copy()

    df = add_oldest_contributor_age(df)
    df = df[df["input_age_minutes"].between(0, max_age_minutes)].copy()

    if df.empty:
        raise ValueError(
            "No usable PM2.5/PM10 IDW estimates found within the configured "
            f"{max_age_minutes:.0f}-minute source-age limit. "
            "Refresh observations and check contributor timestamps."
        )

    df = df.sort_values("latest_source_timestamp")

    wide = df.pivot_table(
        index=["zone_id", "zone_name"],
        columns="pollutant",
        values="estimate",
        aggfunc="last",
    ).reset_index()
    wide.columns.name = None

    # Keep a separate source-age column for each forecast pollutant.
    ages = df.pivot_table(
        index=["zone_id", "zone_name"],
        columns="pollutant",
        values="input_age_minutes",
        aggfunc="last",
    ).reset_index()
    ages.columns.name = None
    ages = ages.rename(columns={
        "PM2.5": "pm25_input_age_minutes",
        "PM10": "pm10_input_age_minutes",
    })

    # Forecast origin is the latest available source timestamp for the zone.
    timestamps = (
        df.groupby(["zone_id", "zone_name"], as_index=False)
        .agg(
            timestamp=("latest_source_timestamp", "max"),
            estimate_age_minutes=("input_age_minutes", "max"),
        )
    )
    wide = wide.merge(timestamps, on=["zone_id", "zone_name"], how="left")
    wide = wide.merge(ages, on=["zone_id", "zone_name"], how="left")

    wide = wide.rename(columns={"PM2.5": "pm25", "PM10": "pm10"})
    for column in ["pm25", "pm10"]:
        if column not in wide.columns:
            wide[column] = float("nan")

    wide["location_id"] = wide["zone_id"]
    wide["input_data_status"] = wide["estimate_age_minutes"].apply(freshness_label)
    return wide


# ---------------------------------------------------------------------
# 5. GENERATE 48-HOUR POLLUTANT FORECASTS FOR ALL ZONES
# ---------------------------------------------------------------------

def forecast_all_zones(hours=48):
    zones = load_current_zone_estimates()
    forecasts = []

    for _, zone in zones.iterrows():
        history = pd.DataFrame(
            [
                {
                    "timestamp": zone["timestamp"],
                    "pm25": zone["pm25"],
                    "pm10": zone["pm10"],
                }
            ]
        )

        zone_forecast = persistence_forecast(history, hours=hours)
        zone_forecast.insert(0, "zone_name", zone["zone_name"])
        zone_forecast.insert(0, "location_id", zone["location_id"])
        zone_forecast["source"] = "IDW estimate + persistence baseline"
        zone_forecast["input_data_age_minutes"] = zone["estimate_age_minutes"]
        zone_forecast["pm25_input_age_minutes"] = zone.get("pm25_input_age_minutes")
        zone_forecast["pm10_input_age_minutes"] = zone.get("pm10_input_age_minutes")
        zone_forecast["input_data_status"] = zone["input_data_status"]
        forecasts.append(zone_forecast)

    if not forecasts:
        raise ValueError("No neighbourhood forecasts were generated.")

    return pd.concat(forecasts, ignore_index=True)


# ---------------------------------------------------------------------
# 6. NORMALIZE POLLUTANT NAMES FOR PERSON 1'S AQI FUNCTION
# ---------------------------------------------------------------------

def normalize_aqi_pollutant(name):
    name = str(name).strip().upper()
    name = name.replace("₂", "2").replace("₃", "3")
    name = name.replace(" MASS", "").strip()

    supported = {"PM2.5", "PM10", "NO2", "SO2", "CO", "O3"}
    return name if name in supported else None


# ---------------------------------------------------------------------
# 7. GENERATE AQI BASELINE FOR THE 48 FORECAST HOURS
# Uses latest valid IDW pollutant estimates, not future pollutant ML output.
# ---------------------------------------------------------------------

def generate_forecast_aqi(
    forecasts=None,
    max_age_minutes=MAX_FORECAST_INPUT_AGE_MINUTES,
):
    if not ESTIMATES_PATH.exists():
        raise FileNotFoundError(
            f"IDW estimates file not found: {ESTIMATES_PATH}"
        )

    estimates = pd.read_csv(ESTIMATES_PATH, encoding="utf-8-sig")
    estimates.columns = estimates.columns.astype(str).str.strip().str.lower()

    required = [
        "zone_id",
        "pollutant",
        "estimate",
        "unit",
        "status",
        "latest_source_timestamp",
    ]
    missing = [column for column in required if column not in estimates.columns]
    if missing:
        raise ValueError(f"Missing columns for AQI calculation: {missing}")

    estimates["zone_id"] = estimates["zone_id"].astype(str).str.strip()
    estimates["aqi_pollutant"] = estimates["pollutant"].apply(
        normalize_aqi_pollutant
    )
    estimates["estimate"] = pd.to_numeric(estimates["estimate"], errors="coerce")
    estimates["status"] = estimates["status"].astype(str).str.strip().str.lower()
    estimates["latest_source_timestamp"] = pd.to_datetime(
        estimates["latest_source_timestamp"], utc=True, errors="coerce"
    )

    estimates = estimates[
        estimates["aqi_pollutant"].notna()
        & estimates["estimate"].notna()
        & (estimates["estimate"] >= 0)
        & (estimates["status"] == "estimated")
        & estimates["latest_source_timestamp"].notna()
    ].copy()

    estimates = add_oldest_contributor_age(estimates)
    estimates = estimates[
        estimates["input_age_minutes"].between(0, max_age_minutes)
    ].copy()

    if forecasts is None:
        forecasts = forecast_all_zones(hours=48)

    results = []

    for location_id in forecasts["location_id"].astype(str).unique():
        zone_data = estimates[
            estimates["zone_id"] == str(location_id)
        ].copy()

        # Use the latest supported estimate for each pollutant, with each row's
        # oldest contributing station age retained for freshness checks.
        zone_data = (
            zone_data.sort_values("latest_source_timestamp")
            .drop_duplicates(subset=["aqi_pollutant"], keep="last")
        )

        concentrations = {}
        usable_input_ages = []
        for _, row in zone_data.iterrows():
            pollutant = row["aqi_pollutant"]
            value = float(row["estimate"])

            unit = (
                str(row["unit"])
                .strip()
                .lower()
                .replace("μ", "µ")
                .replace("³", "3")
                .replace(" ", "")
            )

            # Person 1's supplied CO breakpoints use mg/m3.
            if pollutant == "CO":
                if unit in {"µg/m3", "ug/m3"}:
                    value /= 1000.0
                elif unit != "mg/m3":
                    continue
            elif unit not in {"µg/m3", "ug/m3"}:
                continue

            concentrations[pollutant] = value
            usable_input_ages.append(float(row["input_age_minutes"]))

        # Person 1's existing function enforces 3+ pollutants including PM2.5/PM10.
        aqi_result = calculate_cpcb_aqi(concentrations)
        oldest_input_age = max(usable_input_ages) if usable_input_ages else None
        input_freshness = freshness_label(oldest_input_age)

        zone_forecasts = forecasts[
            forecasts["location_id"].astype(str) == str(location_id)
        ]

        for _, forecast_row in zone_forecasts.iterrows():
            results.append(
                {
                    "forecast_time": forecast_row["forecast_time"],
                    "location_id": str(location_id),
                    "predicted_aqi": aqi_result.get("aqi"),
                    "category": aqi_result.get("category"),
                    "prominent_pollutant": aqi_result.get("prominent_pollutant"),
                    "status": aqi_result.get("status"),
                    "source": "Latest IDW pollutant estimates + persistence baseline",
                    "input_pollutant_count": len(concentrations),
                    "input_data_age_minutes": (
                        round(oldest_input_age, 1)
                        if oldest_input_age is not None
                        else None
                    ),
                    "data_status": input_freshness,
                    "input_age_basis": (
                        "oldest contributing station"
                        if usable_input_ages
                        else "No usable pollutant inputs"
                    ),
                }
            )

    forecast_aqi = pd.DataFrame(results)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    forecast_aqi.to_csv(AQI_FORECAST_PATH, index=False, encoding="utf-8-sig")
    return forecast_aqi


# ---------------------------------------------------------------------
# 8. MAIN PROGRAM
# Keep this block at the very bottom, after all function definitions.
# ---------------------------------------------------------------------

if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLOADING IDW NEIGHBOURHOOD ESTIMATES")
    forecasts = forecast_all_zones(hours=48)

    forecasts.to_csv(
        FORECAST_OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n48-HOUR FORECAST GENERATED")
    print("Neighbourhoods:", forecasts["location_id"].nunique())
    print("Total forecast records:", len(forecasts))

    print("\nFORECAST SUMMARY")
    summary = (
        forecasts.groupby(["location_id", "zone_name"])[["pm25", "pm10"]]
        .first()
    )
    print(summary.to_string())
    print("\nFORECAST SAVED SUCCESSFULLY")
    print(FORECAST_OUTPUT_PATH)

    print("\nGENERATING AQI BASELINE FOR FORECAST HOURS")
    aqi_results = generate_forecast_aqi(forecasts=forecasts)

    print("\nAQI RESULTS BY NEIGHBOURHOOD")
    if not aqi_results.empty:
        summary_columns = [
            "location_id",
            "predicted_aqi",
            "category",
            "prominent_pollutant",
            "status",
            "input_pollutant_count",
            "data_status",
        ]
        print(
            aqi_results[summary_columns]
            .drop_duplicates(subset=["location_id"])
            .to_string(index=False)
        )

    print("\nTOTAL AQI FORECAST RECORDS:", len(aqi_results))
    print("AQI FILE SAVED:", AQI_FORECAST_PATH)
