"""Build station-level historical CPCB-style AQI from cleaned OpenAQ hourly data.

Input (preserved):
    data/historical_station_observations_cleaned.csv

Outputs:
    data/historical_station_aqi.csv          one row per station/time
    data/historical_station_subindices.csv    auditable pollutant rolling values
    validation/historical_aqi_summary.csv     run summary

Method notes:
- PM2.5, PM10, NO2 and SO2 use trailing 24-hour means.
- CO and O3 use trailing 8-hour means.
- For a 24-hour sub-index, require at least 16 valid hourly values in the
  trailing 24 hours, following CPCB's published data-sufficiency note.
- For CO/O3, this implementation additionally requires all 8 hourly values
  in the 8-hour window, as a conservative project rule. CPCB's public FAQ
  specifies the 8-hour average and a general 16-hour sufficiency note, but
  does not spell out an 8-hour-specific missing-hour rule in that FAQ.
- Overall AQI is emitted only when at least 3 pollutant sub-indices are valid,
  including PM2.5 or PM10.
- This is a project implementation of CPCB's published method; verify the
  current CPCB protocol and instrument validation before regulatory use.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import pandas as pd

from modules.aqi_calculation import BREAKPOINTS, get_aqi_category


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
VALIDATION_DIR = BASE_DIR / "validation"

INPUT_FILE = DATA_DIR / "historical_station_observations_cleaned.csv"
AQI_OUTPUT_FILE = DATA_DIR / "historical_station_aqi.csv"
SUBINDEX_OUTPUT_FILE = DATA_DIR / "historical_station_subindices.csv"
SUMMARY_FILE = VALIDATION_DIR / "historical_aqi_summary.csv"

SUPPORTED_POLLUTANTS = ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3")
PARTICULATE_POLLUTANTS = {"PM2.5", "PM10"}
EIGHT_HOUR_POLLUTANTS = {"CO", "O3"}


def normalize_pollutant(value: object) -> Optional[str]:
    """Normalize OpenAQ names to the six pollutants supported by the AQI table."""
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
    unit = unit.replace("μ", "µ").replace("³", "3")
    unit = unit.replace(" ", "")
    return unit


def convert_to_cpcb_unit(
    pollutant: str, value: float, unit: str
) -> Optional[float]:
    """Return concentration in the unit expected by the existing breakpoints."""
    if not math.isfinite(value) or value < 0:
        return None

    if pollutant == "CO":
        if unit in {"µg/m3", "ug/m3"}:
            return value / 1000.0  # CPCB CO breakpoints are in mg/m3.
        if unit == "mg/m3":
            return value
        return None

    # CPCB breakpoints for the other supported pollutants are in µg/m3.
    if unit in {"µg/m3", "ug/m3"}:
        return value
    return None


def concentration_for_breakpoint(pollutant: str, concentration: float) -> float:
    """CPCB tables use whole-number bands (CO is tabulated to 0.1 mg/m3).

    Truncation avoids unhandled fractional gaps such as 30.5 between the
    published PM2.5 bands 0-30 and 31-60.
    """
    if pollutant == "CO":
        return math.floor(concentration * 10 + 1e-9) / 10.0
    return float(math.floor(concentration + 1e-9))


def safe_sub_index(pollutant: str, concentration: float) -> Optional[int]:
    """Interpolate with the project's breakpoint table and unambiguous edges.

    Several bands in the existing table share an end/start value (e.g. PM10
    351-430 and 430+). The shared threshold belongs to the higher band.
    """
    if pollutant not in BREAKPOINTS or not math.isfinite(concentration) or concentration < 0:
        return None

    value = concentration_for_breakpoint(pollutant, concentration)
    bands = BREAKPOINTS[pollutant]

    for index, (b_lo, b_hi, i_lo, i_hi) in enumerate(bands):
        # If the next band starts at or before this band's upper endpoint,
        # make this band's upper endpoint exclusive.
        if index < len(bands) - 1:
            next_lo = bands[index + 1][0]
            upper_matches_next = next_lo <= b_hi
        else:
            next_lo = None
            upper_matches_next = False

        inside = value >= b_lo and (value < next_lo if upper_matches_next else value <= b_hi)
        if inside:
            if b_hi == b_lo:
                return int(i_hi)
            result = i_lo + ((i_hi - i_lo) / (b_hi - b_lo)) * (value - b_lo)
            return int(round(result))

    if value > bands[-1][1]:
        return 500
    return None


def choose_timestamp_column(columns: set[str]) -> str:
    if "datetime_to_utc" in columns:
        return "datetime_to_utc"
    if "timestamp" in columns:
        return "timestamp"
    raise ValueError("Input CSV must contain datetime_to_utc or timestamp.")


def load_cleaned_data() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned input not found: {INPUT_FILE}\n"
            "Run: python -m modules.historical_data_cleaning"
        )

    wanted = {
        "timestamp", "datetime_to_utc", "station_id", "station_name",
        "sensor_id", "pollutant", "parameter_name", "value", "unit",
    }
    df = pd.read_csv(
        INPUT_FILE,
        usecols=lambda column: str(column).strip().lower() in wanted,
        low_memory=False,
        encoding="utf-8-sig",
        dtype={"station_id": "string", "sensor_id": "string"},
    )
    df.columns = df.columns.astype(str).str.strip().str.lower()

    required = {"station_id", "value", "unit"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")

    time_col = choose_timestamp_column(set(df.columns))
    if "pollutant" not in df.columns and "parameter_name" not in df.columns:
        raise ValueError("Input CSV needs pollutant or parameter_name.")

    if "station_name" not in df.columns:
        df["station_name"] = ""
    if "sensor_id" not in df.columns:
        df["sensor_id"] = ""
    df["station_name"] = df["station_name"].fillna("Unknown").astype(str)

    df["window_end_utc"] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["unit_normalized"] = df["unit"].map(normalize_unit)

    if "pollutant" in df.columns:
        df["pollutant_normalized"] = df["pollutant"].map(normalize_pollutant)
    else:
        df["pollutant_normalized"] = None

    # Use parameter_name only if the pollutant field did not normalize.
    if "parameter_name" in df.columns:
        fallback = df["parameter_name"].map(normalize_pollutant)
        df["pollutant_normalized"] = df["pollutant_normalized"].fillna(fallback)

    df = df.dropna(
        subset=["window_end_utc", "station_id", "value", "pollutant_normalized"]
    ).copy()
    df = df[df["pollutant_normalized"].isin(SUPPORTED_POLLUTANTS)].copy()

    df["concentration"] = [
        convert_to_cpcb_unit(p, float(v), u)
        for p, v, u in zip(
            df["pollutant_normalized"], df["value"], df["unit_normalized"]
        )
    ]
    df = df.dropna(subset=["concentration"]).copy()
    df = df[df["concentration"] >= 0].copy()

    # Remove repeated copies of the same sensor's value for the same hour.
    dedup_cols = ["station_id", "sensor_id", "pollutant_normalized", "window_end_utc"]
    df = df.drop_duplicates(subset=dedup_cols, keep="last")

    print(f"Cleaned input rows loaded: {len(df):,}")
    print(f"Stations: {df['station_id'].nunique():,}")
    print(f"Supported pollutants: {', '.join(sorted(df['pollutant_normalized'].unique()))}")
    print(f"Timestamp range: {df['window_end_utc'].min()} to {df['window_end_utc'].max()}")
    return df


def build_pollutant_subindices(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling concentration windows and pollutant sub-indices."""
    frames: list[pd.DataFrame] = []
    group_cols = ["station_id", "pollutant_normalized"]
    groups = df.groupby(group_cols, dropna=False, sort=False)
    total_groups = groups.ngroups

    for group_number, ((station_id, pollutant), group) in enumerate(groups, start=1):
        station_names = group["station_name"].dropna().astype(str)
        station_name = station_names.iloc[0] if not station_names.empty else "Unknown"
        group = group.sort_values("window_end_utc")

        # Multiple sensors for the same station/pollutant/hour are retained as
        # a transparent station-level mean of the distinct sensor readings.
        hourly = (
            group.groupby("window_end_utc", as_index=True)
            .agg(
                concentration=("concentration", "mean"),
                contributing_sensors=("sensor_id", "nunique"),
            )
            .sort_index()
        )
        series = hourly["concentration"].astype(float)
        rolling_24 = series.rolling("24h", closed="right", min_periods=1).agg(["mean", "count"])

        window_hours = 8 if pollutant in EIGHT_HOUR_POLLUTANTS else 24
        if window_hours == 8:
            rolling_window = series.rolling("8h", closed="right", min_periods=1).agg(["mean", "count"])
        else:
            rolling_window = rolling_24

        valid_hours_window = rolling_window["count"].fillna(0).astype(int)
        valid_hours_24h = rolling_24["count"].fillna(0).astype(int)
        coverage_ok = valid_hours_24h.ge(16)
        if window_hours == 8:
            coverage_ok &= valid_hours_window.ge(8)
        else:
            coverage_ok &= valid_hours_window.ge(16)

        means = rolling_window["mean"]
        sub_indices = [
            safe_sub_index(pollutant, float(value)) if ok and pd.notna(value) else None
            for value, ok in zip(means.tolist(), coverage_ok.tolist())
        ]
        statuses = []
        for value, ok, sub_index in zip(means.tolist(), coverage_ok.tolist(), sub_indices):
            if not pd.notna(value):
                statuses.append("No rolling average")
            elif not ok:
                statuses.append("Insufficient hourly coverage")
            elif sub_index is None:
                statuses.append("Concentration outside configured breakpoints")
            else:
                statuses.append("Calculated")

        frames.append(pd.DataFrame({
            "station_id": str(station_id),
            "station_name": station_name,
            "timestamp_utc": hourly.index,
            "pollutant": pollutant,
            "rolling_mean": means.to_numpy(),
            "aqi_unit": "mg/m3" if pollutant == "CO" else "µg/m3",
            "window_hours": window_hours,
            "valid_hours_24h": valid_hours_24h.to_numpy(),
            "valid_hours_window": valid_hours_window.to_numpy(),
            "contributing_sensors": hourly["contributing_sensors"].astype(int).to_numpy(),
            "sub_index": sub_indices,
            "sub_index_status": statuses,
        }))

        if group_number % 10 == 0 or group_number == total_groups:
            print(f"Processed pollutant series: {group_number}/{total_groups}")

    if not frames:
        raise RuntimeError("No supported pollutant time series were available for AQI calculation.")
    return pd.concat(frames, ignore_index=True)


def build_overall_aqi(subindices: pd.DataFrame) -> pd.DataFrame:
    """Pivot pollutant sub-indices and calculate station-level overall AQI."""
    index_cols = ["station_id", "station_name", "timestamp_utc"]
    wide = subindices.pivot_table(
        index=index_cols,
        columns="pollutant",
        values="sub_index",
        aggfunc="first",
    )
    wide = wide.reindex(columns=list(SUPPORTED_POLLUTANTS))
    wide.columns = [f"{pollutant}_sub_index" for pollutant in wide.columns]

    means = subindices.pivot_table(
        index=index_cols,
        columns="pollutant",
        values="rolling_mean",
        aggfunc="first",
    ).reindex(columns=list(SUPPORTED_POLLUTANTS))
    means.columns = [f"{pollutant}_rolling_mean" for pollutant in means.columns]

    coverage = subindices.pivot_table(
        index=index_cols,
        columns="pollutant",
        values="valid_hours_24h",
        aggfunc="first",
    ).reindex(columns=list(SUPPORTED_POLLUTANTS))
    coverage.columns = [f"{pollutant}_valid_hours_24h" for pollutant in coverage.columns]

    window_coverage = subindices.pivot_table(
        index=index_cols,
        columns="pollutant",
        values="valid_hours_window",
        aggfunc="first",
    ).reindex(columns=list(SUPPORTED_POLLUTANTS))
    window_coverage.columns = [f"{pollutant}_valid_hours_window" for pollutant in window_coverage.columns]

    result = pd.concat([means, wide, coverage, window_coverage], axis=1).reset_index()

    sub_cols = [f"{p}_sub_index" for p in SUPPORTED_POLLUTANTS]
    valid_subs = result[sub_cols].notna()
    result["valid_pollutant_count"] = valid_subs.sum(axis=1).astype(int)
    result["has_particulate_subindex"] = (
        result["PM2.5_sub_index"].notna() | result["PM10_sub_index"].notna()
    )
    sufficient = (result["valid_pollutant_count"] >= 3) & result["has_particulate_subindex"]

    aqi_values: list[Optional[int]] = []
    dominant_values: list[Optional[str]] = []
    categories: list[Optional[str]] = []
    colors: list[Optional[str]] = []

    for row in result[sub_cols].itertuples(index=False, name=None):
        valid = {
            pollutant: float(value)
            for pollutant, value in zip(SUPPORTED_POLLUTANTS, row)
            if pd.notna(value)
        }
        if len(valid) >= 3 and any(p in valid for p in PARTICULATE_POLLUTANTS):
            dominant = max(valid, key=valid.get)
            aqi = int(valid[dominant])
            category, color = get_aqi_category(aqi)
            aqi_values.append(aqi)
            dominant_values.append(dominant)
            categories.append(category)
            colors.append(color)
        else:
            aqi_values.append(None)
            dominant_values.append(None)
            categories.append(None)
            colors.append(None)

    result["aqi"] = aqi_values
    result["category"] = categories
    result["color"] = colors
    result["dominant_pollutant"] = dominant_values
    result["status"] = sufficient.map({True: "Valid", False: "Insufficient data"})
    result["method"] = "CPCB-style rolling averages + project coverage checks"
    result = result.sort_values(["station_id", "timestamp_utc"]).reset_index(drop=True)
    return result


def write_summary(aqi: pd.DataFrame, subindices: pd.DataFrame) -> None:
    rows: list[dict] = []
    rows.append({"scope": "ALL", "station_id": "ALL", "station_name": "ALL",
                 "station_time_rows": len(aqi),
                 "valid_aqi_rows": int(aqi["aqi"].notna().sum()),
                 "insufficient_aqi_rows": int(aqi["aqi"].isna().sum()),
                 "first_timestamp_utc": aqi["timestamp_utc"].min(),
                 "last_timestamp_utc": aqi["timestamp_utc"].max()})

    for (station_id, station_name), group in aqi.groupby(["station_id", "station_name"], dropna=False):
        rows.append({"scope": "STATION", "station_id": station_id, "station_name": station_name,
                     "station_time_rows": len(group),
                     "valid_aqi_rows": int(group["aqi"].notna().sum()),
                     "insufficient_aqi_rows": int(group["aqi"].isna().sum()),
                     "first_timestamp_utc": group["timestamp_utc"].min(),
                     "last_timestamp_utc": group["timestamp_utc"].max()})

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_FILE, index=False, encoding="utf-8-sig")

    # A separate pollutant-level audit table: records calculated vs insufficient.
    pollutant_summary = (
        subindices.groupby("pollutant", dropna=False)
        .agg(
            station_time_rows=("pollutant", "size"),
            calculated_subindices=("sub_index", "count"),
            first_timestamp_utc=("timestamp_utc", "min"),
            last_timestamp_utc=("timestamp_utc", "max"),
        )
        .reset_index()
    )
    pollutant_summary.to_csv(
        VALIDATION_DIR / "historical_aqi_pollutant_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned historical observations...")
    cleaned = load_cleaned_data()

    print("\nCalculating rolling pollutant sub-indices...")
    subindices = build_pollutant_subindices(cleaned)
    subindices.to_csv(SUBINDEX_OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("\nCalculating station-level overall AQI...")
    aqi = build_overall_aqi(subindices)
    aqi.to_csv(AQI_OUTPUT_FILE, index=False, encoding="utf-8-sig")
    write_summary(aqi, subindices)

    valid_rows = int(aqi["aqi"].notna().sum())
    print("\nHISTORICAL AQI BUILD COMPLETED")
    print(f"Station-time rows: {len(aqi):,}")
    print(f"Valid overall AQI rows: {valid_rows:,}")
    print(f"Insufficient overall AQI rows: {len(aqi) - valid_rows:,}")
    print(f"Stations: {aqi['station_id'].nunique():,}")
    print(f"AQI output: {AQI_OUTPUT_FILE}")
    print(f"Pollutant sub-index output: {SUBINDEX_OUTPUT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    print("Original raw and cleaned observation files were not modified.")


if __name__ == "__main__":
    main()
