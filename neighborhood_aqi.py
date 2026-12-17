"""Build neighbourhood AQI from accumulated hourly IDW estimates.

Run AFTER:
    python -m modules.spatial_estimation

This script:
1. Appends the current neighbourhood estimates to an hourly history file.
2. Computes pollutant rolling averages using the same project rules as
   modules/historical_aqi.py.
3. Calculates overall AQI only when >=3 sub-indices are valid, including
   PM2.5 or PM10.
4. Leaves AQI as unavailable until the required hourly coverage exists.

Important:
- A single IDW snapshot is NOT enough for a valid rolling AQI.
- PM2.5, PM10, NO2, SO2: trailing 24h mean, >=16 hourly values.
- CO, O3: trailing 8h mean, >=8 hourly values, AND >=16 values in trailing 24h.
- CO is converted from µg/m3 to mg/m3 before applying Person 1's breakpoints.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import pandas as pd

from modules.aqi_calculation import BREAKPOINTS, get_aqi_category


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

CURRENT_FILE = DATA_DIR / "neighborhood_estimates.csv"
HISTORY_FILE = DATA_DIR / "neighborhood_estimate_history.csv"
SUBINDEX_FILE = DATA_DIR / "neighborhood_aqi_subindices.csv"
AQI_HISTORY_FILE = DATA_DIR / "neighborhood_aqi_history.csv"
LATEST_AQI_FILE = DATA_DIR / "neighborhood_aqi.csv"

SUPPORTED = ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3")
PARTICULATE = {"PM2.5", "PM10"}
EIGHT_HOUR = {"CO", "O3"}

HISTORY_COLUMNS = [
    "zone_id", "zone_name", "pollutant", "unit", "timestamp_utc",
    "estimate", "confidence", "freshness_status",
    "oldest_source_age_minutes", "latest_source_timestamp",
]


def normalize_pollutant(value: object) -> Optional[str]:
    if pd.isna(value):
        return None
    name = str(value).strip().upper()
    name = name.replace("₂", "2").replace("₃", "3")
    name = name.replace("µ", "U").replace("Μ", "U")
    name = name.replace("MASS", "")
    name = "".join(name.split())
    aliases = {
        "PM25": "PM2.5", "PM2.5": "PM2.5", "PM10": "PM10",
        "NO2": "NO2", "SO2": "SO2", "CO": "CO", "O3": "O3",
    }
    return aliases.get(name)


def normalize_unit(value: object) -> str:
    if pd.isna(value):
        return ""
    unit = str(value).strip().lower()
    return (unit.replace("μ", "µ").replace("³", "3")
                .replace(" ", ""))


def safe_sub_index(pollutant: str, concentration: float) -> Optional[int]:
    """Use the same breakpoint table and edge handling as historical_aqi.py."""
    if pollutant not in BREAKPOINTS or not math.isfinite(concentration) or concentration < 0:
        return None

    value = math.floor(concentration * 10 + 1e-9) / 10.0 if pollutant == "CO" \
        else float(math.floor(concentration + 1e-9))
    bands = BREAKPOINTS[pollutant]

    for index, (low, high, index_low, index_high) in enumerate(bands):
        if index < len(bands) - 1 and bands[index + 1][0] <= high:
            inside = value >= low and value < bands[index + 1][0]
        else:
            inside = value >= low and value <= high

        if inside:
            if high == low:
                return int(index_high)
            score = index_low + ((index_high - index_low) / (high - low)) * (value - low)
            return int(round(score))

    if value > bands[-1][1]:
        return 500
    return None


def convert_concentration(pollutant: str, value: float, unit: str) -> Optional[float]:
    """Convert to the units expected by Person 1's existing breakpoint table."""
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


def load_current_estimates() -> pd.DataFrame:
    if not CURRENT_FILE.exists():
        raise FileNotFoundError(
            f"Missing {CURRENT_FILE}. Run python -m modules.spatial_estimation first."
        )

    df = pd.read_csv(CURRENT_FILE, encoding="utf-8-sig", low_memory=False)
    required = {
        "zone_id", "zone_name", "pollutant", "unit", "estimate",
        "latest_source_timestamp",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"neighborhood_estimates.csv is missing columns: {sorted(missing)}")

    if "status" in df.columns:
        df = df[df["status"].astype(str).str.lower().eq("estimated")].copy()

    df["pollutant"] = df["pollutant"].map(normalize_pollutant)
    df = df[df["pollutant"].isin(SUPPORTED)].copy()
    df["unit"] = df["unit"].map(normalize_unit)
    df["estimate"] = pd.to_numeric(df["estimate"], errors="coerce")
    df["timestamp_utc"] = pd.to_datetime(
        df["latest_source_timestamp"], utc=True, errors="coerce"
    ).dt.floor("h")
    df["oldest_source_age_minutes"] = pd.to_numeric(
        df.get("oldest_source_age_minutes", pd.Series(index=df.index, dtype=float)),
        errors="coerce",
    )
    if "confidence" not in df.columns:
        df["confidence"] = "Unknown"
    if "freshness_status" not in df.columns:
        df["freshness_status"] = "Unknown"

    df = df.dropna(subset=["zone_id", "pollutant", "estimate", "timestamp_utc"]).copy()
    df = df[df["estimate"] >= 0].copy()

    records = []
    for row in df.itertuples(index=False):
        row_dict = row._asdict()
        pollutant = row_dict["pollutant"]
        unit = row_dict["unit"]
        converted = convert_concentration(pollutant, float(row_dict["estimate"]), unit)
        if converted is None:
            continue
        records.append({
            "zone_id": str(row_dict["zone_id"]),
            "zone_name": str(row_dict["zone_name"]),
            "pollutant": pollutant,
            "unit": unit,
            "timestamp_utc": row_dict["timestamp_utc"],
            "estimate": converted,
            "confidence": str(row_dict.get("confidence", "Unknown")),
            "freshness_status": str(row_dict.get("freshness_status", "Unknown")),
            "oldest_source_age_minutes": row_dict.get("oldest_source_age_minutes"),
            "latest_source_timestamp": str(row_dict.get("latest_source_timestamp")),
        })

    if not records:
        raise RuntimeError("No usable AQI pollutant estimates found in the current file.")
    return pd.DataFrame(records, columns=HISTORY_COLUMNS)


def append_history(current: pd.DataFrame) -> pd.DataFrame:
    if HISTORY_FILE.exists():
        old = pd.read_csv(HISTORY_FILE, encoding="utf-8-sig", low_memory=False)
        if not old.empty:
            old["timestamp_utc"] = pd.to_datetime(old["timestamp_utc"], utc=True, errors="coerce")
            old["estimate"] = pd.to_numeric(old["estimate"], errors="coerce")
            old["oldest_source_age_minutes"] = pd.to_numeric(
                old.get("oldest_source_age_minutes"), errors="coerce"
            )
    else:
        old = pd.DataFrame(columns=HISTORY_COLUMNS)

    combined = pd.concat([old, current], ignore_index=True)
    combined["timestamp_utc"] = pd.to_datetime(combined["timestamp_utc"], utc=True, errors="coerce")
    combined = combined.dropna(subset=["zone_id", "pollutant", "timestamp_utc", "estimate"])

    # Keep one estimate per zone/pollutant/hour. Re-running the script with the
    # same source hour will update that hour instead of fabricating extra samples.
    combined = (
        combined.sort_values(["timestamp_utc", "latest_source_timestamp"])
        .drop_duplicates(["zone_id", "pollutant", "timestamp_utc"], keep="last")
        .sort_values(["zone_id", "pollutant", "timestamp_utc"])
        .reset_index(drop=True)
    )
    combined.to_csv(HISTORY_FILE, index=False, encoding="utf-8-sig")
    return combined


def build_subindices(history: pd.DataFrame) -> pd.DataFrame:
    frames = []

    for (zone_id, zone_name, pollutant), group in history.groupby(
        ["zone_id", "zone_name", "pollutant"], sort=False
    ):
        group = group.sort_values("timestamp_utc").drop_duplicates(
            "timestamp_utc", keep="last"
        )
        series = group.set_index("timestamp_utc")["estimate"].astype(float)

        rolling_24 = series.rolling("24h", closed="right", min_periods=1).agg(["mean", "count"])
        window_hours = 8 if pollutant in EIGHT_HOUR else 24
        if window_hours == 8:
            rolling_window = series.rolling("8h", closed="right", min_periods=1).agg(["mean", "count"])
        else:
            rolling_window = rolling_24

        valid_24 = rolling_24["count"].fillna(0).astype(int)
        valid_window = rolling_window["count"].fillna(0).astype(int)

        # Preserve Person 1's project rule: >=16 values in trailing 24h;
        # CO/O3 additionally require all 8 values in trailing 8h.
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
                index_value = safe_sub_index(pollutant, float(mean_value))
                sub_indices.append(index_value)
                statuses.append("Calculated" if index_value is not None else "Outside configured breakpoints")

        frames.append(pd.DataFrame({
            "zone_id": zone_id,
            "zone_name": zone_name,
            "timestamp_utc": series.index,
            "pollutant": pollutant,
            "rolling_mean": rolling_window["mean"].to_numpy(),
            "aqi_unit": "mg/m3" if pollutant == "CO" else "µg/m3",
            "window_hours": window_hours,
            "valid_hours_24h": valid_24.to_numpy(),
            "valid_hours_window": valid_window.to_numpy(),
            "sub_index": sub_indices,
            "sub_index_status": statuses,
        }))

    if not frames:
        return pd.DataFrame(columns=[
            "zone_id", "zone_name", "timestamp_utc", "pollutant",
            "rolling_mean", "aqi_unit", "window_hours",
            "valid_hours_24h", "valid_hours_window", "sub_index", "sub_index_status",
        ])
    return pd.concat(frames, ignore_index=True)


def build_overall_aqi(subindices: pd.DataFrame) -> pd.DataFrame:
    if subindices.empty:
        return pd.DataFrame()

    wide = subindices.pivot_table(
        index=["zone_id", "zone_name", "timestamp_utc"],
        columns="pollutant", values="sub_index", aggfunc="first"
    ).reindex(columns=list(SUPPORTED))
    wide.columns = [f"{p}_sub_index" for p in wide.columns]
    result = wide.reset_index()

    for pollutant in SUPPORTED:
        column = f"{pollutant}_sub_index"
        if column not in result:
            result[column] = pd.NA

    sub_cols = [f"{p}_sub_index" for p in SUPPORTED]
    aqi_values, categories, colors, dominant, statuses, counts = [], [], [], [], [], []

    for _, row in result.iterrows():
        valid = {
            p: float(row[f"{p}_sub_index"])
            for p in SUPPORTED
            if pd.notna(row[f"{p}_sub_index"])
        }
        enough = len(valid) >= 3 and any(p in valid for p in PARTICULATE)
        counts.append(len(valid))
        if enough:
            worst = max(valid, key=valid.get)
            value = int(valid[worst])
            category, color = get_aqi_category(value)
            aqi_values.append(value)
            categories.append(category)
            colors.append(color)
            dominant.append(worst)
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
    result["method"] = "Person 1 CPCB-style rolling averages + project coverage checks"
    return result.sort_values(["zone_id", "timestamp_utc"]).reset_index(drop=True)


def add_current_freshness(latest: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    if latest.empty:
        return latest

    recent = (
        history.sort_values("timestamp_utc")
        .groupby(["zone_id", "pollutant"], as_index=False)
        .tail(1)
    )
    freshness_rows = []
    for zone_id, group in recent.groupby("zone_id"):
        labels = group["freshness_status"].astype(str).tolist()
        oldest = pd.to_numeric(group["oldest_source_age_minutes"], errors="coerce").max()
        freshness = "Delayed (3-6 hours)" if any("Delayed" in x for x in labels) else (
            "Fresh" if any(x == "Fresh" for x in labels) else "Unknown"
        )
        freshness_rows.append({
            "zone_id": zone_id,
            "source_freshness": freshness,
            "max_oldest_source_age_minutes": oldest,
        })
    return latest.merge(pd.DataFrame(freshness_rows), on="zone_id", how="left")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading latest IDW estimates...")
    current = load_current_estimates()
    print(f"Usable AQI pollutant estimates this run: {len(current)}")

    history = append_history(current)
    print(f"Unique zone-pollutant hourly records stored: {len(history)}")
    print(f"History file: {HISTORY_FILE}")

    print("\nCalculating rolling pollutant sub-indices...")
    subindices = build_subindices(history)
    subindices.to_csv(SUBINDEX_FILE, index=False, encoding="utf-8-sig")

    print("Calculating neighbourhood AQI with sufficiency checks...")
    aqi_history = build_overall_aqi(subindices)

    if aqi_history.empty:
        print("No AQI timestamps available yet; waiting for rolling-window coverage.")
        return

    aqi_history.to_csv(AQI_HISTORY_FILE, index=False, encoding="utf-8-sig")
    latest = (
        aqi_history.sort_values("timestamp_utc")
        .groupby("zone_id", as_index=False)
        .tail(1)
        .sort_values("zone_id")
    )
    latest = add_current_freshness(latest, history)
    latest.to_csv(LATEST_AQI_FILE, index=False, encoding="utf-8-sig")

    print("\nLATEST NEIGHBOURHOOD AQI")
    display_cols = [
        "zone_id", "zone_name", "timestamp_utc", "aqi", "category",
        "dominant_pollutant", "valid_pollutant_count", "status",
        "source_freshness", "max_oldest_source_age_minutes",
    ]
    print(latest[display_cols].to_string(index=False))
    print(f"\nSub-index audit: {SUBINDEX_FILE}")
    print(f"AQI history: {AQI_HISTORY_FILE}")
    print(f"Latest AQI: {LATEST_AQI_FILE}")

    valid_count = int(latest["aqi"].notna().sum())
    print(f"\nValid neighbourhood AQIs: {valid_count}/{len(latest)}")
    if valid_count == 0:
        print("This is expected until the required hourly rolling-window coverage is collected.")


if __name__ == "__main__":
    main()
