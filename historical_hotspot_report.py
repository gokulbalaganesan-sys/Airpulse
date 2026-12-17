"""Generate the latest historical hotspot report for AirPulse.

Save as: modules/historical_hotspot_report.py
Run:
    python -m modules.historical_hotspot_report

Reads:
    data/historical_neighborhood_aqi.csv
Uses:
    modules/hotspot_detection.py

Writes:
    data/historical_neighborhood_hotspot_status.csv
    data/historical_neighborhood_hotspots.csv

A rapid rise is compared with the AQI exactly six hours earlier. If an exact
six-hour comparison is unavailable, only the high-AQI threshold is evaluated.
All outputs are historical estimates, not live alerts.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from modules.hotspot_detection import detect_hotspots


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

AQI_FILE = DATA_DIR / "historical_neighborhood_aqi.csv"
STATUS_FILE = DATA_DIR / "historical_neighborhood_hotspot_status.csv"
HOTSPOT_FILE = DATA_DIR / "historical_neighborhood_hotspots.csv"

HIGH_AQI_THRESHOLD = 200
RAPID_RISE_THRESHOLD = 50
COMPARISON_HOURS = 6

STATUS_COLUMNS = [
    "zone_id", "zone_name", "timestamp_utc", "aqi", "category",
    "dominant_pollutant", "previous_aqi_6h", "change_6h",
    "hotspot", "hotspot_reason", "data_type",
]
HOTSPOT_COLUMNS = [
    "zone_id", "zone_name", "aqi", "timestamp", "status",
    "confidence", "reasons", "data_type",
]


def main() -> None:
    if not AQI_FILE.is_file():
        raise FileNotFoundError(
            f"Missing {AQI_FILE}. Run python -m modules.historical_neighborhood_aqi first."
        )

    aqi = pd.read_csv(AQI_FILE, encoding="utf-8-sig", low_memory=False)
    required = {"zone_id", "zone_name", "timestamp_utc", "aqi", "status"}
    missing = required - set(aqi.columns)
    if missing:
        raise ValueError(f"Historical AQI file is missing columns: {sorted(missing)}")

    aqi["zone_id"] = aqi["zone_id"].astype(str).str.strip()
    aqi["timestamp_utc"] = pd.to_datetime(
        aqi["timestamp_utc"], utc=True, errors="coerce"
    )
    aqi["aqi"] = pd.to_numeric(aqi["aqi"], errors="coerce")

    valid = aqi[
        aqi["timestamp_utc"].notna()
        & aqi["aqi"].notna()
        & aqi["status"].astype(str).str.casefold().eq("valid")
    ].copy()

    if valid.empty:
        raise RuntimeError("No valid neighbourhood AQI values are available for hotspot detection.")

    # Use the latest timestamp at which all three neighbourhoods have valid AQI.
    zone_count = valid.groupby("timestamp_utc")["zone_id"].nunique()
    common_times = zone_count[zone_count >= 3].index
    if len(common_times) == 0:
        raise RuntimeError(
            "No timestamp has valid AQI for all three neighbourhoods. "
            "Check historical_neighborhood_aqi.csv."
        )

    latest_time = max(common_times)
    comparison_time = latest_time - pd.Timedelta(hours=COMPARISON_HOURS)

    current = valid[valid["timestamp_utc"] == latest_time].copy()
    current = current.drop_duplicates("zone_id", keep="last")

    previous = valid[valid["timestamp_utc"] == comparison_time].copy()
    previous = previous.drop_duplicates("zone_id", keep="last")

    previous_results = {
        str(row.zone_id): {"aqi": float(row.aqi)}
        for row in previous.itertuples(index=False)
    }

    zone_results = []
    for row in current.itertuples(index=False):
        zone_results.append({
            "zone_id": str(row.zone_id),
            "zone_name": str(row.zone_name),
            "aqi": float(row.aqi),
            "timestamp": row.timestamp_utc.isoformat(),
            "status": "Historical estimate",
            "confidence": "IDW historical estimate",
        })

    detected = detect_hotspots(
        zone_results,
        previous_results=previous_results,
        high_aqi_threshold=HIGH_AQI_THRESHOLD,
        rapid_rise_threshold=RAPID_RISE_THRESHOLD,
    )

    detected_by_zone = {item["zone_id"]: item for item in detected}
    status_rows = []

    for row in current.itertuples(index=False):
        zone_id = str(row.zone_id)
        previous_row = previous[previous["zone_id"] == zone_id]
        previous_aqi = float(previous_row.iloc[-1]["aqi"]) if not previous_row.empty else None
        change = float(row.aqi) - previous_aqi if previous_aqi is not None else None
        hotspot = detected_by_zone.get(zone_id)

        status_rows.append({
            "zone_id": zone_id,
            "zone_name": str(row.zone_name),
            "timestamp_utc": row.timestamp_utc.isoformat(),
            "aqi": float(row.aqi),
            "category": getattr(row, "category", None),
            "dominant_pollutant": getattr(row, "dominant_pollutant", None),
            "previous_aqi_6h": previous_aqi,
            "change_6h": change,
            "hotspot": bool(hotspot),
            "hotspot_reason": "; ".join(hotspot["reasons"]) if hotspot else "No threshold met",
            "data_type": "Historical estimate",
        })

    status_df = pd.DataFrame(status_rows, columns=STATUS_COLUMNS)
    status_df.to_csv(STATUS_FILE, index=False, encoding="utf-8-sig")

    hotspot_rows = []
    for item in detected:
        hotspot_rows.append({
            **item,
            "reasons": "; ".join(item.get("reasons", [])),
            "data_type": "Historical estimate",
        })
    hotspots_df = pd.DataFrame(hotspot_rows, columns=HOTSPOT_COLUMNS)
    hotspots_df.to_csv(HOTSPOT_FILE, index=False, encoding="utf-8-sig")

    print("\nHISTORICAL HOTSPOT DETECTION COMPLETED")
    print(f"Latest common AQI timestamp: {latest_time}")
    print(f"Six-hour comparison timestamp: {comparison_time}")
    print(f"Zones evaluated: {len(status_df)}")
    print(f"Zones with exact 6-hour comparison: {len(previous_results)}")
    print(f"Hotspots detected: {len(hotspots_df)}")
    print("\nLATEST ZONE STATUS")
    print(status_df.to_string(index=False))
    print(f"\nStatus report: {STATUS_FILE}")
    print(f"Hotspot events: {HOTSPOT_FILE}")
    print("\nNOTE: These are historical hotspot indicators, not live public warnings.")


if __name__ == "__main__":
    main()
