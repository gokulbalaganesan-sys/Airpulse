"""Read-only end-to-end validation for the AirPulse project.

Save as:
    Airpulse/modules/final_project_check.py

Run from the Airpulse project root:
    python -m modules.final_project_check

The script does NOT modify project data. It checks the expected outputs from
Person 1 (historical AQI/database), Person 2 (IDW/historical neighbourhood AQI/
hotspots), Person 3 (48-hour persistence forecast), and the Streamlit page.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODULES_DIR = BASE_DIR / "modules"
PAGES_DIR = BASE_DIR / "pages"

EXPECTED_ZONES = {"Z01", "Z02", "Z03"}
SUPPORTED_AQI = {"PM2.5", "PM10", "NO2", "SO2", "CO", "O3"}
MAX_CURRENT_SOURCE_AGE_MINUTES = 360.0

results: list[tuple[str, str]] = []


def record(label: str, status: str, detail: str) -> None:
    results.append((status, label))
    print(f"[{status}] {label}: {detail}")


def read_csv(path: Path, label: str, required: bool = True) -> pd.DataFrame | None:
    if not path.is_file():
        record(label, "FAIL" if required else "WARN", f"file not found: {path}")
        return None
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        frame.columns = frame.columns.astype(str).str.strip().str.lower()
        record(label, "PASS", f"{len(frame):,} rows | {path.name}")
        return frame
    except Exception as exc:
        record(label, "FAIL" if required else "WARN", f"could not read file: {exc}")
        return None


def require_columns(
    frame: pd.DataFrame | None,
    columns: set[str],
    label: str,
) -> bool:
    if frame is None:
        return False
    missing = columns - set(frame.columns)
    if missing:
        record(label, "FAIL", f"missing columns: {', '.join(sorted(missing))}")
        return False
    return True


def normalized_pollutant(value: object) -> str:
    name = str(value).strip().upper()
    name = name.replace("₂", "2").replace("₃", "3")
    name = name.replace(" MASS", "").strip()
    return name


def check_zone_coverage(
    frame: pd.DataFrame,
    zone_column: str,
    label: str,
) -> None:
    zones = set(frame[zone_column].astype(str).str.strip().unique())
    missing = EXPECTED_ZONES - zones
    extra = zones - EXPECTED_ZONES
    if not missing and not extra:
        record(label, "PASS", f"all 3 expected zones present: {', '.join(sorted(zones))}")
    else:
        record(
            label,
            "FAIL",
            f"missing zones={sorted(missing)}; unexpected zones={sorted(extra)}",
        )


def main() -> int:
    print("=" * 76)
    print("AIRPULSE — READ-ONLY END-TO-END PROJECT CHECK")
    print("=" * 76)
    print(f"Project folder: {BASE_DIR}")
    print("No files will be modified.\n")

    # ------------------------------------------------------------------
    # 1. Current Person 2 spatial IDW output
    # ------------------------------------------------------------------
    current = read_csv(DATA_DIR / "neighborhood_estimates.csv", "Current IDW estimates")
    if require_columns(
        current,
        {
            "zone_id", "zone_name", "pollutant", "estimate", "station_count",
            "confidence", "freshness_status", "latest_source_timestamp",
            "oldest_source_age_minutes",
        },
        "Current IDW schema",
    ):
        check_zone_coverage(current, "zone_id", "Current IDW zone coverage")
        current["pollutant_clean"] = current["pollutant"].map(normalized_pollutant)
        current["estimate"] = pd.to_numeric(current["estimate"], errors="coerce")
        core = current[current["pollutant_clean"].isin(SUPPORTED_AQI)].copy()

        if core.empty:
            record("Current IDW AQI pollutant coverage", "FAIL", "no supported AQI pollutants")
        else:
            counts = core.groupby("zone_id")["pollutant_clean"].nunique()
            okay = all(counts.get(zone, 0) >= 3 for zone in EXPECTED_ZONES)
            record(
                "Current IDW AQI pollutant coverage",
                "PASS" if okay else "FAIL",
                "; ".join(f"{zone}: {counts.get(zone, 0)} pollutants" for zone in sorted(EXPECTED_ZONES)),
            )

        ages = pd.to_numeric(current["oldest_source_age_minutes"], errors="coerce")
        max_age = ages.max()
        if pd.isna(max_age):
            record("Current IDW contributor freshness", "WARN", "oldest source age unavailable")
        elif max_age <= MAX_CURRENT_SOURCE_AGE_MINUTES:
            record(
                "Current IDW contributor freshness",
                "PASS",
                f"oldest contributing reading age max = {max_age:.1f} minutes",
            )
        else:
            record(
                "Current IDW contributor freshness",
                "WARN",
                f"oldest contributing reading age max = {max_age:.1f} minutes (>6h); refresh before presenting as current",
            )

    # ------------------------------------------------------------------
    # 2. Historical IDW estimates and neighbourhood AQI
    # ------------------------------------------------------------------
    historical_estimates = read_csv(
        DATA_DIR / "historical_neighborhood_estimates.csv",
        "Historical neighbourhood IDW estimates",
    )
    if require_columns(
        historical_estimates,
        {"zone_id", "timestamp_utc", "pollutant", "estimate", "station_count"},
        "Historical neighbourhood estimate schema",
    ):
        check_zone_coverage(
            historical_estimates, "zone_id", "Historical estimate zone coverage"
        )
        record(
            "Historical estimate volume",
            "PASS" if len(historical_estimates) > 0 else "FAIL",
            f"{len(historical_estimates):,} historical IDW estimates",
        )

    historical_aqi = read_csv(
        DATA_DIR / "historical_neighborhood_aqi.csv",
        "Historical neighbourhood AQI",
    )
    latest_common = None
    if require_columns(
        historical_aqi,
        {
            "zone_id", "zone_name", "timestamp_utc", "aqi", "category",
            "dominant_pollutant", "status",
        },
        "Historical neighbourhood AQI schema",
    ):
        historical_aqi["zone_id"] = historical_aqi["zone_id"].astype(str).str.strip()
        historical_aqi["timestamp_utc"] = pd.to_datetime(
            historical_aqi["timestamp_utc"], utc=True, errors="coerce"
        )
        historical_aqi["aqi"] = pd.to_numeric(historical_aqi["aqi"], errors="coerce")
        valid = historical_aqi[
            historical_aqi["aqi"].notna()
            & historical_aqi["timestamp_utc"].notna()
            & historical_aqi["status"].astype(str).str.casefold().eq("valid")
        ].copy()
        check_zone_coverage(valid, "zone_id", "Historical valid AQI zone coverage")
        record(
            "Historical valid AQI volume",
            "PASS" if len(valid) > 0 else "FAIL",
            f"{len(valid):,} valid rows out of {len(historical_aqi):,}",
        )

        per_time = valid.groupby("timestamp_utc")["zone_id"].nunique()
        common = per_time[per_time >= len(EXPECTED_ZONES)].index
        if len(common):
            latest_common = max(common)
            snapshot = valid[valid["timestamp_utc"] == latest_common].drop_duplicates(
                "zone_id", keep="last"
            )
            values = ", ".join(
                f"{row.zone_name}={row.aqi:.0f}"
                for row in snapshot.sort_values("zone_id").itertuples(index=False)
            )
            record(
                "Latest common historical AQI snapshot",
                "PASS",
                f"{latest_common} UTC | {values}",
            )
        else:
            record(
                "Latest common historical AQI snapshot",
                "FAIL",
                "no timestamp with valid AQI for all three zones",
            )

    # ------------------------------------------------------------------
    # 3. Hotspot report
    # ------------------------------------------------------------------
    hotspots = read_csv(
        DATA_DIR / "historical_neighborhood_hotspot_status.csv",
        "Historical hotspot status",
    )
    if require_columns(
        hotspots,
        {"zone_id", "timestamp_utc", "aqi", "hotspot", "hotspot_reason"},
        "Historical hotspot schema",
    ):
        check_zone_coverage(hotspots, "zone_id", "Hotspot zone coverage")
        hotspot_count = int(
            hotspots["hotspot"].astype(str).str.strip().str.casefold()
            .isin(["true", "1", "yes"]).sum()
        )
        record(
            "Hotspot status",
            "PASS",
            f"{hotspot_count} hotspot(s) in {len(hotspots)} zone rows",
        )
        if latest_common is not None:
            hotspot_times = pd.to_datetime(hotspots["timestamp_utc"], utc=True, errors="coerce")
            if (hotspot_times == latest_common).all():
                record(
                    "Hotspot/AQI timestamp alignment",
                    "PASS",
                    f"all hotspot rows match {latest_common}",
                )
            else:
                record(
                    "Hotspot/AQI timestamp alignment",
                    "WARN",
                    "hotspot report is not for the latest common AQI timestamp; regenerate hotspot report",
                )

    # ------------------------------------------------------------------
    # 4. Person 3's 48-hour pollutant forecast
    # ------------------------------------------------------------------
    forecast = read_csv(
        DATA_DIR / "neighborhood_forecasts.csv",
        "48-hour pollutant forecast",
    )
    if require_columns(
        forecast,
        {"location_id", "zone_name", "forecast_time", "pm25", "pm10"},
        "Pollutant forecast schema",
    ):
        forecast["location_id"] = forecast["location_id"].astype(str).str.strip()
        forecast["forecast_time"] = pd.to_datetime(
            forecast["forecast_time"], utc=True, errors="coerce"
        )
        for column in ("pm25", "pm10"):
            forecast[column] = pd.to_numeric(forecast[column], errors="coerce")

        check_zone_coverage(forecast, "location_id", "Forecast zone coverage")
        counts = forecast.groupby("location_id").size()
        balanced = all(counts.get(zone, 0) == 48 for zone in EXPECTED_ZONES)
        record(
            "Forecast horizon",
            "PASS" if balanced else "FAIL",
            "; ".join(f"{zone}: {counts.get(zone, 0)} hours" for zone in sorted(EXPECTED_ZONES)),
        )
        pm25_missing = int(forecast["pm25"].isna().sum())
        pm10_missing = int(forecast["pm10"].isna().sum())
        record(
            "Forecast pollutant values",
            "PASS" if pm25_missing == 0 and pm10_missing == 0 else "WARN",
            f"PM2.5 missing={pm25_missing}; PM10 missing={pm10_missing}",
        )

    # ------------------------------------------------------------------
    # 5. Person 3's AQI baseline forecast
    # ------------------------------------------------------------------
    forecast_aqi = read_csv(DATA_DIR / "forecast_aqi.csv", "48-hour AQI baseline")
    if require_columns(
        forecast_aqi,
        {
            "location_id", "forecast_time", "predicted_aqi", "category",
            "status", "input_pollutant_count", "data_status",
        },
        "AQI forecast schema",
    ):
        forecast_aqi["location_id"] = forecast_aqi["location_id"].astype(str).str.strip()
        forecast_aqi["forecast_time"] = pd.to_datetime(
            forecast_aqi["forecast_time"], utc=True, errors="coerce"
        )
        forecast_aqi["predicted_aqi"] = pd.to_numeric(
            forecast_aqi["predicted_aqi"], errors="coerce"
        )
        check_zone_coverage(forecast_aqi, "location_id", "AQI forecast zone coverage")
        valid_forecast = forecast_aqi["predicted_aqi"].notna()
        record(
            "Valid AQI forecast records",
            "PASS" if bool(valid_forecast.all()) else "WARN",
            f"{int(valid_forecast.sum()):,}/{len(forecast_aqi):,} rows have numerical AQI",
        )
        status_counts = forecast_aqi["status"].astype(str).value_counts().to_dict()
        record("AQI forecast sufficiency", "PASS" if valid_forecast.all() else "WARN", str(status_counts))
        freshness = sorted(forecast_aqi["data_status"].dropna().astype(str).unique())
        record("AQI forecast input freshness labels", "PASS", ", ".join(freshness) or "not specified")

    # ------------------------------------------------------------------
    # 6. Dashboard and forecast source code integration
    # ------------------------------------------------------------------
    prediction_file = BASE_DIR / "prediction.py"
    if prediction_file.is_file():
        prediction_text = prediction_file.read_text(encoding="utf-8", errors="replace")
        has_six_hour = "MAX_FORECAST_INPUT_AGE_MINUTES = 360.0" in prediction_text
        has_oldest_age = "oldest_source_age_minutes" in prediction_text and "oldest contributing station" in prediction_text
        if has_six_hour and has_oldest_age:
            record("Prediction module freshness safeguards", "PASS", "6-hour limit and oldest-contributor age check found")
        else:
            record("Prediction module freshness safeguards", "WARN", "check that the updated prediction.py is installed")

    dashboard_file = PAGES_DIR / "NEIGHBORHOOD_MONITOR.py"
    if dashboard_file.is_file():
        dashboard_text = dashboard_file.read_text(encoding="utf-8", errors="replace")
        required_markers = [
            "show_neighborhood_map",
            "show_forecast_panel",
            "forecast_aqi.csv",
            "historical_neighborhood_aqi.csv",
        ]
        missing_markers = [marker for marker in required_markers if marker not in dashboard_text]
        if not missing_markers:
            record("Neighbourhood dashboard integration", "PASS", "map, historical AQI and forecast panels found")
        else:
            record("Neighbourhood dashboard integration", "WARN", f"missing code markers: {missing_markers}")
    else:
        record("Neighbourhood dashboard integration", "WARN", "pages/NEIGHBORHOOD_MONITOR.py not found")

    # ------------------------------------------------------------------
    # 7. Final scorecard
    # ------------------------------------------------------------------
    print("\n" + "=" * 76)
    print("FINAL SCORECARD")
    print("=" * 76)
    passed = sum(status == "PASS" for status, _ in results)
    warned = sum(status == "WARN" for status, _ in results)
    failed = sum(status == "FAIL" for status, _ in results)
    print(f"PASS: {passed} | WARN: {warned} | FAIL: {failed}")

    if failed:
        print("\nAction required: fix the FAIL checks before presenting the full pipeline.")
        return 1
    if warned:
        print("\nCore checks passed with warnings. Review freshness and any optional outputs.")
        return 0

    print("\nAll checks passed. AirPulse is ready for an end-to-end demonstration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
