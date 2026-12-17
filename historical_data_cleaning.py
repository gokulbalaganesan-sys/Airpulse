"""Quality-screen OpenAQ historical hourly observations for AirPulse.

Run from the Airpulse project root:
    python -m modules.historical_data_cleaning

The raw historical_station_observations.csv is never changed. The script writes:
    data/historical_station_observations_cleaned.csv
    data/historical_station_observations_flagged_review.csv
    data/historical_station_observations_rejected.csv
    validation/historical_cleaning_summary.csv
    validation/historical_cleaning_report.txt

The cleaned file contains structurally valid, non-negative, unflagged rows.
Flagged rows are separated for review. Invalid rows are retained in a rejection
file with reasons. No missing values are imputed and no statistical outliers are
removed automatically.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
VALIDATION_DIR = BASE_DIR / "validation"
INPUT_FILE = DATA_DIR / "historical_station_observations.csv"
CLEAN_FILE = DATA_DIR / "historical_station_observations_cleaned.csv"
FLAGGED_FILE = DATA_DIR / "historical_station_observations_flagged_review.csv"
REJECTED_FILE = DATA_DIR / "historical_station_observations_rejected.csv"
SUMMARY_FILE = VALIDATION_DIR / "historical_cleaning_summary.csv"
REPORT_FILE = VALIDATION_DIR / "historical_cleaning_report.txt"
CHUNK_SIZE = 100_000

REQUIRED_COLUMNS = {
    "timestamp", "station_id", "sensor_id", "pollutant", "value", "unit",
    "latitude", "longitude", "has_flags", "quality_status",
}


def write_chunk(frame: pd.DataFrame, path: Path) -> None:
    if frame.empty:
        return
    frame.to_csv(
        path,
        mode="a",
        header=not path.exists(),
        index=False,
        encoding="utf-8-sig" if not path.exists() else "utf-8",
    )


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}\n"
            "Run historical data collection before cleaning."
        )

    # Read only the header first and fail clearly if the expected schema differs.
    header = pd.read_csv(INPUT_FILE, nrows=0, encoding="utf-8-sig")
    header.columns = header.columns.astype(str).str.strip().str.lower()
    missing = REQUIRED_COLUMNS - set(header.columns)
    if missing:
        raise ValueError(f"Historical CSV is missing required columns: {sorted(missing)}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    # Remove only outputs produced by this cleaning script, never the raw input.
    for output in (CLEAN_FILE, FLAGGED_FILE, REJECTED_FILE, SUMMARY_FILE, REPORT_FILE):
        if output.exists():
            output.unlink()

    totals = Counter()
    status_counts: Counter[str] = Counter()
    summary_counts: dict[tuple[str, str], Counter[str]] = {}
    time_min: pd.Timestamp | None = None
    time_max: pd.Timestamp | None = None

    print("Cleaning historical OpenAQ records in chunks...")
    print("Raw input:", INPUT_FILE)
    print("Chunk size:", f"{CHUNK_SIZE:,}")

    for chunk_number, chunk in enumerate(
        pd.read_csv(INPUT_FILE, chunksize=CHUNK_SIZE, encoding="utf-8-sig"),
        start=1,
    ):
        chunk.columns = chunk.columns.astype(str).str.strip().str.lower()
        totals["read"] += len(chunk)

        # Normalize types without changing the source measurements or units.
        timestamp = pd.to_datetime(chunk["timestamp"], utc=True, errors="coerce")
        value = pd.to_numeric(chunk["value"], errors="coerce")
        latitude = pd.to_numeric(chunk["latitude"], errors="coerce")
        longitude = pd.to_numeric(chunk["longitude"], errors="coerce")
        status = chunk["quality_status"].fillna("").astype(str).str.strip().str.lower()
        has_flags = chunk["has_flags"].astype(str).str.strip().str.lower().isin(
            {"true", "1", "yes", "y"}
        )
        unit_present = chunk["unit"].fillna("").astype(str).str.strip().ne("")
        id_present = chunk["station_id"].notna() & chunk["sensor_id"].notna()
        pollutant_present = chunk["pollutant"].fillna("").astype(str).str.strip().ne("")

        timestamp_ok = timestamp.notna()
        value_ok = value.notna() & np.isfinite(value)
        nonnegative = value_ok & value.ge(0)
        coordinates_ok = (
            latitude.notna() & longitude.notna()
            & latitude.between(-90, 90) & longitude.between(-180, 180)
        )

        # A structural-validity check, not a claim that all values are scientifically verified.
        valid = (
            timestamp_ok & nonnegative & coordinates_ok & unit_present
            & id_present & pollutant_present
        )
        flagged = has_flags | status.eq("flagged_review")
        clean_mask = valid & ~flagged
        flagged_mask = valid & flagged
        rejected_mask = ~valid

        cleaned = chunk.loc[clean_mask].copy()
        cleaned["timestamp"] = timestamp.loc[clean_mask].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        write_chunk(cleaned, CLEAN_FILE)
        totals["cleaned_unflagged"] += len(cleaned)

        review = chunk.loc[flagged_mask].copy()
        if not review.empty:
            review["timestamp"] = timestamp.loc[flagged_mask].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            review["review_note"] = "OpenAQ flag present; inspect before analysis"
            write_chunk(review, FLAGGED_FILE)
        totals["flagged_for_review"] += len(review)

        rejected = chunk.loc[rejected_mask].copy()
        if not rejected.empty:
            reasons = pd.Series("", index=rejected.index, dtype="object")
            reasons.loc[~timestamp_ok.loc[rejected.index]] += "invalid_timestamp;"
            reasons.loc[~value_ok.loc[rejected.index]] += "missing_or_non_numeric_value;"
            reasons.loc[value_ok.loc[rejected.index] & value.loc[rejected.index].lt(0)] += "negative_value;"
            reasons.loc[~coordinates_ok.loc[rejected.index]] += "missing_or_invalid_coordinates;"
            reasons.loc[~unit_present.loc[rejected.index]] += "missing_unit;"
            reasons.loc[~id_present.loc[rejected.index]] += "missing_station_or_sensor_id;"
            reasons.loc[~pollutant_present.loc[rejected.index]] += "missing_pollutant;"
            rejected["cleaning_reason"] = reasons.str.rstrip(";")
            write_chunk(rejected, REJECTED_FILE)
        totals["rejected"] += len(rejected)

        status_counts.update(status.value_counts(dropna=False).to_dict())
        for (pollutant, unit), count in chunk.groupby(
            ["pollutant", "unit"], dropna=False
        ).size().items():
            key = (str(pollutant), str(unit))
            bucket = summary_counts.setdefault(key, Counter())
            bucket["total_rows"] += int(count)
            bucket["cleaned_unflagged"] += int(
                ((chunk["pollutant"].astype(str) == str(pollutant))
                 & (chunk["unit"].astype(str) == str(unit)) & clean_mask).sum()
            )
            bucket["flagged_for_review"] += int(
                ((chunk["pollutant"].astype(str) == str(pollutant))
                 & (chunk["unit"].astype(str) == str(unit)) & flagged_mask).sum()
            )
            bucket["rejected"] += int(
                ((chunk["pollutant"].astype(str) == str(pollutant))
                 & (chunk["unit"].astype(str) == str(unit)) & rejected_mask).sum()
            )

        valid_times = timestamp.dropna()
        if not valid_times.empty:
            chunk_min, chunk_max = valid_times.min(), valid_times.max()
            time_min = chunk_min if time_min is None else min(time_min, chunk_min)
            time_max = chunk_max if time_max is None else max(time_max, chunk_max)

        print(
            f"Chunk {chunk_number}: read {len(chunk):,} | "
            f"clean {len(cleaned):,} | review {len(review):,} | rejected {len(rejected):,}"
        )

    summary_rows = []
    for (pollutant, unit), counts in sorted(summary_counts.items()):
        summary_rows.append({"pollutant": pollutant, "unit": unit, **counts})
    pd.DataFrame(summary_rows).to_csv(SUMMARY_FILE, index=False, encoding="utf-8-sig")

    report_lines = [
        "AIRPULSE HISTORICAL DATA CLEANING REPORT",
        "=" * 44,
        f"Raw input: {INPUT_FILE}",
        f"Rows read: {totals['read']:,}",
        f"Structurally valid, unflagged rows: {totals['cleaned_unflagged']:,}",
        f"Structurally valid, flagged rows for review: {totals['flagged_for_review']:,}",
        f"Rejected rows (kept separately with reasons): {totals['rejected']:,}",
        f"Timestamp range (UTC): {time_min} to {time_max}",
        "",
        "Original quality_status counts:",
    ]
    for status_name, count in sorted(status_counts.items()):
        report_lines.append(f"  {status_name}: {count:,}")
    report_lines.extend([
        "",
        "Output files:",
        f"  Cleaned unflagged data: {CLEAN_FILE}",
        f"  Flagged review data: {FLAGGED_FILE}",
        f"  Rejected rows and reasons: {REJECTED_FILE}",
        f"  Pollutant/unit summary: {SUMMARY_FILE}",
        "",
        "Important interpretation:",
        "  - The raw source CSV was not modified.",
        "  - Flagged measurements were separated, not silently discarded.",
        "  - Missing or invalid values were not imputed.",
        "  - No statistical outliers were automatically removed.",
        "  - Unflagged means no OpenAQ flag was returned; it is not independent scientific validation.",
        "  - Original units were preserved; convert units only with pollutant-specific rules.",
    ])
    REPORT_FILE.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\nCLEANING COMPLETED")
    print("Rows read:", f"{totals['read']:,}")
    print("Cleaned unflagged:", f"{totals['cleaned_unflagged']:,}")
    print("Flagged for review:", f"{totals['flagged_for_review']:,}")
    print("Rejected:", f"{totals['rejected']:,}")
    print("Report:", REPORT_FILE)
    print("Pollutant/unit summary:", SUMMARY_FILE)
    print("Raw file preserved:", INPUT_FILE)


if __name__ == "__main__":
    main()
