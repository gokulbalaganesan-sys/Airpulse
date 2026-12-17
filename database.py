"""
AirPulse SQLite database builder.

Place this file at:
    Airpulse/modules/database.py

Run from the Airpulse project root:
    python -m modules.database

The script imports CSV files in batches and keeps the original CSV files unchanged.
It stores source fields as TEXT to preserve the exact values and units from OpenAQ.
Use CAST(column AS REAL) in SQL when doing numeric calculations.
"""

from __future__ import annotations

import csv
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
VALIDATION_DIR = BASE_DIR / "validation"
DB_PATH = DATA_DIR / "airpulse.db"
BATCH_SIZE = 10_000

# (source file path, SQLite table name)
IMPORTS = [
    (DATA_DIR / "sensor_inventory.csv", "sensor_inventory"),
    (DATA_DIR / "neighborhoods.csv", "neighborhoods"),
    (
        DATA_DIR / "historical_station_observations_cleaned.csv",
        "historical_observations",
    ),
    (
        DATA_DIR / "historical_station_observations_flagged_review.csv",
        "flagged_observations",
    ),
    (
        DATA_DIR / "historical_station_observations_rejected.csv",
        "rejected_observations",
    ),
    (DATA_DIR / "historical_station_aqi.csv", "historical_aqi"),
    (
        DATA_DIR / "historical_station_subindices.csv",
        "pollutant_subindices",
    ),
    (
        VALIDATION_DIR / "historical_cleaning_summary.csv",
        "historical_cleaning_summary",
    ),
    (
        VALIDATION_DIR / "historical_aqi_summary.csv",
        "historical_aqi_summary",
    ),
    (
        VALIDATION_DIR / "historical_aqi_pollutant_summary.csv",
        "historical_aqi_pollutant_summary",
    ),
]

REQUIRED_FILES = {
    DATA_DIR / "historical_station_observations_cleaned.csv",
    DATA_DIR / "historical_station_aqi.csv",
}


def quote_identifier(identifier: str) -> str:
    """Safely quote a SQLite table or column identifier."""
    return '"' + identifier.replace('"', '""') + '"'


def unique_headers(raw_headers: list[str]) -> list[str]:
    """Clean CSV headers and make duplicate header names unique."""
    result: list[str] = []
    used: set[str] = set()

    for index, raw in enumerate(raw_headers, start=1):
        name = (raw or "").strip().lstrip("\ufeff")
        if not name:
            name = f"column_{index}"

        candidate = name
        suffix = 2
        while candidate.casefold() in used:
            candidate = f"{name}_{suffix}"
            suffix += 1

        used.add(candidate.casefold())
        result.append(candidate)

    if not result:
        raise ValueError("CSV has no header row.")

    return result


def create_import_log(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS database_import_log (
            source_file TEXT PRIMARY KEY,
            target_table TEXT NOT NULL,
            rows_imported INTEGER NOT NULL,
            imported_at_utc TEXT NOT NULL
        )
        """
    )


def import_csv(
    connection: sqlite3.Connection,
    source_path: Path,
    table_name: str,
) -> int:
    """
    Import one CSV through a temporary table.
    The existing destination table is replaced only after the new import succeeds.
    """
    if not source_path.is_file():
        print(f"SKIPPED (file not found): {source_path}")
        return 0

    temporary_table = f"{table_name}__new"
    row_count = 0

    print(f"\nImporting {source_path.name} -> {table_name}")

    with source_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.reader(csv_file)
        try:
            raw_headers = next(reader)
        except StopIteration as exc:
            raise ValueError(f"{source_path} is empty.") from exc

        headers = unique_headers(raw_headers)
        column_sql = ", ".join(
            f"{quote_identifier(column)} TEXT" for column in headers
        )
        placeholders = ", ".join("?" for _ in headers)
        insert_sql = (
            f"INSERT INTO {quote_identifier(temporary_table)} "
            f"({', '.join(quote_identifier(c) for c in headers)}) "
            f"VALUES ({placeholders})"
        )

        # Keep each file import atomic. The old table remains until the new
        # temporary table has been fully populated.
        connection.execute("BEGIN")
        try:
            connection.execute(
                f"DROP TABLE IF EXISTS {quote_identifier(temporary_table)}"
            )
            connection.execute(
                f"CREATE TABLE {quote_identifier(temporary_table)} ({column_sql})"
            )

            batch: list[tuple[str | None, ...]] = []
            for row in reader:
                if not row:
                    continue

                # Handle malformed row widths without losing the whole import.
                if len(row) < len(headers):
                    row = row + [""] * (len(headers) - len(row))
                elif len(row) > len(headers):
                    row = row[: len(headers)]

                values = tuple(value if value != "" else None for value in row)
                batch.append(values)

                if len(batch) >= BATCH_SIZE:
                    connection.executemany(insert_sql, batch)
                    row_count += len(batch)
                    batch.clear()
                    print(f"  Imported {row_count:,} rows...", end="\r")

            if batch:
                connection.executemany(insert_sql, batch)
                row_count += len(batch)

            connection.execute(
                f"DROP TABLE IF EXISTS {quote_identifier(table_name)}"
            )
            connection.execute(
                f"ALTER TABLE {quote_identifier(temporary_table)} "
                f"RENAME TO {quote_identifier(table_name)}"
            )

            imported_at = datetime.now(timezone.utc).isoformat()
            connection.execute(
                """
                INSERT INTO database_import_log
                    (source_file, target_table, rows_imported, imported_at_utc)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(source_file) DO UPDATE SET
                    target_table = excluded.target_table,
                    rows_imported = excluded.rows_imported,
                    imported_at_utc = excluded.imported_at_utc
                """,
                (source_path.name, table_name, row_count, imported_at),
            )
            connection.commit()

        except Exception:
            connection.rollback()
            raise

    print(f"  Completed: {row_count:,} rows")
    return row_count


def get_table_columns(
    connection: sqlite3.Connection, table_name: str
) -> dict[str, str]:
    rows = connection.execute(
        f"PRAGMA table_info({quote_identifier(table_name)})"
    ).fetchall()
    return {str(row[1]).casefold(): str(row[1]) for row in rows}


def create_indexes(connection: sqlite3.Connection) -> None:
    """Create useful lookup indexes only when the source column exists."""
    index_targets = {
        "sensor_inventory": ["station_id", "sensor_id", "pollutant"],
        "historical_observations": [
            "station_id",
            "sensor_id",
            "pollutant",
            "timestamp",
            "datetime_from_utc",
        ],
        "flagged_observations": ["station_id", "sensor_id", "pollutant"],
        "rejected_observations": ["station_id", "sensor_id", "pollutant"],
        "historical_aqi": ["station_id", "timestamp_utc", "status", "category"],
        "pollutant_subindices": [
            "station_id",
            "timestamp_utc",
            "pollutant",
        ],
    }

    for table_name, wanted_columns in index_targets.items():
        columns = get_table_columns(connection, table_name)
        if not columns:
            continue

        for wanted in wanted_columns:
            actual = columns.get(wanted.casefold())
            if actual is None:
                continue

            index_name = f"idx_{table_name}_{wanted}"
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS {quote_identifier(index_name)} "
                f"ON {quote_identifier(table_name)} ({quote_identifier(actual)})"
            )

    connection.commit()


def build_stations_table(connection: sqlite3.Connection) -> int:
    """
    Build a station dimension table from cleaned observations.
    Station coordinates and names are retained as text exactly as imported.
    """
    columns = get_table_columns(connection, "historical_observations")
    station_id = columns.get("station_id")
    if station_id is None:
        print("Station table not created: station_id column is unavailable.")
        return 0

    station_name = columns.get("station_name")
    latitude = columns.get("latitude")
    longitude = columns.get("longitude")

    def aggregate(column: str | None, alias: str) -> str:
        if column is None:
            return f"NULL AS {quote_identifier(alias)}"
        return (
            f"MAX({quote_identifier(column)}) AS {quote_identifier(alias)}"
        )

    connection.execute("DROP TABLE IF EXISTS stations")
    connection.execute(
        f"""
        CREATE TABLE stations AS
        SELECT
            {quote_identifier(station_id)} AS station_id,
            {aggregate(station_name, "station_name")},
            {aggregate(latitude, "latitude")},
            {aggregate(longitude, "longitude")}
        FROM historical_observations
        WHERE {quote_identifier(station_id)} IS NOT NULL
        GROUP BY {quote_identifier(station_id)}
        """
    )
    connection.execute(
        "CREATE UNIQUE INDEX idx_stations_station_id ON stations(station_id)"
    )
    connection.commit()

    count = connection.execute("SELECT COUNT(*) FROM stations").fetchone()[0]
    return int(count)


def print_database_summary(connection: sqlite3.Connection) -> None:
    print("\n" + "=" * 64)
    print("AIRPULSE DATABASE SUMMARY")
    print("=" * 64)
    print(f"Database: {DB_PATH}")

    tables = [
        "stations",
        "sensor_inventory",
        "neighborhoods",
        "historical_observations",
        "flagged_observations",
        "rejected_observations",
        "historical_aqi",
        "pollutant_subindices",
        "historical_cleaning_summary",
        "historical_aqi_summary",
        "historical_aqi_pollutant_summary",
    ]

    for table in tables:
        exists = connection.execute(
            """
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND name = ?
            """,
            (table,),
        ).fetchone()

        if not exists:
            continue

        count = connection.execute(
            f"SELECT COUNT(*) FROM {quote_identifier(table)}"
        ).fetchone()[0]
        print(f"{table:38s} {count:>12,} rows")

    aqi_columns = get_table_columns(connection, "historical_aqi")
    if "aqi" in aqi_columns:
        aqi_column = quote_identifier(aqi_columns["aqi"])
        valid_count = connection.execute(
            f"SELECT COUNT(*) FROM historical_aqi "
            f"WHERE {aqi_column} IS NOT NULL "
            f"AND TRIM({aqi_column}) <> ''"
        ).fetchone()[0]
        print(f"\nAQI values present: {valid_count:,}")

    print("=" * 64)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    missing_required = [path for path in REQUIRED_FILES if not path.is_file()]
    if missing_required:
        missing = "\n".join(str(path) for path in missing_required)
        raise FileNotFoundError(
            "Required input file(s) are missing:\n" + missing
        )

    print("Building AirPulse SQLite database...")
    print(f"Project folder: {BASE_DIR}")
    print(f"Database file: {DB_PATH}")
    print("CSV files are imported in batches; original CSVs are not modified.")

    connection = sqlite3.connect(DB_PATH)
    try:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        create_import_log(connection)

        total_imported = 0
        for source_path, table_name in IMPORTS:
            total_imported += import_csv(
                connection, source_path, table_name
            )

        station_count = build_stations_table(connection)
        create_indexes(connection)

        print(f"\nStation records created: {station_count:,}")
        print(f"Rows imported in this run: {total_imported:,}")
        print_database_summary(connection)

    finally:
        connection.close()

    print("\nDATABASE BUILD COMPLETED")
    print("Original CSV files were preserved.")
    print("Database path:", DB_PATH)


if __name__ == "__main__":
    main()
