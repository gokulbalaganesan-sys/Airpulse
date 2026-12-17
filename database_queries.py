"""
AirPulse database query utilities.

Save as:
    Airpulse/modules/database_queries.py

Run a read-only database check:
    python -m modules.database_queries

This module reads the SQLite database created by modules.database.
It does not modify database tables or source CSV files.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "data" / "airpulse.db"

EXPECTED_TABLES = (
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
    "database_import_log",
)


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Open the database in read-only mode and always close it afterwards."""
    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"AirPulse database not found: {DB_PATH}\n"
            "Run: python -m modules.database"
        )

    # mode=ro prevents this query module from changing the database.
    uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        yield connection
    finally:
        connection.close()


def _table_exists(connection: sqlite3.Connection, table: str) -> bool:
    row = connection.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = ?
        """,
        (table,),
    ).fetchone()
    return row is not None


def _require_table(connection: sqlite3.Connection, table: str) -> None:
    if not _table_exists(connection, table):
        raise RuntimeError(
            f"Required table '{table}' is missing. "
            "Run the database builder first: python -m modules.database"
        )


def _dict_rows(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
    return [dict(row) for row in cursor.fetchall()]


def get_database_overview() -> dict[str, Any]:
    """Return database integrity and row counts for known AirPulse tables."""
    with get_connection() as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        table_counts: dict[str, int | None] = {}

        for table in EXPECTED_TABLES:
            if _table_exists(connection, table):
                count = connection.execute(
                    f'SELECT COUNT(*) FROM "{table}"'
                ).fetchone()[0]
                table_counts[table] = int(count)
            else:
                table_counts[table] = None

        return {
            "database_path": str(DB_PATH),
            "database_size_bytes": DB_PATH.stat().st_size,
            "integrity": integrity,
            "table_counts": table_counts,
        }


def get_stations() -> list[dict[str, Any]]:
    """Return the station IDs, names and coordinates."""
    with get_connection() as connection:
        _require_table(connection, "stations")
        cursor = connection.execute(
            """
            SELECT
                station_id,
                station_name,
                CAST(latitude AS REAL) AS latitude,
                CAST(longitude AS REAL) AS longitude
            FROM stations
            ORDER BY station_name, station_id
            """
        )
        return _dict_rows(cursor)


def get_neighborhoods() -> list[dict[str, Any]]:
    """Return the project's neighbourhood zones."""
    with get_connection() as connection:
        _require_table(connection, "neighborhoods")
        cursor = connection.execute(
            """
            SELECT
                zone_id,
                zone_name,
                CAST(latitude AS REAL) AS latitude,
                CAST(longitude AS REAL) AS longitude
            FROM neighborhoods
            ORDER BY zone_id
            """
        )
        return _dict_rows(cursor)


def get_latest_station_aqi(valid_only: bool = True) -> list[dict[str, Any]]:
    """
    Return the latest available AQI row per station.
    By default, use only rows with a numeric AQI and status='Valid'.
    """
    with get_connection() as connection:
        _require_table(connection, "historical_aqi")

        valid_clause = ""
        if valid_only:
            valid_clause = """
                AND aqi IS NOT NULL
                AND TRIM(aqi) <> ''
                AND LOWER(TRIM(status)) = 'valid'
            """

        sql = f"""
            WITH ranked AS (
                SELECT
                    station_id,
                    station_name,
                    timestamp_utc,
                    aqi,
                    category,
                    dominant_pollutant,
                    status,
                    ROW_NUMBER() OVER (
                        PARTITION BY station_id
                        ORDER BY timestamp_utc DESC
                    ) AS row_number
                FROM historical_aqi
                WHERE 1 = 1
                {valid_clause}
            )
            SELECT
                station_id,
                station_name,
                timestamp_utc,
                CAST(aqi AS REAL) AS aqi,
                category,
                dominant_pollutant,
                status
            FROM ranked
            WHERE row_number = 1
            ORDER BY station_name, station_id
        """
        return _dict_rows(connection.execute(sql))


def get_station_aqi_history(
    station_id: str,
    start_utc: str | None = None,
    end_utc: str | None = None,
    limit: int = 500,
    valid_only: bool = True,
) -> list[dict[str, Any]]:
    """
    Return a station's AQI history.

    Dates should be UTC ISO strings, for example:
        2026-01-01T00:00:00+00:00
    """
    if not station_id or not str(station_id).strip():
        raise ValueError("station_id must not be empty.")
    if limit < 1 or limit > 100_000:
        raise ValueError("limit must be between 1 and 100000.")

    conditions = ["station_id = ?"]
    parameters: list[Any] = [str(station_id)]

    if start_utc:
        conditions.append("timestamp_utc >= ?")
        parameters.append(start_utc)
    if end_utc:
        conditions.append("timestamp_utc <= ?")
        parameters.append(end_utc)
    if valid_only:
        conditions.extend(
            ["aqi IS NOT NULL", "TRIM(aqi) <> ''", "LOWER(TRIM(status)) = 'valid'"]
        )

    parameters.append(int(limit))
    sql = f"""
        SELECT
            station_id,
            station_name,
            timestamp_utc,
            CAST(aqi AS REAL) AS aqi,
            category,
            dominant_pollutant,
            status,
            valid_pollutant_count
        FROM historical_aqi
        WHERE {' AND '.join(conditions)}
        ORDER BY timestamp_utc DESC
        LIMIT ?
    """

    with get_connection() as connection:
        _require_table(connection, "historical_aqi")
        return _dict_rows(connection.execute(sql, parameters))


def get_pollutant_history(
    station_id: str,
    pollutant: str,
    start_utc: str | None = None,
    end_utc: str | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """
    Return rolling concentration and sub-index history for one station
    and pollutant (e.g. PM2.5, PM10, NO2, SO2, CO or O3).
    """
    if not station_id or not str(station_id).strip():
        raise ValueError("station_id must not be empty.")
    if not pollutant or not str(pollutant).strip():
        raise ValueError("pollutant must not be empty.")
    if limit < 1 or limit > 100_000:
        raise ValueError("limit must be between 1 and 100000.")

    conditions = ["station_id = ?", "UPPER(pollutant) = UPPER(?)"]
    parameters: list[Any] = [str(station_id), str(pollutant)]

    if start_utc:
        conditions.append("timestamp_utc >= ?")
        parameters.append(start_utc)
    if end_utc:
        conditions.append("timestamp_utc <= ?")
        parameters.append(end_utc)

    parameters.append(int(limit))
    sql = f"""
        SELECT
            station_id,
            station_name,
            timestamp_utc,
            pollutant,
            CAST(rolling_mean AS REAL) AS rolling_mean,
            aqi_unit,
            CAST(window_hours AS INTEGER) AS window_hours,
            CAST(valid_hours_24h AS INTEGER) AS valid_hours_24h,
            CAST(valid_hours_window AS INTEGER) AS valid_hours_window,
            CAST(sub_index AS REAL) AS sub_index,
            sub_index_status
        FROM pollutant_subindices
        WHERE {' AND '.join(conditions)}
        ORDER BY timestamp_utc DESC
        LIMIT ?
    """

    with get_connection() as connection:
        _require_table(connection, "pollutant_subindices")
        return _dict_rows(connection.execute(sql, parameters))


def get_aqi_category_counts() -> list[dict[str, Any]]:
    """Count valid AQI records by CPCB-style category."""
    with get_connection() as connection:
        _require_table(connection, "historical_aqi")
        cursor = connection.execute(
            """
            SELECT
                category,
                COUNT(*) AS record_count
            FROM historical_aqi
            WHERE aqi IS NOT NULL
              AND TRIM(aqi) <> ''
              AND LOWER(TRIM(status)) = 'valid'
            GROUP BY category
            ORDER BY record_count DESC
            """
        )
        return _dict_rows(cursor)


def main() -> None:
    print("AIRPULSE DATABASE QUERY CHECK")
    print("=" * 60)

    overview = get_database_overview()
    print("Database:", overview["database_path"])
    print(f"Size: {overview['database_size_bytes']:,} bytes")
    print("Integrity:", overview["integrity"])

    print("\nTABLE COUNTS")
    for table, count in overview["table_counts"].items():
        if count is None:
            print(f"{table:42s} MISSING")
        else:
            print(f"{table:42s} {count:>12,}")

    if overview["integrity"].lower() != "ok":
        raise RuntimeError(
            "SQLite integrity check did not return 'ok'. "
            "Stop and make a backup before further database work."
        )

    print("\nSTATIONS")
    stations = get_stations()
    for station in stations[:10]:
        print(
            station["station_id"],
            station["station_name"],
            station["latitude"],
            station["longitude"],
        )
    print(f"Stations found: {len(stations)}")

    print("\nNEIGHBOURHOODS")
    for zone in get_neighborhoods():
        print(zone)

    print("\nLATEST VALID AQI BY STATION")
    latest = get_latest_station_aqi(valid_only=True)
    for row in latest[:10]:
        print(
            row["station_id"],
            row["station_name"],
            row["timestamp_utc"],
            row["aqi"],
            row["category"],
            row["dominant_pollutant"],
        )
    print(f"Stations with valid AQI: {len(latest)}")

    print("\nVALID AQI CATEGORY COUNTS")
    for row in get_aqi_category_counts():
        print(row["category"], row["record_count"])

    print("\nQUERY CHECK COMPLETED (READ-ONLY)")


if __name__ == "__main__":
    main()
