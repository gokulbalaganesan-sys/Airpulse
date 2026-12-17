"""
AirPulse Historical Insights page.

Save as:
    Airpulse/pages/HISTORICAL_INSIGHTS.py

Run the main app:
    python -m streamlit run APP.py

This page reads from data/airpulse.db in read-only mode.
It does not modify database tables or CSV files.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "data" / "airpulse.db"

AQI_TABLE = "historical_aqi"
SUBINDEX_TABLE = "pollutant_subindices"


st.set_page_config(
    page_title="AirPulse | Historical Insights",
    page_icon="🌫️",
    layout="wide",
)


def quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def get_connection() -> sqlite3.Connection:
    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. "
            "Run `python -m modules.database` first."
        )

    uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


def get_columns(connection: sqlite3.Connection, table: str) -> list[str]:
    rows = connection.execute(
        f"PRAGMA table_info({quote_identifier(table)})"
    ).fetchall()
    return [str(row["name"]) for row in rows]


def find_column(columns: list[str], candidates: list[str]) -> Optional[str]:
    by_lower = {column.casefold(): column for column in columns}
    for candidate in candidates:
        if candidate.casefold() in by_lower:
            return by_lower[candidate.casefold()]
    return None


def read_table(connection: sqlite3.Connection, table: str) -> pd.DataFrame:
    return pd.read_sql_query(
        f"SELECT * FROM {quote_identifier(table)}",
        connection,
    )


def first_existing(*values: Optional[str]) -> Optional[str]:
    for value in values:
        if value:
            return value
    return None


def format_age(timestamp: pd.Timestamp) -> str:
    now = pd.Timestamp.now(tz="UTC")
    age = now - timestamp
    seconds = max(0, int(age.total_seconds()))
    if seconds < 3600:
        return f"{seconds // 60} minutes ago"
    if seconds < 86400:
        return f"{seconds // 3600} hours ago"
    return f"{seconds // 86400} days ago"


def as_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def show_table_schema_error(table: str, columns: list[str]) -> None:
    st.error(
        f"The `{table}` table does not contain the columns needed by this page."
    )
    st.write("Columns found in the database:")
    st.code(", ".join(columns) if columns else "(no columns)")
    st.info(
        "Send these column names to ChatGPT so the page can be matched "
        "to your actual database schema."
    )


def main() -> None:
    st.title("🌫️ AirPulse Historical Insights")
    st.caption(
        "Historical station-level air quality and pollutant trends "
        "from the AirPulse SQLite database."
    )

    if not DB_PATH.is_file():
        st.error(f"Database file not found: {DB_PATH}")
        st.code("python -m modules.database")
        st.stop()

    try:
        connection = get_connection()
    except Exception as exc:
        st.error(f"Could not open the AirPulse database: {exc}")
        st.stop()

    try:
        # Database integrity was verified separately using SQLite.
        # Avoid a full 542 MB integrity scan on every Streamlit rerun.
        st.caption("Connected to the verified AirPulse SQLite database.")

        aqi_columns = get_columns(connection, AQI_TABLE)
        sub_columns = get_columns(connection, SUBINDEX_TABLE)

        if not aqi_columns:
            st.error(f"Table `{AQI_TABLE}` is missing or empty.")
            st.stop()
        if not sub_columns:
            st.error(f"Table `{SUBINDEX_TABLE}` is missing or empty.")
            st.stop()

        # Resolve the AQI table schema flexibly.
        aqi_station = find_column(
            aqi_columns, ["station_id", "location_id", "station"]
        )
        aqi_time = find_column(
            aqi_columns,
            ["timestamp_utc", "timestamp", "datetime_utc", "time"],
        )
        aqi_value = find_column(aqi_columns, ["aqi", "overall_aqi", "value"])
        aqi_category = find_column(aqi_columns, ["category", "aqi_category"])
        aqi_dominant = find_column(
            aqi_columns,
            ["dominant_pollutant", "prominent_pollutant", "main_pollutant"],
        )
        aqi_status = find_column(aqi_columns, ["status", "aqi_status"])
        aqi_station_name = find_column(
            aqi_columns, ["station_name", "name"]
        )

        required = {
            "station ID": aqi_station,
            "timestamp": aqi_time,
            "AQI value": aqi_value,
        }
        missing = [label for label, column in required.items() if not column]
        if missing:
            show_table_schema_error(AQI_TABLE, aqi_columns)
            st.error("Missing required fields: " + ", ".join(missing))
            st.stop()

        # Read AQI records; 162,799 rows is manageable for this page.
        aqi = read_table(connection, AQI_TABLE)
        aqi["station_id"] = aqi[aqi_station].astype("string").str.strip()
        aqi["timestamp_utc"] = as_utc(aqi[aqi_time])
        aqi["aqi"] = pd.to_numeric(aqi[aqi_value], errors="coerce")

        if aqi_category:
            aqi["category"] = aqi[aqi_category].astype("string")
        else:
            aqi["category"] = pd.NA

        if aqi_dominant:
            aqi["dominant_pollutant"] = aqi[aqi_dominant].astype("string")
        else:
            aqi["dominant_pollutant"] = pd.NA

        if aqi_status:
            aqi["status_clean"] = (
                aqi[aqi_status].astype("string").str.strip().str.casefold()
            )
        else:
            aqi["status_clean"] = "valid"

        if aqi_station_name:
            aqi["station_name"] = aqi[aqi_station_name].astype("string")
        else:
            aqi["station_name"] = aqi["station_id"]

        aqi = aqi.dropna(subset=["station_id", "timestamp_utc", "aqi"]).copy()
        aqi = aqi[aqi["aqi"].between(0, 500)].copy()
        aqi = aqi[aqi["status_clean"].isin(["valid", "ok", "complete"])].copy()

        if aqi.empty:
            st.warning("No valid AQI rows were found in the database.")
            st.stop()

        # Latest AQI row per station.
        latest_by_station = (
            aqi.sort_values("timestamp_utc")
            .groupby("station_id", as_index=False)
            .tail(1)
            .sort_values("station_name")
        )

        st.subheader("Station overview")
        metric1, metric2, metric3, metric4 = st.columns(4)
        metric1.metric("Stations with valid AQI", f"{latest_by_station['station_id'].nunique():,}")
        metric2.metric("Valid AQI records", f"{len(aqi):,}")
        metric3.metric("Average AQI (valid records)", f"{aqi['aqi'].mean():.1f}")
        metric4.metric("Highest AQI in history", f"{aqi['aqi'].max():.0f}")

        newest_timestamp = aqi["timestamp_utc"].max()
        st.caption(
            "Most recent valid AQI timestamp in database: "
            f"{newest_timestamp.strftime('%d %b %Y, %H:%M UTC')} "
            f"({format_age(newest_timestamp)}). This is the latest stored "
            "historical record, not necessarily a live reading."
        )

        st.markdown("### Latest available AQI by station")
        latest_display = latest_by_station[
            [
                "station_id",
                "station_name",
                "timestamp_utc",
                "aqi",
                "category",
                "dominant_pollutant",
            ]
        ].copy()
        latest_display["timestamp_utc"] = latest_display[
            "timestamp_utc"
        ].dt.strftime("%Y-%m-%d %H:%M UTC")
        latest_display["aqi"] = latest_display["aqi"].round(0).astype("Int64")
        st.dataframe(latest_display, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Explore historical AQI")

        station_options = (
            aqi[["station_id", "station_name"]]
            .drop_duplicates()
            .sort_values("station_name")
        )
        station_labels = {
            f"{row.station_name} ({row.station_id})": row.station_id
            for row in station_options.itertuples(index=False)
        }
        selected_label = st.selectbox(
            "Select monitoring station",
            list(station_labels.keys()),
        )
        selected_station = station_labels[selected_label]

        station_aqi = aqi[aqi["station_id"] == selected_station].copy()
        min_date = station_aqi["timestamp_utc"].min().date()
        max_date = station_aqi["timestamp_utc"].max().date()

        date_selection = st.date_input(
            "Select date range (UTC)",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        if isinstance(date_selection, (tuple, list)) and len(date_selection) == 2:
            start_date, end_date = date_selection
        else:
            start_date = end_date = date_selection

        start_ts = pd.Timestamp(start_date, tz="UTC")
        end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)

        selected_aqi = station_aqi[
            station_aqi["timestamp_utc"].ge(start_ts)
            & station_aqi["timestamp_utc"].lt(end_ts)
        ].sort_values("timestamp_utc")

        if selected_aqi.empty:
            st.warning("No valid AQI records for this station and date range.")
        else:
            latest_selected = selected_aqi.iloc[-1]
            m1, m2, m3 = st.columns(3)
            m1.metric("Latest AQI in range", f"{latest_selected['aqi']:.0f}")
            m2.metric("Category", str(latest_selected["category"] or "Not available"))
            m3.metric(
                "Dominant pollutant",
                str(latest_selected["dominant_pollutant"] or "Not available"),
            )

            chart_data = selected_aqi[
                ["timestamp_utc", "aqi"]
            ].set_index("timestamp_utc")
            st.line_chart(chart_data, y="aqi", use_container_width=True)
            st.caption(
                f"{len(selected_aqi):,} valid AQI records for "
                f"{selected_label} in the selected period."
            )

            with st.expander("View AQI records"):
                detail = selected_aqi[
                    [
                        "timestamp_utc",
                        "aqi",
                        "category",
                        "dominant_pollutant",
                    ]
                ].copy()
                detail["timestamp_utc"] = detail["timestamp_utc"].dt.strftime(
                    "%Y-%m-%d %H:%M UTC"
                )
                st.dataframe(detail, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("AQI category distribution")
        category_counts = (
            aqi["category"]
            .fillna("Uncategorized")
            .value_counts()
            .rename_axis("Category")
            .to_frame("Records")
        )
        st.bar_chart(category_counts, y="Records", use_container_width=True)

        st.divider()
        st.subheader("Pollutant concentration and sub-index trends")

        sub_station = find_column(
            sub_columns, ["station_id", "location_id", "station"]
        )
        sub_time = find_column(
            sub_columns,
            ["timestamp_utc", "timestamp", "datetime_utc", "time"],
        )
        sub_pollutant = find_column(
            sub_columns, ["pollutant", "parameter", "parameter_name"]
        )
        sub_mean = find_column(
            sub_columns,
            ["rolling_mean", "mean_concentration", "concentration", "mean_value"],
        )
        sub_index = find_column(
            sub_columns, ["sub_index", "subindex", "aqi_sub_index"]
        )
        sub_unit = find_column(sub_columns, ["aqi_unit", "unit", "units"])
        sub_status = find_column(
            sub_columns, ["sub_index_status", "status", "data_status"]
        )

        sub_required = {
            "station ID": sub_station,
            "timestamp": sub_time,
            "pollutant": sub_pollutant,
        }
        sub_missing = [
            label for label, column in sub_required.items() if not column
        ]

        if sub_missing:
            st.warning(
                "Could not identify the required pollutant sub-index columns: "
                + ", ".join(sub_missing)
            )
            st.caption("Columns available: " + ", ".join(sub_columns))
        else:
            pollutant_values = pd.read_sql_query(
                f"""
                SELECT DISTINCT {quote_identifier(sub_pollutant)} AS pollutant
                FROM {quote_identifier(SUBINDEX_TABLE)}
                WHERE {quote_identifier(sub_pollutant)} IS NOT NULL
                ORDER BY pollutant
                """,
                connection,
            )["pollutant"].dropna().astype(str).tolist()

            pollutant = st.selectbox(
                "Select pollutant",
                pollutant_values,
            )

            # Filter in SQLite to avoid loading the entire 763k-row table.
            # Filter by station and pollutant in SQLite. Apply dates after
            # parsing timestamps in pandas so both "T" and space-separated
            # CSV timestamp formats are handled consistently.
            where_parts = [
                f"{quote_identifier(sub_station)} = ?",
                f"{quote_identifier(sub_pollutant)} = ?",
            ]
            query_params: list[object] = [str(selected_station), pollutant]

            fields = [
                f"{quote_identifier(sub_station)} AS station_id",
                f"{quote_identifier(sub_time)} AS timestamp_utc",
                f"{quote_identifier(sub_pollutant)} AS pollutant",
            ]
            if sub_mean:
                fields.append(
                    f"CAST({quote_identifier(sub_mean)} AS REAL) AS rolling_mean"
                )
            if sub_index:
                fields.append(
                    f"CAST({quote_identifier(sub_index)} AS REAL) AS sub_index"
                )
            if sub_unit:
                fields.append(
                    f"{quote_identifier(sub_unit)} AS unit"
                )
            if sub_status:
                fields.append(
                    f"{quote_identifier(sub_status)} AS sub_index_status"
                )

            sub_sql = (
                f"SELECT {', '.join(fields)} "
                f"FROM {quote_identifier(SUBINDEX_TABLE)} "
                f"WHERE {' AND '.join(where_parts)} "
                f"ORDER BY {quote_identifier(sub_time)}"
            )
            pollutant_df = pd.read_sql_query(
                sub_sql, connection, params=query_params
            )

            if pollutant_df.empty:
                st.info(
                    "No pollutant records found for this station, pollutant "
                    "and date range. Try another pollutant or station."
                )
            else:
                pollutant_df["timestamp_utc"] = as_utc(
                    pollutant_df["timestamp_utc"]
                )
                pollutant_df = pollutant_df.dropna(
                    subset=["timestamp_utc"]
                )
                pollutant_df = pollutant_df[
                    pollutant_df["timestamp_utc"].ge(start_ts)
                    & pollutant_df["timestamp_utc"].lt(end_ts)
                ].copy()

                if pollutant_df.empty:
                    st.info(
                        "No pollutant records fall inside the selected date range."
                    )
                    st.stop()

                if "rolling_mean" in pollutant_df.columns:
                    pollutant_df["rolling_mean"] = pd.to_numeric(
                        pollutant_df["rolling_mean"], errors="coerce"
                    )
                if "sub_index" in pollutant_df.columns:
                    pollutant_df["sub_index"] = pd.to_numeric(
                        pollutant_df["sub_index"], errors="coerce"
                    )

                chart_columns = []
                if "rolling_mean" in pollutant_df.columns:
                    chart_columns.append("rolling_mean")
                if "sub_index" in pollutant_df.columns:
                    chart_columns.append("sub_index")

                if chart_columns:
                    st.line_chart(
                        pollutant_df.set_index("timestamp_utc")[chart_columns],
                        use_container_width=True,
                    )
                else:
                    st.warning(
                        "The pollutant table has no recognized rolling-mean "
                        "or sub-index column."
                    )

                with st.expander("View pollutant records"):
                    st.dataframe(
                        pollutant_df,
                        use_container_width=True,
                        hide_index=True,
                    )

        st.caption(
            "Data source: AirPulse SQLite database populated from OpenAQ "
            "historical observations. AQI values are project-calculated "
            "CPCB-style values, not official CPCB station bulletins."
        )

    except Exception as exc:
        st.error(f"Historical Insights could not be loaded: {exc}")
        st.info(
            "If this is a column mismatch, send the error and the relevant "
            "table column names so the page can be adapted."
        )
    finally:
        connection.close()


if __name__ == "__main__":
    main()
