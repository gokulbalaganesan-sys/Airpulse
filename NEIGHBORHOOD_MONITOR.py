"""AirPulse Streamlit page: historical neighbourhood monitor + 48-hour baseline.

Save as:
    Airpulse/pages/NEIGHBORHOOD_MONITOR.py

Run:
    python -m streamlit run APP.py

Historical AQI and hotspot inputs:
    data/historical_neighborhood_aqi.csv
    data/historical_neighborhood_hotspot_status.csv
    data/neighborhoods.csv

Optional Person 3 forecast inputs:
    data/neighborhood_forecasts.csv
    data/forecast_aqi.csv

Forecasts are explicitly presented as persistence baselines, not independent
ML predictions. Input freshness is checked against the oldest contributing
station age in data/neighborhood_estimates.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import pydeck as pdk
except ImportError:
    pdk = None


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

AQI_FILE = DATA_DIR / "historical_neighborhood_aqi.csv"
HOTSPOT_FILE = DATA_DIR / "historical_neighborhood_hotspot_status.csv"
NEIGHBORHOODS_FILE = DATA_DIR / "neighborhoods.csv"
ESTIMATES_FILE = DATA_DIR / "neighborhood_estimates.csv"

FORECAST_FILE = DATA_DIR / "neighborhood_forecasts.csv"
FORECAST_AQI_FILE = DATA_DIR / "forecast_aqi.csv"

st.set_page_config(
    page_title="AirPulse | Neighbourhood Monitor",
    page_icon="🌫️",
    layout="wide",
)


def load_csv(path: Path, label: str, required: bool = True) -> pd.DataFrame:
    if not path.is_file():
        if required:
            st.error(f"{label} not found: {path}")
            st.info(
                "Run `python -m modules.historical_neighborhood_aqi` "
                "and `python -m modules.historical_hotspot_report` first."
            )
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except Exception as exc:
        if required:
            st.error(f"Could not read {label}: {exc}")
        else:
            st.warning(f"Could not read optional {label}: {exc}")
        return pd.DataFrame()


def category_color(aqi: float) -> str:
    if aqi <= 50:
        return "#00b050"
    if aqi <= 100:
        return "#92d050"
    if aqi <= 200:
        return "#fff200"
    if aqi <= 300:
        return "#ff7c80"
    if aqi <= 400:
        return "#c00000"
    return "#7030a0"


def category_rgb(aqi: float) -> list[int]:
    if aqi <= 50:
        return [0, 176, 80, 220]
    if aqi <= 100:
        return [146, 208, 80, 220]
    if aqi <= 200:
        return [255, 242, 0, 220]
    if aqi <= 300:
        return [255, 124, 128, 220]
    if aqi <= 400:
        return [192, 0, 0, 220]
    return [112, 48, 160, 220]


def show_neighborhood_map(latest: pd.DataFrame) -> None:
    st.subheader("Neighbourhood AQI map")

    map_data = latest[
        ["zone_name", "latitude", "longitude", "aqi", "category"]
    ].copy()
    map_data["aqi"] = pd.to_numeric(map_data["aqi"], errors="coerce")
    map_data = map_data.dropna(subset=["latitude", "longitude", "aqi"])
    map_data["map_rgb"] = map_data["aqi"].apply(category_rgb)

    if map_data.empty:
        st.warning("No neighbourhood coordinates are available for the map.")
        return

    # Fit the full target-zone bounding box, not just the mean point.
    center_lat = float((map_data["latitude"].min() + map_data["latitude"].max()) / 2)
    center_lon = float((map_data["longitude"].min() + map_data["longitude"].max()) / 2)

    if pdk is None:
        st.warning(
            "PyDeck is not installed. Showing the neighbourhood points using "
            "Streamlit's basic map instead."
        )
        st.map(
            map_data.rename(columns={"latitude": "lat", "longitude": "lon"}),
            latitude="lat",
            longitude="lon",
            zoom=11.8,
            use_container_width=True,
        )
        return

    points_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_data,
        get_position="[longitude, latitude]",
        get_radius=190,
        get_fill_color="map_rgb",
        get_line_color=[255, 255, 255, 230],
        line_width_min_pixels=2,
        stroked=True,
        filled=True,
        pickable=True,
        auto_highlight=True,
    )
    labels_layer = pdk.Layer(
        "TextLayer",
        data=map_data,
        get_position="[longitude, latitude]",
        get_text="zone_name",
        get_size=15,
        get_color=[255, 255, 255, 255],
        get_alignment_baseline="'bottom'",
        get_pixel_offset=[0, -18],
        pickable=False,
    )
    view = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=11.8,
        min_zoom=11.5,
        max_zoom=16,
        pitch=0,
        bearing=0,
    )
    deck = pdk.Deck(
        layers=[points_layer, labels_layer],
        initial_view_state=view,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={
            "html": (
                "<b>{zone_name}</b><br/>"
                "AQI: {aqi}<br/>"
                "Category: {category}"
            ),
            "style": {
                "backgroundColor": "#222222",
                "color": "white",
            },
        },
    )
    st.pydeck_chart(deck, use_container_width=True, height=480)
    st.caption(
        "Map centred on the three target neighbourhoods. Marker colour represents "
        "the historical AQI category; select a marker for details."
    )


def get_forecast_input_quality() -> pd.DataFrame:
    """Use max oldest-contributor age for PM2.5/PM10, not just latest timestamp."""
    if not ESTIMATES_FILE.is_file():
        return pd.DataFrame(columns=["zone_id", "forecast_input_quality", "oldest_input_age_minutes"])

    estimates = load_csv(ESTIMATES_FILE, "Current IDW estimates", required=False)
    if estimates.empty:
        return pd.DataFrame(columns=["zone_id", "forecast_input_quality", "oldest_input_age_minutes"])

    estimates.columns = estimates.columns.astype(str).str.strip().str.lower()
    required = {"zone_id", "pollutant", "oldest_source_age_minutes"}
    if not required.issubset(estimates.columns):
        return pd.DataFrame(columns=["zone_id", "forecast_input_quality", "oldest_input_age_minutes"])

    estimates["zone_id"] = estimates["zone_id"].astype(str).str.strip()
    estimates["pollutant_clean"] = (
        estimates["pollutant"].astype(str).str.upper()
        .str.replace("₂", "2", regex=False)
        .str.replace("₃", "3", regex=False)
        .str.replace(" MASS", "", regex=False)
        .str.strip()
    )
    estimates["oldest_source_age_minutes"] = pd.to_numeric(
        estimates["oldest_source_age_minutes"], errors="coerce"
    )
    estimates = estimates[
        estimates["pollutant_clean"].isin(["PM2.5", "PM10"])
    ].copy()

    if estimates.empty:
        return pd.DataFrame(columns=["zone_id", "forecast_input_quality", "oldest_input_age_minutes"])

    quality = (
        estimates.groupby("zone_id", as_index=False)
        .agg(oldest_input_age_minutes=("oldest_source_age_minutes", "max"))
    )
    quality["forecast_input_quality"] = quality["oldest_input_age_minutes"].apply(
        lambda age: (
            "Fresh (all contributors ≤3h)" if pd.notna(age) and age <= 180
            else "Delayed (some contributors 3–6h)" if pd.notna(age) and age <= 360
            else "Stale / unknown"
        )
    )
    return quality


def show_forecast_panel(latest: pd.DataFrame) -> None:
    st.divider()
    st.subheader("48-hour pollutant forecast")
    st.caption(
        "Person 3's current implementation is a persistence baseline: it carries "
        "the latest PM2.5 and PM10 estimates forward. It is not an independently "
        "trained model predicting how pollution will change."
    )

    forecast = load_csv(
        FORECAST_FILE, "48-hour pollutant forecast", required=False
    )
    forecast_aqi = load_csv(
        FORECAST_AQI_FILE, "48-hour AQI baseline", required=False
    )

    if forecast.empty:
        st.info(
            "Forecast files are not available yet. From the AirPulse project root, "
            "run `python prediction.py` after refreshing the current IDW estimates."
        )
        return

    forecast.columns = forecast.columns.astype(str).str.strip().str.lower()
    required_forecast = {"location_id", "zone_name", "forecast_time"}
    missing = required_forecast - set(forecast.columns)
    if missing:
        st.warning(f"Forecast file is missing columns: {sorted(missing)}")
        return

    forecast["location_id"] = forecast["location_id"].astype(str).str.strip()
    forecast["forecast_time"] = pd.to_datetime(
        forecast["forecast_time"], utc=True, errors="coerce"
    )
    for column in ("pm25", "pm10"):
        if column in forecast.columns:
            forecast[column] = pd.to_numeric(forecast[column], errors="coerce")
    forecast = forecast.dropna(subset=["forecast_time"]).copy()

    freshness = get_forecast_input_quality()
    if not freshness.empty:
        forecast = forecast.merge(
            freshness,
            left_on="location_id",
            right_on="zone_id",
            how="left",
        )
    if "forecast_input_quality" not in forecast.columns:
        forecast["forecast_input_quality"] = "Unknown — source age not verifiable"

    quality_labels = sorted(
        forecast["forecast_input_quality"].dropna().astype(str).unique()
    )
    if any(label.startswith("Delayed") or label.startswith("Stale") for label in quality_labels):
        st.warning(
            "At least one PM2.5/PM10 forecast input uses delayed or unverified "
            "station data. Check the source-age label before interpreting this baseline."
        )

    zone_options = sorted(forecast["zone_name"].dropna().astype(str).unique())
    if not zone_options:
        st.warning("No forecast neighbourhoods were found.")
        return

    selected_zone = st.selectbox(
        "Forecast neighbourhood",
        zone_options,
        key="neighborhood_forecast_zone",
    )
    selected_id_rows = forecast[
        forecast["zone_name"].astype(str) == selected_zone
    ]
    if selected_id_rows.empty:
        st.warning("No forecast rows are available for this neighbourhood.")
        return

    zone_id = str(selected_id_rows.iloc[0]["location_id"])
    quality_row = freshness[freshness["zone_id"].astype(str) == zone_id] if not freshness.empty else pd.DataFrame()
    if not quality_row.empty:
        st.caption(
            "PM2.5/PM10 input quality: "
            + str(quality_row.iloc[0]["forecast_input_quality"])
            + (
                f" · oldest contributing input age: "
                f"{quality_row.iloc[0]['oldest_input_age_minutes']:.0f} minutes"
                if pd.notna(quality_row.iloc[0]["oldest_input_age_minutes"])
                else ""
            )
        )
    else:
        st.caption("PM2.5/PM10 input quality: Unknown — source age not verifiable")

    selected = selected_id_rows.sort_values("forecast_time").copy()
    chart_columns = [column for column in ("pm25", "pm10") if column in selected.columns]
    for column in chart_columns:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")

    if chart_columns:
        valid_chart_rows = selected.dropna(subset=chart_columns, how="all").copy()
        if valid_chart_rows.empty:
            st.warning(
                "The forecast CSV was found, but its PM2.5/PM10 columns contain "
                "no numeric forecast values. Check the forecast-generation output "
                "and the columns in data/neighborhood_forecasts.csv."
            )
            preview_columns = [
                column for column in
                ["forecast_time", "pm25", "pm10", "source", "input_data_age_minutes"]
                if column in selected.columns
            ]
            st.dataframe(
                selected[preview_columns].head(8),
                use_container_width=True,
                hide_index=True,
            )
        else:
            chart = valid_chart_rows.set_index("forecast_time")[chart_columns]
            chart = chart.rename(
                columns={"pm25": "PM2.5 (µg/m³)", "pm10": "PM10 (µg/m³)"}
            )
            st.line_chart(chart, height=300)
            st.dataframe(
                valid_chart_rows[
                    ["forecast_time"] + chart_columns
                ].head(8),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.warning("PM2.5/PM10 columns were not found in the forecast file.")
        st.dataframe(selected.head(8), use_container_width=True, hide_index=True)

    # Optional AQI baseline output from Person 3.
    if not forecast_aqi.empty:
        forecast_aqi.columns = forecast_aqi.columns.astype(str).str.strip().str.lower()
        if {"location_id", "forecast_time", "predicted_aqi"}.issubset(forecast_aqi.columns):
            forecast_aqi["location_id"] = forecast_aqi["location_id"].astype(str).str.strip()
            forecast_aqi["forecast_time"] = pd.to_datetime(
                forecast_aqi["forecast_time"], utc=True, errors="coerce"
            )
            forecast_aqi["predicted_aqi"] = pd.to_numeric(
                forecast_aqi["predicted_aqi"], errors="coerce"
            )
            zone_aqi = forecast_aqi[
                (forecast_aqi["location_id"] == zone_id)
                & forecast_aqi["forecast_time"].notna()
            ].sort_values("forecast_time")

            if not zone_aqi.empty:
                st.markdown("**AQI persistence baseline**")
                st.caption(
                    "This repeats the AQI computed from the latest available "
                    "pollutant estimates; it is not a future AQI model."
                )
                status_cols = [
                    column for column in
                    ["forecast_time", "predicted_aqi", "category", "prominent_pollutant", "status", "data_status"]
                    if column in zone_aqi.columns
                ]
                st.dataframe(
                    zone_aqi[status_cols].head(12),
                    use_container_width=True,
                    hide_index=True,
                )
                valid_aqi = zone_aqi.dropna(subset=["predicted_aqi"])
                if not valid_aqi.empty:
                    aqi_chart = valid_aqi.set_index("forecast_time")[["predicted_aqi"]]
                    st.line_chart(aqi_chart, height=220)
            else:
                st.info("No AQI baseline rows are available for this neighbourhood.")
        else:
            st.info("AQI baseline file does not contain the expected columns.")


def main() -> None:
    st.title("🌫️ AirPulse Neighbourhood Monitor")
    st.caption(
        "Historical hyperlocal AQI estimates, IDW-based neighbourhood mapping, "
        "hotspot indicators and a 48-hour persistence baseline."
    )
    st.warning(
        "Historical estimates only — these values are not live sensor readings "
        "or official public-health alerts."
    )

    aqi = load_csv(AQI_FILE, "Historical neighbourhood AQI file")
    hotspot = load_csv(HOTSPOT_FILE, "Historical hotspot status file")
    zones = load_csv(NEIGHBORHOODS_FILE, "Neighbourhood coordinate file")

    if aqi.empty or hotspot.empty or zones.empty:
        st.stop()

    aqi.columns = aqi.columns.astype(str).str.strip().str.lower()
    hotspot.columns = hotspot.columns.astype(str).str.strip().str.lower()
    zones.columns = zones.columns.astype(str).str.strip().str.lower()

    required_aqi = {"zone_id", "zone_name", "timestamp_utc", "aqi", "status"}
    required_zones = {"zone_id", "latitude", "longitude"}
    missing_aqi = required_aqi - set(aqi.columns)
    missing_zones = required_zones - set(zones.columns)
    if missing_aqi:
        st.error(f"AQI file is missing columns: {sorted(missing_aqi)}")
        st.stop()
    if missing_zones:
        st.error(f"Neighbourhood file is missing columns: {sorted(missing_zones)}")
        st.stop()

    aqi["zone_id"] = aqi["zone_id"].astype(str).str.strip()
    aqi["timestamp_utc"] = pd.to_datetime(
        aqi["timestamp_utc"], utc=True, errors="coerce"
    )
    aqi["aqi"] = pd.to_numeric(aqi["aqi"], errors="coerce")
    aqi["status_clean"] = aqi["status"].astype(str).str.strip().str.casefold()

    valid = aqi[
        aqi["timestamp_utc"].notna()
        & aqi["aqi"].notna()
        & aqi["status_clean"].eq("valid")
    ].copy()
    if valid.empty:
        st.error("No valid historical neighbourhood AQI rows were found.")
        st.stop()

    common_counts = valid.groupby("timestamp_utc")["zone_id"].nunique()
    common_times = common_counts[common_counts >= 3].index
    if len(common_times) == 0:
        st.error(
            "No timestamp contains valid AQI for all three neighbourhoods. "
            "Check the historical AQI output."
        )
        st.stop()

    latest_time = max(common_times)
    latest = (
        valid[valid["timestamp_utc"] == latest_time]
        .sort_values("zone_id")
        .drop_duplicates("zone_id", keep="last")
        .copy()
    )

    zones["zone_id"] = zones["zone_id"].astype(str).str.strip()
    zones["latitude"] = pd.to_numeric(zones["latitude"], errors="coerce")
    zones["longitude"] = pd.to_numeric(zones["longitude"], errors="coerce")
    latest = latest.merge(
        zones[["zone_id", "latitude", "longitude"]],
        on="zone_id",
        how="left",
        validate="one_to_one",
    ).dropna(subset=["latitude", "longitude"])

    if latest.empty:
        st.error("Could not match AQI zones to neighbourhood map coordinates.")
        st.stop()

    hotspot["zone_id"] = hotspot["zone_id"].astype(str).str.strip()
    if "timestamp_utc" in hotspot.columns:
        hotspot["timestamp_utc"] = pd.to_datetime(
            hotspot["timestamp_utc"], utc=True, errors="coerce"
        )
        hotspot = hotspot[hotspot["timestamp_utc"] == latest_time].copy()

    if not hotspot.empty and {"zone_id", "hotspot"}.issubset(hotspot.columns):
        hotspot = hotspot.drop_duplicates("zone_id", keep="last")
        keep = [
            column for column in
            ["zone_id", "hotspot", "hotspot_reason", "previous_aqi_6h", "change_6h"]
            if column in hotspot.columns
        ]
        latest = latest.merge(hotspot[keep], on="zone_id", how="left")
    else:
        latest["hotspot"] = False
        latest["hotspot_reason"] = "No matching hotspot report"
        latest["previous_aqi_6h"] = pd.NA
        latest["change_6h"] = pd.NA

    latest["hotspot"] = latest["hotspot"].fillna(False).astype(bool)
    local_time = latest_time.tz_convert("Asia/Kolkata")

    st.subheader("Latest common historical snapshot")
    st.caption(
        f"All three zones shown at {local_time:%d %b %Y, %I:%M %p} IST "
        f"({latest_time:%H:%M UTC})."
    )

    columns = st.columns(len(latest))
    for column, row in zip(columns, latest.itertuples(index=False)):
        with column:
            st.metric(
                str(row.zone_name),
                f"{row.aqi:.0f}",
                delta=(
                    f"{row.change_6h:+.0f} in 6h"
                    if pd.notna(row.change_6h)
                    else None
                ),
                delta_color="inverse",
            )
            st.caption(
                f"{getattr(row, 'category', 'Category unavailable')} · "
                f"Dominant: {getattr(row, 'dominant_pollutant', 'Unknown')}"
            )
            if row.hotspot:
                st.error("Hotspot threshold met")
            else:
                st.success("No hotspot threshold met")

    st.divider()
    left, right = st.columns([1.25, 1])
    with left:
        show_neighborhood_map(latest)
    with right:
        st.subheader("Hotspot summary")
        st.metric("Hotspots at this snapshot", int(latest["hotspot"].sum()))
        display_columns = [
            "zone_name", "aqi", "category", "dominant_pollutant",
            "previous_aqi_6h", "change_6h", "hotspot_reason",
        ]
        display = latest[[column for column in display_columns if column in latest.columns]].copy()
        display = display.rename(columns={
            "zone_name": "Neighbourhood",
            "aqi": "AQI",
            "category": "Category",
            "dominant_pollutant": "Dominant pollutant",
            "previous_aqi_6h": "AQI 6h earlier",
            "change_6h": "Change in 6h",
            "hotspot_reason": "Hotspot assessment",
        })
        st.dataframe(display, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Historical AQI trend")
    trend_zones = sorted(valid["zone_name"].dropna().astype(str).unique())
    selected_zone = st.selectbox("Choose neighbourhood", trend_zones, key="historical_trend_zone")
    trend = valid[valid["zone_name"].astype(str) == selected_zone].copy()
    trend = trend.sort_values("timestamp_utc")
    trend = trend[["timestamp_utc", "aqi"]].drop_duplicates("timestamp_utc", keep="last")
    trend = trend.set_index("timestamp_utc")
    st.line_chart(trend, y="aqi", height=300)
    st.caption("Historical AQI estimates; missing timestamps are not interpolated.")

    show_forecast_panel(latest)

    st.divider()
    with st.expander("Data and methodology"):
        st.write(
            "- Spatial estimates use inverse-distance weighting (IDW), power 1.0 "
            "and a 25 km station radius.\n"
            "- AQI uses the project's six supported pollutants and rolling "
            "averaging/data-coverage rules.\n"
            "- Hotspots are flagged at AQI ≥ 200 or an AQI increase ≥ 50 over "
            "the six-hour comparison.\n"
            "- The 48-hour forecast currently uses a persistence baseline; it "
            "does not represent an independently trained future prediction.\n"
            "- Historical estimates and baseline forecasts must not be described "
            "as live measurements or regulatory alerts."
        )

    st.download_button(
        "Download latest neighbourhood status",
        data=latest.to_csv(index=False).encode("utf-8-sig"),
        file_name="airpulse_latest_neighbourhood_status.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
