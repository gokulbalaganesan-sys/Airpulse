
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

# ----------------------------------
# PROJECT PATH
# ----------------------------------

ROOT = Path(__file__).resolve().parents[1]

FORECAST_PATH = (
    ROOT / "data" / "neighborhood_forecasts.csv"
)

# ----------------------------------
# PAGE TITLE
# ----------------------------------

st.title("🌍 AirPulse - Neighbourhood Forecast")

st.write(
    "Explore 48-hour pollution concentration forecasts "
    "for individual neighbourhoods."
)

st.divider()

# ----------------------------------
# LOAD FORECAST DATA
# ----------------------------------

if not FORECAST_PATH.exists():

    st.error("Neighbourhood forecast file not found.")
    st.stop()

try:

    df = pd.read_csv(FORECAST_PATH)

except Exception as error:

    st.error(f"Unable to load forecasts: {error}")
    st.stop()


required = [
    "location_id",
    "zone_name",
    "forecast_time",
    "pm25",
    "pm10",
    "source"
]

missing = [
    column for column in required
    if column not in df.columns
]

if missing:

    st.error(f"Missing columns: {missing}")
    st.stop()

if df.empty:

    st.warning("No forecast data available.")
    st.stop()

df["forecast_time"] = pd.to_datetime(
    df["forecast_time"],
    utc=True,
    errors="coerce"
)

df["pm25"] = pd.to_numeric(
    df["pm25"], errors="coerce"
)

df["pm10"] = pd.to_numeric(
    df["pm10"], errors="coerce"
)

df = df.dropna(
    subset=["forecast_time", "location_id"]
)

# ----------------------------------
# SELECT NEIGHBOURHOOD
# ----------------------------------

zones = (
    df[["location_id", "zone_name"]]
    .drop_duplicates()
    .sort_values("zone_name")
)

zone_options = {
    f"{row.zone_name} ({row.location_id})": row.location_id
    for row in zones.itertuples(index=False)
}

selected_zone = st.selectbox(
    "Select neighbourhood",
    list(zone_options.keys())
)

location_id = zone_options[selected_zone]

zone_data = df[
    df["location_id"].astype(str) == str(location_id)
].copy()

zone_data = zone_data.sort_values("forecast_time")

if zone_data.empty:

    st.warning("No forecast records for this neighbourhood.")
    st.stop()

# ----------------------------------
# FORECAST INFORMATION
# ----------------------------------

st.subheader(f"Forecast for {selected_zone}")

st.info(
    "Source: IDW neighbourhood estimate + "
    "persistence baseline. Values are repeated "
    "from the latest available zone estimates."
)

# ----------------------------------
# POLLUTION METRICS
# ----------------------------------

first = zone_data.iloc[0]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Starting PM2.5",
    f"{first['pm25']:.2f} µg/m³"
    if pd.notna(first["pm25"]) else "Unavailable"
)

col2.metric(
    "Starting PM10",
    f"{first['pm10']:.2f} µg/m³"
    if pd.notna(first["pm10"]) else "Unavailable"
)

col3.metric(
    "Forecast duration",
    f"{len(zone_data)} hours"
)

st.divider()

# ----------------------------------
# CONVERT TIME TO IST
# ----------------------------------

zone_data["forecast_time_ist"] = (
    zone_data["forecast_time"]
    .dt.tz_convert("Asia/Kolkata")
)

# ----------------------------------
# DISPLAY FORECAST GRAPH
# ----------------------------------

st.subheader("48-Hour Pollution Forecast")

plot_data = zone_data.melt(
    id_vars=["forecast_time_ist"],
    value_vars=["pm25", "pm10"],
    var_name="Pollutant",
    value_name="Concentration"
)

plot_data["Pollutant"] = (
    plot_data["Pollutant"].str.upper()
)

fig = px.line(
    plot_data,
    x="forecast_time_ist",
    y="Concentration",
    color="Pollutant",
    markers=True,
    title="Hourly PM2.5 and PM10 Predictions"
)

fig.update_layout(
    xaxis_title="Time (IST)",
    yaxis_title="Concentration (µg/m³)",
    legend_title="Pollutants"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ----------------------------------
# HOURLY FORECAST TABLE
# ----------------------------------

st.subheader("Hourly Forecast Details")

display_df = zone_data[
    [
        "forecast_time_ist",
        "pm25",
        "pm10",
        "source"
    ]
].copy()

display_df = display_df.rename(
    columns={
        "forecast_time_ist": "Forecast time (IST)",
        "pm25": "PM2.5 (µg/m³)",
        "pm10": "PM10 (µg/m³)",
        "source": "Forecast source"
    }
)

display_df["Forecast time (IST)"] = (
    display_df["Forecast time (IST)"].astype(str)
)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)

# ----------------------------------
# DOWNLOAD FORECAST
# ----------------------------------

st.download_button(
    "Download neighbourhood forecast",
    data=zone_data.to_csv(index=False),
    file_name=f"{location_id}_forecast.csv",
    mime="text/csv"
)

st.success(
    f"Successfully loaded {len(zone_data)} hourly "
    f"forecasts for {selected_zone}."
)
