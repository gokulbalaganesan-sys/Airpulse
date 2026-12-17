
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Locate main project folder
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alert_system import generate_alerts

# --------------------------------
# PAGE TITLE
# --------------------------------

st.title("🚨 AirPulse - Early Warning Centre")

st.write(
    "Monitor predicted air pollution risks "
    "and receive neighbourhood-specific warnings."
)

st.divider()

# --------------------------------
# LOAD FORECAST AQI DATA
# --------------------------------

FORECAST_PATH = ROOT / "data" / "forecast_aqi.csv"

if not FORECAST_PATH.exists():

    st.warning("Forecast AQI data is not connected yet.")

    st.info(
        "Your alert dashboard is ready. "
        "It needs forecast AQI data generated from "
        "the prediction module and Person 1's AQI function."
    )

    st.subheader("What this dashboard will provide")

    col1, col2, col3 = st.columns(3)

    col1.metric("Warning Types", "3")

    col2.metric("Forecast Duration", "48 Hours")

    col3.metric("Monitoring", "Neighbourhood-wise")

    st.divider()

    st.subheader("Warning categories")

    st.error("Poor or severe air quality expected")

    st.warning("Air quality deterioration expected")

    st.info("Rapid increase in pollution detected")

    st.caption(
        "These are warning rule descriptions, "
        "not actual active pollution alerts."
    )

    st.stop()


# --------------------------------
# READ FORECAST DATA
# --------------------------------

try:

    forecast = pd.read_csv(FORECAST_PATH)

except Exception as error:

    st.error(f"Unable to read forecast data: {error}")
    st.stop()


required_columns = [
    "forecast_time",
    "location_id",
    "predicted_aqi"
]

missing = [
    column for column in required_columns
    if column not in forecast.columns
]

if missing:

    st.error(
        f"Missing required columns: {missing}"
    )

    st.stop()


if forecast.empty:

    st.warning("No forecast records available.")
    st.stop()


# --------------------------------
# SELECT NEIGHBOURHOOD
# --------------------------------

locations = sorted(
    forecast["location_id"].dropna().astype(str).unique()
)

if not locations:

    st.warning("No neighbourhoods found.")
    st.stop()


location = st.selectbox(
    "Select your neighbourhood",
    locations
)

location_forecast = forecast[
    forecast["location_id"].astype(str) == location
].copy()


# --------------------------------
# GENERATE ALERTS
# --------------------------------

try:

    alerts = generate_alerts(location_forecast)

except Exception as error:

    st.error(f"Unable to generate alerts: {error}")
    st.stop()


# --------------------------------
# DISPLAY FORECAST SUMMARY
# --------------------------------

st.divider()

st.subheader(f"Pollution warnings for {location}")

if "predicted_aqi" in location_forecast.columns:

    maximum_aqi = pd.to_numeric(
        location_forecast["predicted_aqi"],
        errors="coerce"
    ).max()

    col1, col2 = st.columns(2)

    col1.metric(
        "Maximum predicted AQI",
        f"{maximum_aqi:.0f}" if pd.notna(maximum_aqi) else "Unavailable"
    )

    col2.metric(
        "Warnings generated",
        len(alerts)
    )


# --------------------------------
# DISPLAY WARNING MESSAGES
# --------------------------------

st.subheader("Active forecast warnings")

if alerts.empty:

    st.success(
        "No warning conditions were triggered "
        "by the configured rules."
    )

else:

    for _, alert in alerts.iterrows():

        st.error(
            f"🚨 {alert['category']} - "
            f"AQI {alert['predicted_aqi']}"
        )

        st.write(
            f"**Expected time:** {alert['forecast_time']}"
        )

        st.write(
            f"**Reason:** {alert['message']}"
        )

        st.divider()


# --------------------------------
# DISPLAY FORECAST SOURCE
# --------------------------------

if "source" in location_forecast.columns:

    st.subheader("Forecast source")

    st.write(
        ", ".join(
            location_forecast["source"]
            .dropna()
            .astype(str)
            .unique()
        )
    )

st.caption(
    "AirPulse warning engine | "
    "Forecast-based alerts, not official government warnings."
)
