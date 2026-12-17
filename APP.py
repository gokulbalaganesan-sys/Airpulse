import streamlit as st

from ui_theme import aqi_scale, apply_theme, hero

st.set_page_config(page_title="AirPulse", page_icon="🌍", layout="wide")
apply_theme()

hero(
    "AirPulse",
    "Know the air in your neighbourhood. Check the next 48 hours "
    "and get warned before pollution gets worse.",
)

st.markdown("### What the AQI colours mean")
aqi_scale()

st.markdown("### Project features")
col1, col2, col3 = st.columns(3)
col1.metric("Forecast duration", "48 Hours")
col2.metric("Prediction method", "Persistence")
col3.metric("Monitoring", "Hyperlocal")

st.info("Select **Forecast** or **Alerts** from the sidebar to explore the app.")
