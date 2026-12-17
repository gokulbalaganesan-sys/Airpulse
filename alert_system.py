
import pandas as pd


def get_category(aqi):

    if aqi <= 50:
        return "Good"

    elif aqi <= 100:
        return "Satisfactory"

    elif aqi <= 200:
        return "Moderate"

    elif aqi <= 300:
        return "Poor"

    elif aqi <= 400:
        return "Very Poor"

    else:
        return "Severe"


def generate_alerts(
    forecast,
    rapid_rise_threshold=50,
    window_hours=6
):

    required = [
        "forecast_time",
        "predicted_aqi"
    ]

    for column in required:

        if column not in forecast.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    forecast = forecast.copy()

    forecast["forecast_time"] = pd.to_datetime(
        forecast["forecast_time"],
        utc=True,
        errors="coerce"
    )

    forecast["predicted_aqi"] = pd.to_numeric(
        forecast["predicted_aqi"],
        errors="coerce"
    )

    forecast = forecast.dropna(
        subset=["forecast_time", "predicted_aqi"]
    ).sort_values("forecast_time").reset_index(drop=True)

    categories = [
        "Good",
        "Satisfactory",
        "Moderate",
        "Poor",
        "Very Poor",
        "Severe"
    ]

    alerts = []

    for i in range(len(forecast)):

        current = forecast.iloc[i]

        current_aqi = current["predicted_aqi"]

        current_category = get_category(current_aqi)

        reasons = []

        # High AQI warning
        if current_aqi >= 201:

            reasons.append(
                "Poor or worse air quality expected"
            )

        # Category deterioration
        if i > 0:

            previous = forecast.iloc[i - 1]

            previous_category = get_category(
                previous["predicted_aqi"]
            )

            if (
                categories.index(current_category)
                > categories.index(previous_category)
            ):

                reasons.append(
                    f"Category changing from "
                    f"{previous_category} to {current_category}"
                )

        # Rapid deterioration
        target_time = (
            current["forecast_time"]
            - pd.Timedelta(hours=window_hours)
        )

        earlier = forecast[
            forecast["forecast_time"] <= target_time
        ]

        if not earlier.empty:

            old_aqi = earlier.iloc[-1]["predicted_aqi"]

            increase = current_aqi - old_aqi

            if increase >= rapid_rise_threshold:

                reasons.append(
                    f"Rapid AQI increase of {increase:.1f} points"
                )

        if reasons:

            alerts.append({

                "forecast_time": current["forecast_time"],

                "predicted_aqi": current_aqi,

                "category": current_category,

                "message": "; ".join(reasons)

            })

    return pd.DataFrame(alerts)

