def detect_hotspots(
    zone_results,
    previous_results=None,
    high_aqi_threshold=200,
    rapid_rise_threshold=50,
):
    """
    Find zones with high AQI or a rapid increase.

    Each result should be a dictionary with zone_id, zone_name, aqi, timestamp.
    previous_results maps zone_id to an earlier dictionary with an aqi value.
    """
    previous_results = previous_results or {}
    hotspots = []

    for result in zone_results:
        aqi = result.get("aqi")
        if aqi is None:
            continue

        reasons = []

        if aqi >= high_aqi_threshold:
            reasons.append(f"AQI is {high_aqi_threshold} or higher")

        previous = previous_results.get(result.get("zone_id"))
        if previous and previous.get("aqi") is not None:
            rise = aqi - previous["aqi"]
            if rise >= rapid_rise_threshold:
                reasons.append(f"AQI rose by {rise:.0f}")

        if reasons:
            hotspots.append({
                "zone_id": result.get("zone_id"),
                "zone_name": result.get("zone_name"),
                "aqi": aqi,
                "timestamp": result.get("timestamp"),
                "status": result.get("status", "estimated"),
                "confidence": result.get("confidence"),
                "reasons": reasons,
            })

    return hotspots