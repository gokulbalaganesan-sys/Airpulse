
from modules.aqi_calculation import calculate_cpcb_aqi

test_values = {
    "PM2.5": 36.7,
    "PM10": 96.9,
    "NO2": 24.2
}

result = calculate_cpcb_aqi(test_values)

print("AQI TEST")
print(result)

