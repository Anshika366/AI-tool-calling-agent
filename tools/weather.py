import requests
from logger import sanitize_text

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT = 10

_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}


def get_weather(city: str) -> dict:
    """Fetch current weather for a city using the Open-Meteo REST API."""
    try:
        geo_resp = requests.get(
            GEOCODE_URL,
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=REQUEST_TIMEOUT,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        if not isinstance(geo_data, dict):
            return {"status": "error", "message": "Unexpected geocoding response format."}
        results = geo_data.get("results")
        if not isinstance(results, list) or not results or not isinstance(results[0], dict):
            return {"status": "error", "message": f"City not found: {city}"}

        location = results[0]
        lat = location.get("latitude")
        lon = location.get("longitude")
        if lat is None or lon is None:
            return {"status": "error", "message": "Geocoding response missing coordinates."}

        weather_resp = requests.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,precipitation,weather_code,wind_speed_10m",
            },
            timeout=REQUEST_TIMEOUT,
        )
        weather_resp.raise_for_status()
        weather_data = weather_resp.json()
        if not isinstance(weather_data, dict):
            return {"status": "error", "message": "Unexpected weather response format."}
        current = weather_data.get("current")
        if not isinstance(current, dict) or current.get("temperature_2m") is None:
            return {"status": "error", "message": "Weather data is incomplete or unavailable."}
        code = current.get("weather_code")

        return {
            "status": "success",
            "city": location.get("name", city),
            "country": location.get("country", ""),
            "temperature_c": current.get("temperature_2m"),
            "precipitation_mm": current.get("precipitation"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "condition": _WEATHER_CODES.get(code, f"Weather code {code}"),
        }
    except requests.Timeout:
        return {"status": "error", "message": "Weather API request timed out."}
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        return {"status": "error", "message": f"Weather API request failed: {sanitize_text(str(exc))}"}
