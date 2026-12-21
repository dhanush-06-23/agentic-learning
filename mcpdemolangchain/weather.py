import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Weather")

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


@mcp.tool()
async def get_weather(location: str) -> str:
    """Get the current weather for a city, e.g. "Chennai" or "London"."""
    async with httpx.AsyncClient(timeout=10) as client:
        # Open-Meteo needs coordinates, so look up the city first
        response = await client.get(GEOCODE_URL, params={"name": location, "count": 1})
        response.raise_for_status()
        results = response.json().get("results")
        if not results:
            return f"Could not find a place called '{location}'."
        place = results[0]

        response = await client.get(
            FORECAST_URL,
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            },
        )
        response.raise_for_status()
        current = response.json()["current"]

    return (
        f"{place['name']}, {place.get('country', '')}: "
        f"{current['temperature_2m']}°C, "
        f"humidity {current['relative_humidity_2m']}%, "
        f"wind {current['wind_speed_10m']} km/h"
    )


if __name__ == "__main__":
    # Serves at http://127.0.0.1:8000/mcp
    try:
        mcp.run(transport="streamable-http")
    except KeyboardInterrupt:
        print("Server stopped")
