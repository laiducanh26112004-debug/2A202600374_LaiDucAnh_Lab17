#!/usr/bin/env python3
"""Small demo for the mock travel tools."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tools import load_mock_travel_tools


def main() -> None:
    tools = load_mock_travel_tools()

    print("Flights SGN -> BKK on 2026-04-25")
    for flight in tools.search_flights("SGN", "BKK", "2026-04-25"):
        print(f"- {flight['flight_number']} {flight['departure_local']} ${flight['price_usd']} {flight['status']}")

    print("\nWeather BKK on 2026-04-26")
    print(tools.get_weather("BKK", "2026-04-26"))

    print("\nFare snapshot SGN -> HAN on 2026-04-25")
    print(tools.get_fare_snapshot("SGN", "HAN", "2026-04-25"))

    print("\nCurrent local time at SIN")
    print(tools.get_local_time("SIN"))


if __name__ == "__main__":
    main()
