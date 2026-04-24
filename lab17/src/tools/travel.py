from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DATA_PATH = Path("data/mock_travel/travel_data.json")


@dataclass
class MockTravelTools:
    data_path: Path = DATA_PATH

    def __post_init__(self) -> None:
        payload = json.loads(self.data_path.read_text(encoding="utf-8-sig"))
        self.airports: List[Dict[str, Any]] = payload["airports"]
        self.flights: List[Dict[str, Any]] = payload["flights"]
        self.weather: List[Dict[str, Any]] = payload["weather"]
        self.fare_snapshots: List[Dict[str, Any]] = payload["fare_snapshots"]
        self._airport_map = {item["code"]: item for item in self.airports}

    def list_airports(self) -> List[Dict[str, Any]]:
        return list(self.airports)

    def search_flights(
        self,
        origin: str,
        destination: str,
        date: str,
        *,
        max_price_usd: Optional[float] = None,
        cabin: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        origin = origin.upper()
        destination = destination.upper()
        results = [
            item for item in self.flights
            if item["origin"] == origin and item["destination"] == destination and item["date"] == date
        ]
        if max_price_usd is not None:
            results = [item for item in results if item["price_usd"] <= max_price_usd]
        if cabin:
            results = [item for item in results if item["cabin"] == cabin]
        return sorted(results, key=lambda item: (item["price_usd"], item["departure_local"]))

    def get_weather(self, airport_code: str, date: str) -> Optional[Dict[str, Any]]:
        airport_code = airport_code.upper()
        for item in self.weather:
            if item["airport"] == airport_code and item["date"] == date:
                return item
        return None

    def get_fare_snapshot(self, origin: str, destination: str, date: str) -> Optional[Dict[str, Any]]:
        origin = origin.upper()
        destination = destination.upper()
        for item in self.fare_snapshots:
            if item["origin"] == origin and item["destination"] == destination and item["date"] == date:
                return item
        return None

    def get_local_time(self, airport_code: str, *, reference_utc: Optional[datetime] = None) -> Dict[str, str]:
        airport_code = airport_code.upper()
        airport = self._airport_map[airport_code]
        offset = self._parse_utc_offset(airport["utc_offset"])
        base = reference_utc or datetime.now(timezone.utc)
        local_dt = base.astimezone(timezone(offset))
        return {
            "airport": airport_code,
            "city": airport["city"],
            "local_time": local_dt.isoformat(timespec="minutes"),
            "utc_offset": airport["utc_offset"],
        }

    def summarize_trip_options(self, origin: str, destination: str, date: str) -> Dict[str, Any]:
        flights = self.search_flights(origin, destination, date)
        fare = self.get_fare_snapshot(origin, destination, date)
        weather = self.get_weather(destination, date)
        return {
            "route": f"{origin.upper()}->{destination.upper()}",
            "date": date,
            "num_flights": len(flights),
            "lowest_fare_usd": fare["lowest_usd"] if fare else None,
            "destination_weather": weather,
            "best_option": flights[0] if flights else None,
        }

    def build_semantic_documents(self) -> List[Dict[str, Any]]:
        docs: List[Dict[str, Any]] = []

        for flight in self.flights:
            docs.append(
                {
                    "content": (
                        f"Flight {flight['flight_number']} by {flight['airline']} from {flight['origin']} to "
                        f"{flight['destination']} on {flight['date']} departs at {flight['departure_local']} and arrives at "
                        f"{flight['arrival_local']}. Duration is {flight['duration_minutes']} minutes. "
                        f"Status is {flight['status']}. Cabin is {flight['cabin']}. Ticket price is ${flight['price_usd']}."
                    ),
                    "metadata": {
                        "source": "mock_travel_flight",
                        "route": f"{flight['origin']}-{flight['destination']}",
                        "date": flight['date'],
                        "flight_number": flight['flight_number'],
                    },
                }
            )

        for forecast in self.weather:
            docs.append(
                {
                    "content": (
                        f"Weather at {forecast['airport']} on {forecast['date']} is {forecast['condition']} with "
                        f"temperature {forecast['temperature_c']}C, wind {forecast['wind_kph']} kph, visibility {forecast['visibility_km']} km."
                    ),
                    "metadata": {
                        "source": "mock_travel_weather",
                        "airport": forecast['airport'],
                        "date": forecast['date'],
                    },
                }
            )

        for fare in self.fare_snapshots:
            docs.append(
                {
                    "content": (
                        f"Fare snapshot for route {fare['origin']} to {fare['destination']} on {fare['date']}: "
                        f"lowest ${fare['lowest_usd']}, average ${fare['average_usd']}, highest ${fare['highest_usd']}."
                    ),
                    "metadata": {
                        "source": "mock_travel_fare",
                        "route": f"{fare['origin']}-{fare['destination']}",
                        "date": fare['date'],
                    },
                }
            )

        for airport in self.airports:
            docs.append(
                {
                    "content": (
                        f"Airport {airport['code']} serves {airport['city']}, {airport['country']}. "
                        f"Its UTC offset is {airport['utc_offset']}."
                    ),
                    "metadata": {
                        "source": "mock_travel_airport",
                        "airport": airport['code'],
                    },
                }
            )

        return docs

    @staticmethod
    def _parse_utc_offset(offset_text: str) -> timedelta:
        sign = 1 if offset_text.startswith("+") else -1
        hours_text, minutes_text = offset_text[1:].split(":", 1)
        return sign * timedelta(hours=int(hours_text), minutes=int(minutes_text))


def load_mock_travel_tools(data_path: Path = DATA_PATH) -> MockTravelTools:
    return MockTravelTools(data_path=data_path)
