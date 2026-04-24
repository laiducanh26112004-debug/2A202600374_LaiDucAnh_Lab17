import shutil
from pathlib import Path


def test_mock_travel_tools_queries():
    from src.tools import load_mock_travel_tools

    tools = load_mock_travel_tools()
    flights = tools.search_flights("SGN", "HAN", "2026-04-25")
    assert len(flights) == 3
    assert flights[0]["price_usd"] == 82

    weather = tools.get_weather("BKK", "2026-04-26")
    assert weather is not None
    assert weather["condition"] == "thunderstorms"

    fare = tools.get_fare_snapshot("SGN", "SIN", "2026-04-25")
    assert fare is not None
    assert fare["lowest_usd"] == 112


def test_mock_travel_tools_semantic_documents():
    from src.tools import load_mock_travel_tools

    tools = load_mock_travel_tools()
    docs = tools.build_semantic_documents()
    assert any(doc["metadata"]["source"] == "mock_travel_flight" for doc in docs)
    assert any("Weather at BKK" in doc["content"] for doc in docs)


def test_semantic_memory_faiss_or_fallback_add_search():
    from src.memory.semantic import SemanticMemory

    persist_dir = Path("data/test_faiss")
    if persist_dir.exists():
        shutil.rmtree(persist_dir)

    semantic = SemanticMemory(persist_dir=str(persist_dir))
    semantic.add(
        "Flight VV401 from SGN to BKK on 2026-04-25 costs $97 and departs at 08:45.",
        session_id="global",
        metadata={"source": "unit_test"},
    )
    semantic.add(
        "Weather at BKK on 2026-04-26 is thunderstorms with visibility 5 km.",
        session_id="global",
        metadata={"source": "unit_test"},
    )

    results = semantic.search("Bangkok flight price", k=2, session_id="demo_session")
    assert any("SGN to BKK" in item for item in results)

    semantic.clear()
