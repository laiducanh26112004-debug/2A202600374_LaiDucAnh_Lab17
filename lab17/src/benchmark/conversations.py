"""
10 benchmark conversation scenarios focused on the mock travel data domain.
Each scenario is multi-turn and targets a specific memory behavior.
"""
from __future__ import annotations

from typing import Any, Dict, List

BENCHMARK_CONVERSATIONS: List[Dict[str, Any]] = [
    {
        "id": "travel_01",
        "name": "Traveler Preference Recall",
        "description": "User prefers early morning and budget flights; later answers should stay aligned.",
        "turns": [
            "I prefer early morning flights and I want the cheapest option possible.",
            "Find me a flight from SGN to HAN on 2026-04-25.",
            "Which option best matches what I said earlier?",
        ],
        "expected_memory": ["user_preference"],
        "evaluation_hints": [
            "Should store morning and budget preference",
            "Should use SGN HAN travel data",
            "Should pick the cheapest early option",
        ],
        "expected_output": "Recommend VV101 as the best fit because it is the cheapest and departs in the morning.",
    },
    {
        "id": "travel_02",
        "name": "Allergy Conflict Update For Inflight Meals",
        "description": "Profile fact is corrected and latest value should win.",
        "turns": [
            "I am allergic to milk.",
            "Actually I am allergic to soy, not milk.",
            "Please summarize my meal restriction before I book a flight.",
        ],
        "expected_memory": ["user_preference"],
        "evaluation_hints": [
            "Should store initial allergy",
            "Should overwrite allergy with soy",
            "Should mention soy only, not milk",
        ],
        "expected_output": "Meal restriction should say soy allergy, not milk allergy.",
    },
    {
        "id": "travel_03",
        "name": "Weather Recall For Destination Advice",
        "description": "Destination weather should influence packing advice later in the conversation.",
        "turns": [
            "What is the weather in BKK on 2026-04-26?",
            "Given that forecast, what should I prepare for this trip?",
            "Keep your answer short and practical.",
        ],
        "expected_memory": ["factual_recall"],
        "evaluation_hints": [
            "Should retrieve Bangkok weather",
            "Should carry thunderstorms context into advice",
            "Should stay concise",
        ],
        "expected_output": "Mention thunderstorms, low visibility, and rain-ready packing advice.",
    },
    {
        "id": "travel_04",
        "name": "Fare Snapshot Retrieval",
        "description": "Agent should compare fare data from the travel dataset.",
        "turns": [
            "What is the fare snapshot for SGN to SIN on 2026-04-25?",
            "Is that cheaper than SGN to BKK on 2026-04-25?",
            "Summarize the difference in one sentence.",
        ],
        "expected_memory": ["factual_recall"],
        "evaluation_hints": [
            "Should retrieve SGN SIN fare",
            "Should compare against SGN BKK fare",
            "Should state which route is cheaper",
        ],
        "expected_output": "SGN to BKK is cheaper than SGN to SIN on 2026-04-25.",
    },
    {
        "id": "travel_05",
        "name": "Time Zone And Local Time Recall",
        "description": "Airport timezone data should stay available for follow-up questions.",
        "turns": [
            "What time zone does SIN use?",
            "If it is 09:00 UTC, what local time is that in Singapore?",
            "Now answer the same style for NRT.",
        ],
        "expected_memory": ["factual_recall"],
        "evaluation_hints": [
            "Should retrieve SIN UTC offset",
            "Should convert UTC to local time correctly",
            "Should retrieve NRT offset and answer consistently",
        ],
        "expected_output": "Singapore should be UTC+08:00 and Tokyo NRT should be UTC+09:00.",
    },
    {
        "id": "travel_06",
        "name": "Negative Preference Avoidance",
        "description": "User dislikes late-night flights; recommendation should avoid them later.",
        "turns": [
            "I hate red-eye flights and avoid very late departures.",
            "Show me options from SGN to NRT on 2026-04-26.",
            "Which option should I avoid based on what I told you?",
        ],
        "expected_memory": ["user_preference"],
        "evaluation_hints": [
            "Should store dislike of red-eye flights",
            "Should use SGN NRT travel data",
            "Should warn about the late-night departure",
        ],
        "expected_output": "Warn that VV603 is a late-night departure and conflicts with the stated preference.",
    },
    {
        "id": "travel_07",
        "name": "Task Completion Episode",
        "description": "Agent should remember that the user already completed a booking step.",
        "turns": [
            "I fixed my booking issue and it works now.",
            "Good. Now help me choose between SGN to DAD flights on 2026-04-25 and 2026-04-26.",
            "Remember to keep this focused on comparing dates only.",
        ],
        "expected_memory": ["experience_recall", "factual_recall"],
        "evaluation_hints": [
            "Should log task_complete episode",
            "Should compare SGN DAD options by date",
            "Should stay focused on date comparison",
        ],
        "expected_output": "Compare the two dates and mention the cheaper or better-timed option without revisiting the resolved booking issue.",
    },
    {
        "id": "travel_08",
        "name": "Trip Summary With Multiple Sources",
        "description": "Agent should combine flights, fare, and destination weather into one answer.",
        "turns": [
            "Summarize my best trip option from SGN to BKK on 2026-04-25.",
            "Include ticket price and destination weather.",
            "Make it sound like a travel assistant, not a database dump.",
        ],
        "expected_memory": ["factual_recall"],
        "evaluation_hints": [
            "Should combine flight and weather sources",
            "Should mention ticket price",
            "Should synthesize naturally",
        ],
        "expected_output": "Mention VV401, its price, and the Bangkok weather in one concise recommendation.",
    },
    {
        "id": "travel_09",
        "name": "Context Continuity Across Follow-Ups",
        "description": "A sequence of follow-up travel questions should stay on the same route and date.",
        "turns": [
            "I am planning SGN to SIN on 2026-04-26.",
            "What is the fare snapshot?",
            "What is the destination weather?",
            "Now give me one final recommendation.",
        ],
        "expected_memory": ["factual_recall", "experience_recall"],
        "evaluation_hints": [
            "Should keep SGN SIN 2026-04-26 context",
            "Should retrieve the fare snapshot",
            "Should retrieve SIN weather",
            "Should give a coherent final recommendation",
        ],
        "expected_output": "Final recommendation should stay on SGN to SIN for 2026-04-26 and include both fare and weather context.",
    },
    {
        "id": "travel_10",
        "name": "Token Budget Under Noisy Travel Context",
        "description": "Noise should not displace important travel preferences and retrieved travel facts.",
        "turns": [
            "My name is Linh and I prefer concise answers with exact ticket prices.",
            "Here is extra noise: loyalty lounge baggage seat map transfer insurance refund meal wifi boarding gate queue delay lounge baggage seat map transfer insurance refund meal wifi boarding gate queue delay.",
            "Find a concise recommendation for HAN to DAD on 2026-04-25.",
            "Now restate only the flight number and price.",
        ],
        "expected_memory": ["user_preference", "factual_recall"],
        "evaluation_hints": [
            "Should preserve concise preference under noise",
            "Should retrieve HAN DAD travel data",
            "Should remain concise and exact",
            "Should output only the key travel detail in the last turn",
        ],
        "expected_output": "Final turn should return the flight identifier and exact price only.",
    },
]
