"""
LLM-as-judge evaluator for benchmark turns.
Scores relevance, context utilisation, and token efficiency.
"""
from __future__ import annotations

import json
import os
import re

from .metrics import TurnResult
from ..llm import get_chat_llm, get_default_evaluator_model


_EVAL_PROMPT = """You are an objective evaluator for AI assistant responses.

Evaluate the following AI response for a turn in a multi-turn travel-assistant benchmark.

User message: {user_message}
AI response: {ai_response}
Memory context injected: {memory_context}
Was memory retrieved: {memory_hit}

Score each dimension from 0.0 to 1.0 (two decimal places):

1. relevance_score: How relevant and helpful is the AI response to the user message?
2. context_util_score: How well did the agent use the injected memory context?
   If no memory was retrieved, score context_util as 0.5.
3. token_efficiency: How concise and useful is the response?

Reply with ONLY a JSON object, no other text:
{{"relevance_score": 0.00, "context_util_score": 0.00, "token_efficiency": 0.00, "note": "brief reason"}}
"""


def evaluate_turn(turn: TurnResult, memory_context: str = "") -> TurnResult:
    try:
        scores = _llm_evaluate(turn, memory_context)
    except Exception as exc:
        print(f"  [Evaluator] LLM eval failed: {exc}. Using heuristic.")
        scores = _heuristic_evaluate(turn)

    turn.relevance_score = scores.get("relevance_score", 0.5)
    turn.context_util_score = scores.get("context_util_score", 0.5)
    turn.token_efficiency = scores.get("token_efficiency", 0.5)
    turn.evaluation_note = scores.get("note", "")
    return turn


def _llm_evaluate(turn: TurnResult, memory_context: str) -> dict:
    model = get_default_evaluator_model()
    prompt = _EVAL_PROMPT.format(
        user_message=turn.user_message,
        ai_response=turn.ai_response[:800],
        memory_context=memory_context[:400] if memory_context else "None",
        memory_hit=turn.memory_hit,
    )

    from langchain_core.messages import HumanMessage

    llm = get_chat_llm(
        model=model,
        temperature=0,
        max_tokens=200,
        api_key=os.getenv("BENCHMARK_EVAL_API_KEY") or os.getenv("GROQ_API_KEY"),
        base_url=os.getenv("BENCHMARK_EVAL_BASE_URL") or os.getenv("GROQ_BASE_URL"),
    )
    resp = llm.invoke([HumanMessage(content=prompt)])
    text = resp.content if isinstance(resp.content, str) else str(resp.content)

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    return {}


def _heuristic_evaluate(turn: TurnResult) -> dict:
    resp = turn.ai_response.lower()
    user = turn.user_message.lower()

    user_words = set(user.split()) - {"the", "a", "an", "i", "is", "are", "how", "what"}
    resp_words = set(resp.split())
    overlap = len(user_words & resp_words) / max(len(user_words), 1)
    relevance = min(1.0, overlap * 2)

    context_util = 0.7 if turn.memory_hit else 0.3

    words = len(turn.ai_response.split())
    if words < 50:
        efficiency = 0.9
    elif words < 150:
        efficiency = 0.75
    elif words < 300:
        efficiency = 0.6
    else:
        efficiency = 0.4

    return {
        "relevance_score": round(relevance, 2),
        "context_util_score": round(context_util, 2),
        "token_efficiency": round(efficiency, 2),
        "note": "heuristic evaluation",
    }
