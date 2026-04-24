"""
Shared state that flows through the LangGraph graph.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    # ── Conversation ────────────────────────────────────────────────────────
    session_id: str
    user_message: str
    conversation_history: List[Tuple[str, str]]  # [(role, content)]
    ai_response: str

    # ── Memory context assembled by load_memory_node ────────────────────────
    memory_context: str
    final_system_prompt: str

    # ── Routing / control ───────────────────────────────────────────────────
    intent: str        # MemoryIntent value
    next_node: str     # for conditional routing

    # ── Metrics (populated after each turn) ─────────────────────────────────
    token_budget: Dict[str, int]
    memory_hit: bool   # True if any memory was injected

    # ── Agent config ────────────────────────────────────────────────────────
    use_memory: bool   # False → baseline agent (no memory retrieval)
    extra: Dict[str, Any]
