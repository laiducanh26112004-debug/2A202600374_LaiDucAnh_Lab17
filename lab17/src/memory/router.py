"""
Memory Router
Classifies a user query into one of three intent types and
returns the appropriate memory sources to consult:

  - user_preference  → LongTermMemory (Redis)
  - factual_recall   → SemanticMemory (Chroma)
  - experience_recall→ EpisodicMemory (JSON log)
  - mixed            → all sources

Intent detection uses a lightweight keyword heuristic first;
falls back to an LLM call for ambiguous queries.
"""
from __future__ import annotations

import os
import re
from enum import Enum
from typing import List, Optional, TYPE_CHECKING

from ..llm import get_chat_llm, get_default_model

if TYPE_CHECKING:
    from .short_term import ShortTermMemory
    from .long_term import LongTermMemory
    from .episodic import EpisodicMemory
    from .semantic import SemanticMemory


class MemoryIntent(str, Enum):
    USER_PREFERENCE = "user_preference"
    FACTUAL_RECALL = "factual_recall"
    EXPERIENCE_RECALL = "experience_recall"
    MIXED = "mixed"
    NONE = "none"


# ── Keyword patterns ──────────────────────────────────────────────────────────

_PREFERENCE_PATTERNS = re.compile(
    r"\b(prefer|like|dislike|hate|love|favorite|favourite|use|avoid|want|style|setting)\b",
    re.IGNORECASE,
)
_EXPERIENCE_PATTERNS = re.compile(
    r"\b(remember|recall|last time|before|previously|earlier|session|confused|struggled|issue)\b",
    re.IGNORECASE,
)
_FACTUAL_PATTERNS = re.compile(
    r"\b(what is|how does|explain|define|tell me about|describe|difference|compare|example)\b",
    re.IGNORECASE,
)


def _heuristic_intent(query: str) -> Optional[MemoryIntent]:
    pref = bool(_PREFERENCE_PATTERNS.search(query))
    exp = bool(_EXPERIENCE_PATTERNS.search(query))
    fact = bool(_FACTUAL_PATTERNS.search(query))

    hits = sum([pref, exp, fact])
    if hits == 0:
        return None  # ambiguous → let LLM decide
    if hits > 1:
        return MemoryIntent.MIXED
    if pref:
        return MemoryIntent.USER_PREFERENCE
    if exp:
        return MemoryIntent.EXPERIENCE_RECALL
    if fact:
        return MemoryIntent.FACTUAL_RECALL
    return None


def _llm_intent(query: str) -> MemoryIntent:
    """
    Classify intent via a cheap LLM call.
    Returns MemoryIntent enum.
    """
    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = get_chat_llm(
            model=os.getenv("LLM_INTENT_MODEL", get_default_model()),
            temperature=0,
            max_tokens=20,
        )
        system = (
            "Classify the user query into EXACTLY one category:\n"
            "user_preference | factual_recall | experience_recall | mixed | none\n"
            "Reply with only the category name."
        )
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
        label = resp.content.strip().lower()
        return MemoryIntent(label)
    except Exception:
        return MemoryIntent.MIXED  # safe default


class MemoryRouter:
    """
    Decides which memory backends to query for a given user message.

    Usage:
        router = MemoryRouter(short_term, long_term, episodic, semantic)
        context = router.retrieve(session_id, user_query)
    """

    def __init__(
        self,
        short_term: "ShortTermMemory",
        long_term: "LongTermMemory",
        episodic: "EpisodicMemory",
        semantic: "SemanticMemory",
        use_llm_fallback: bool = True,
    ) -> None:
        self.short_term = short_term
        self.long_term = long_term
        self.episodic = episodic
        self.semantic = semantic
        self.use_llm_fallback = use_llm_fallback

    def classify_intent(self, query: str) -> MemoryIntent:
        intent = _heuristic_intent(query)
        if intent is None and self.use_llm_fallback:
            intent = _llm_intent(query)
        return intent or MemoryIntent.MIXED

    def retrieve(self, session_id: str, query: str) -> str:
        """
        Returns a single context string assembled from the appropriate
        memory backends for the given query.
        """
        intent = self.classify_intent(query)
        parts: List[str] = []

        # Short-term is always included (current session history)
        # (The agent graph inserts the buffer directly as messages; no text needed here.)

        if intent in (MemoryIntent.USER_PREFERENCE, MemoryIntent.MIXED):
            pref_ctx = self.long_term.format_for_context(session_id)
            if pref_ctx:
                parts.append(pref_ctx)

        if intent in (MemoryIntent.EXPERIENCE_RECALL, MemoryIntent.MIXED):
            ep_ctx = self.episodic.format_for_context(session_id)
            if ep_ctx:
                parts.append(ep_ctx)

        if intent in (MemoryIntent.FACTUAL_RECALL, MemoryIntent.MIXED):
            sem_ctx = self.semantic.format_for_context(query, session_id=session_id)
            if sem_ctx:
                parts.append(sem_ctx)

        return "\n\n".join(parts)
