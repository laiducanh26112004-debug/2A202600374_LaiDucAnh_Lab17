"""
Short-Term Memory – ConversationBufferMemory
Keeps the last N turns in-memory for the current session.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


@dataclass
class Turn:
    role: str          # "human" | "ai" | "system"
    content: str
    tokens: int = 0


class ShortTermMemory:
    """
    In-process circular buffer that stores the most recent conversation turns.

    Priority level: 1 (highest – never evicted first).
    """

    PRIORITY = 1

    def __init__(self, max_turns: int = 20) -> None:
        self.max_turns = max_turns
        self._buffer: Deque[Turn] = deque(maxlen=max_turns)

    # ── Write ──────────────────────────────────────────────────────────────────

    def add_human(self, content: str, tokens: int = 0) -> None:
        self._buffer.append(Turn("human", content, tokens))

    def add_ai(self, content: str, tokens: int = 0) -> None:
        self._buffer.append(Turn("ai", content, tokens))

    def add_system(self, content: str, tokens: int = 0) -> None:
        self._buffer.appendleft(Turn("system", content, tokens))

    # ── Read ───────────────────────────────────────────────────────────────────

    def get_messages(self) -> List[BaseMessage]:
        msgs: List[BaseMessage] = []
        for t in self._buffer:
            if t.role == "human":
                msgs.append(HumanMessage(content=t.content))
            elif t.role == "ai":
                msgs.append(AIMessage(content=t.content))
            elif t.role == "system":
                msgs.append(SystemMessage(content=t.content))
        return msgs

    def get_turns(self) -> List[Turn]:
        return list(self._buffer)

    def total_tokens(self) -> int:
        return sum(t.tokens for t in self._buffer)

    # ── Eviction ───────────────────────────────────────────────────────────────

    def evict_oldest(self, n: int = 1) -> List[Turn]:
        """Remove the n oldest turns; returns them for audit logging."""
        evicted: List[Turn] = []
        for _ in range(min(n, len(self._buffer))):
            evicted.append(self._buffer.popleft())
        return evicted

    def clear(self) -> None:
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)

    def __repr__(self) -> str:
        return f"ShortTermMemory(turns={len(self._buffer)}, max={self.max_turns})"
