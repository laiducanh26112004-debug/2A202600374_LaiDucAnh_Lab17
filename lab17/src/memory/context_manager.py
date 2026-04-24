"""
Context Window Manager
Manages the total token budget across all memory layers.

4-level eviction hierarchy (lowest priority evicted first):
  P4 – SemanticMemory snippets
  P3 – EpisodicMemory episodes
  P2 – LongTermMemory facts (preferences kept)
  P1 – ShortTermMemory turns (oldest first)

Uses tiktoken for accurate token counting.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_enc.encode(text))

except ImportError:
    def count_tokens(text: str) -> int:  # type: ignore[misc]
        return len(text.split()) * 4 // 3  # rough approximation


class ContextBudget:
    """Tracks token usage across layers."""

    def __init__(self, max_tokens: int, reserve_tokens: int = 2000) -> None:
        self.max_tokens = max_tokens
        self.reserve_tokens = reserve_tokens  # reserved for the LLM reply
        self.usable = max_tokens - reserve_tokens
        self._used: int = 0
        self._layers: Dict[str, int] = {}

    @property
    def remaining(self) -> int:
        return max(0, self.usable - self._used)

    def add(self, layer: str, tokens: int) -> None:
        self._layers[layer] = self._layers.get(layer, 0) + tokens
        self._used += tokens

    def remove(self, layer: str, tokens: int) -> None:
        self._layers[layer] = max(0, self._layers.get(layer, 0) - tokens)
        self._used = max(0, self._used - tokens)

    def fits(self, tokens: int) -> bool:
        return tokens <= self.remaining

    def summary(self) -> Dict[str, int]:
        return {**self._layers, "__used__": self._used, "__remaining__": self.remaining}


class ContextWindowManager:
    """
    Assembles the final context string within the token budget,
    evicting lower-priority content first.

    Usage:
        cwm = ContextWindowManager()
        final_ctx = cwm.assemble(
            system_prompt=...,
            memory_context=...,       # from MemoryRouter
            short_term_text=...,      # serialised ShortTermMemory
            max_tokens=8000,
        )
    """

    def __init__(
        self,
        max_tokens: Optional[int] = None,
        reserve_tokens: Optional[int] = None,
    ) -> None:
        self.max_tokens = max_tokens or int(os.getenv("MAX_CONTEXT_TOKENS", "8000"))
        self.reserve_tokens = reserve_tokens or int(os.getenv("EVICTION_RESERVE_TOKENS", "2000"))

    # ── Public API ─────────────────────────────────────────────────────────────

    def assemble(
        self,
        system_prompt: str,
        short_term_turns: List[Tuple[str, str]],  # [(role, content), ...]
        memory_context: str = "",
        extra_system: str = "",
    ) -> Tuple[str, List[Tuple[str, str]], ContextBudget]:
        """
        Returns:
          - final system string (system_prompt + memory_context after eviction)
          - pruned list of (role, content) turns
          - ContextBudget snapshot for logging
        """
        budget = ContextBudget(self.max_tokens, self.reserve_tokens)

        # 1) System prompt is never evicted
        sys_tokens = count_tokens(system_prompt)
        budget.add("system", sys_tokens)

        # 2) Try to add memory context (P4→P2)
        mem_sections = self._split_memory_sections(memory_context)
        kept_sections: List[str] = []
        for priority, text in sorted(mem_sections, key=lambda x: x[0]):
            t = count_tokens(text)
            if budget.fits(t):
                budget.add(f"memory_p{priority}", t)
                kept_sections.append(text)
            else:
                # Evict this section (skip it)
                pass
        final_memory = "\n\n".join(kept_sections)

        if extra_system:
            final_memory = (final_memory + "\n\n" + extra_system).strip()

        final_system = (system_prompt + "\n\n" + final_memory).strip() if final_memory else system_prompt

        # 3) Add short-term turns (P1) – evict oldest if needed
        kept_turns: List[Tuple[str, str]] = []
        # Process newest-first so we keep recent turns
        for role, content in reversed(short_term_turns):
            t = count_tokens(content)
            if budget.fits(t):
                budget.add("short_term", t)
                kept_turns.insert(0, (role, content))
            else:
                # Evict from front (oldest) → just stop here since we're going newest-first
                break

        return final_system, kept_turns, budget

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _split_memory_sections(self, memory_context: str) -> List[Tuple[int, str]]:
        """
        Attach rough priority levels to sections of the memory context string.
        Sections are separated by double newlines.
        """
        if not memory_context.strip():
            return []
        sections = [s.strip() for s in memory_context.split("\n\n") if s.strip()]
        result: List[Tuple[int, str]] = []
        for section in sections:
            if section.startswith("Relevant Knowledge"):
                result.append((4, section))  # SemanticMemory – lowest priority
            elif section.startswith("Past Episodes"):
                result.append((3, section))  # EpisodicMemory
            else:
                result.append((2, section))  # LongTermMemory preferences / facts
        return result

    def token_count(self, text: str) -> int:
        return count_tokens(text)
