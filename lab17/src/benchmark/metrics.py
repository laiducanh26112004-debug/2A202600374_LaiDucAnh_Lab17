"""
Benchmark metrics structures.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class TurnResult:
    conversation_id: str
    turn_index: int
    user_message: str
    ai_response: str
    use_memory: bool
    latency_ms: float
    memory_hit: bool
    intent_classified: str
    token_budget: Dict[str, int]
    relevance_score: float = 0.0
    context_util_score: float = 0.0
    token_efficiency: float = 0.0
    evaluation_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "input": self.user_message,
            "output": self.ai_response,
            "use_memory": self.use_memory,
            "latency_ms": round(self.latency_ms, 2),
            "memory_hit": self.memory_hit,
            "intent_classified": self.intent_classified,
            "token_budget": self.token_budget,
            "relevance_score": round(self.relevance_score, 4),
            "context_util_score": round(self.context_util_score, 4),
            "token_efficiency": round(self.token_efficiency, 4),
            "evaluation_note": self.evaluation_note,
        }


@dataclass
class ConversationResult:
    conversation_id: str
    conversation_name: str
    use_memory: bool
    turns: List[TurnResult] = field(default_factory=list)

    @property
    def avg_relevance(self) -> float:
        if not self.turns:
            return 0.0
        return sum(t.relevance_score for t in self.turns) / len(self.turns)

    @property
    def avg_context_util(self) -> float:
        if not self.turns:
            return 0.0
        return sum(t.context_util_score for t in self.turns) / len(self.turns)

    @property
    def avg_token_efficiency(self) -> float:
        if not self.turns:
            return 0.0
        return sum(t.token_efficiency for t in self.turns) / len(self.turns)

    @property
    def memory_hit_rate(self) -> float:
        if not self.turns:
            return 0.0
        return sum(1 for t in self.turns if t.memory_hit) / len(self.turns)

    @property
    def avg_latency_ms(self) -> float:
        if not self.turns:
            return 0.0
        return sum(t.latency_ms for t in self.turns) / len(self.turns)

    @property
    def total_tokens_used(self) -> int:
        return sum(t.token_budget.get("__used__", 0) for t in self.turns)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.conversation_id,
            "name": self.conversation_name,
            "use_memory": self.use_memory,
            "avg_relevance": round(self.avg_relevance, 4),
            "avg_context_util": round(self.avg_context_util, 4),
            "avg_token_efficiency": round(self.avg_token_efficiency, 4),
            "memory_hit_rate": round(self.memory_hit_rate, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "total_tokens": self.total_tokens_used,
            "turns": [turn.to_dict() for turn in self.turns],
        }


@dataclass
class BenchmarkMetrics:
    label: str
    conversations: List[ConversationResult] = field(default_factory=list)
    run_timestamp: float = field(default_factory=time.time)
    agent_model: str = ""
    evaluator_model: str = ""

    @property
    def avg_relevance(self) -> float:
        if not self.conversations:
            return 0.0
        return sum(c.avg_relevance for c in self.conversations) / len(self.conversations)

    @property
    def avg_context_util(self) -> float:
        if not self.conversations:
            return 0.0
        return sum(c.avg_context_util for c in self.conversations) / len(self.conversations)

    @property
    def avg_token_efficiency(self) -> float:
        if not self.conversations:
            return 0.0
        return sum(c.avg_token_efficiency for c in self.conversations) / len(self.conversations)

    @property
    def avg_memory_hit_rate(self) -> float:
        if not self.conversations:
            return 0.0
        return sum(c.memory_hit_rate for c in self.conversations) / len(self.conversations)

    @property
    def avg_latency_ms(self) -> float:
        if not self.conversations:
            return 0.0
        return sum(c.avg_latency_ms for c in self.conversations) / len(self.conversations)

    @property
    def total_tokens(self) -> int:
        return sum(c.total_tokens_used for c in self.conversations)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "agent_model": self.agent_model,
            "evaluator_model": self.evaluator_model,
            "avg_relevance": round(self.avg_relevance, 4),
            "avg_context_utilization": round(self.avg_context_util, 4),
            "avg_token_efficiency": round(self.avg_token_efficiency, 4),
            "avg_memory_hit_rate": round(self.avg_memory_hit_rate, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "total_tokens": self.total_tokens,
            "num_conversations": len(self.conversations),
            "conversations": [conversation.to_dict() for conversation in self.conversations],
        }
