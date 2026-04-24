"""
LangGraph graph builder for the Multi-Memory Agent.

Call build_agent() to get a compiled graph + shared memory instances.
"""
from __future__ import annotations

from functools import partial
from typing import Optional

from langgraph.graph import StateGraph, END

from ..memory.short_term import ShortTermMemory
from ..memory.long_term import LongTermMemory
from ..memory.episodic import EpisodicMemory
from ..memory.semantic import SemanticMemory
from ..memory.router import MemoryRouter
from ..memory.context_manager import ContextWindowManager
from .state import AgentState
from .nodes import (
    load_memory_node,
    call_llm_node,
    save_memory_node,
    route_after_llm,
)


def build_agent(
    max_turns: int = 20,
    max_context_tokens: Optional[int] = None,
    use_llm_router_fallback: bool = False,  # set True if you have API key available
) -> tuple:
    """
    Builds and compiles the Multi-Memory Agent graph.

    Returns:
        (compiled_graph, memory_components_dict)
    """
    # ── Instantiate memory backends ────────────────────────────────────────────
    short_term = ShortTermMemory(max_turns=max_turns)
    long_term = LongTermMemory()
    episodic = EpisodicMemory()
    semantic = SemanticMemory()

    router = MemoryRouter(
        short_term=short_term,
        long_term=long_term,
        episodic=episodic,
        semantic=semantic,
        use_llm_fallback=use_llm_router_fallback,
    )
    context_manager = ContextWindowManager(max_tokens=max_context_tokens)

    # ── Build graph ────────────────────────────────────────────────────────────
    builder = StateGraph(AgentState)

    # Node definitions with injected dependencies (partial application)
    builder.add_node(
        "load_memory",
        partial(load_memory_node, router=router, context_manager=context_manager),
    )
    builder.add_node("call_llm", call_llm_node)
    builder.add_node(
        "save_memory",
        partial(
            save_memory_node,
            short_term=short_term,
            long_term=long_term,
            episodic=episodic,
            semantic=semantic,
        ),
    )

    # Edges
    builder.set_entry_point("load_memory")
    builder.add_edge("load_memory", "call_llm")
    builder.add_conditional_edges("call_llm", route_after_llm, {"save_memory": "save_memory"})
    builder.add_edge("save_memory", END)

    graph = builder.compile()

    components = {
        "short_term": short_term,
        "long_term": long_term,
        "episodic": episodic,
        "semantic": semantic,
        "router": router,
        "context_manager": context_manager,
    }

    return graph, components


def run_turn(
    graph,
    session_id: str,
    user_message: str,
    conversation_history: Optional[list] = None,
    use_memory: bool = True,
) -> dict:
    """
    Convenience wrapper: runs one turn of the agent graph.

    Returns the final state dict.
    """
    initial_state: AgentState = {
        "session_id": session_id,
        "user_message": user_message,
        "conversation_history": conversation_history or [],
        "use_memory": use_memory,
        "extra": {},
    }
    return graph.invoke(initial_state)
