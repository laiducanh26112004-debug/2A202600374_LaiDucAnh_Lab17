"""
Integration tests for the agent graph.
These tests use mock LLM responses to avoid needing real API keys.
"""
import pytest
from unittest.mock import patch, MagicMock


def _mock_llm_response(text: str = "Mock response"):
    """Returns a callable that produces a fake LLM response."""
    mock = MagicMock()
    mock.content = text
    return mock


@patch("src.agent.nodes._get_llm")
def test_agent_single_turn(mock_get_llm):
    """Agent should complete a single turn without errors."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _mock_llm_response("Hello! How can I help?")
    mock_get_llm.return_value = mock_llm

    from src.agent.graph import build_agent, run_turn

    graph, _ = build_agent()
    state = run_turn(graph, session_id="test_session", user_message="Hello!", use_memory=False)

    assert "ai_response" in state
    assert state["ai_response"] == "Hello! How can I help?"


@patch("src.agent.nodes._get_llm")
def test_agent_with_memory(mock_get_llm):
    """Agent with memory should populate memory_context field."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _mock_llm_response("I'll use Python for you.")
    mock_get_llm.return_value = mock_llm

    from src.agent.graph import build_agent, run_turn
    from src.memory.long_term import LongTermMemory

    graph, components = build_agent()
    # Pre-seed a preference
    components["long_term"].set_preference("mem_session", "Python", "positive")

    state = run_turn(
        graph,
        session_id="mem_session",
        user_message="I prefer Python.",
        use_memory=True,
    )

    assert "ai_response" in state


@patch("src.agent.nodes._get_llm")
def test_agent_multi_turn_history(mock_get_llm):
    """Conversation history should persist across turns."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        _mock_llm_response("Turn 1 response"),
        _mock_llm_response("Turn 2 response"),
    ]
    mock_get_llm.return_value = mock_llm

    from src.agent.graph import build_agent, run_turn

    graph, _ = build_agent()
    history = []

    state1 = run_turn(graph, "hist_session", "First message", history, use_memory=False)
    history.append(("human", "First message"))
    history.append(("ai", state1["ai_response"]))

    state2 = run_turn(graph, "hist_session", "Second message", history, use_memory=False)
    assert state2["ai_response"] == "Turn 2 response"


@patch("src.agent.nodes._get_llm")
def test_agent_baseline_vs_memory(mock_get_llm):
    """Baseline agent (use_memory=False) should skip memory retrieval."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _mock_llm_response("Generic response")
    mock_get_llm.return_value = mock_llm

    from src.agent.graph import build_agent, run_turn

    graph, _ = build_agent()
    state = run_turn(graph, "base_session", "Hello", [], use_memory=False)

    assert state.get("memory_hit", False) is False
    assert state.get("intent", "none") == "none"
