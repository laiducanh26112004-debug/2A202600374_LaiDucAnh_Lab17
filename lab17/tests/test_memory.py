"""
Unit tests for all memory backends.
"""
import os
import tempfile


def test_short_term_basic():
    from src.memory.short_term import ShortTermMemory
    mem = ShortTermMemory(max_turns=5)
    mem.add_human("hello")
    mem.add_ai("hi there")
    assert len(mem) == 2
    msgs = mem.get_messages()
    assert msgs[0].content == "hello"
    assert msgs[1].content == "hi there"


def test_short_term_eviction():
    from src.memory.short_term import ShortTermMemory
    mem = ShortTermMemory(max_turns=3)
    for i in range(5):
        mem.add_human(f"msg {i}")
    assert len(mem) == 3
    turns = mem.get_turns()
    assert turns[0].content == "msg 2"


def test_short_term_manual_evict():
    from src.memory.short_term import ShortTermMemory
    mem = ShortTermMemory(max_turns=10)
    mem.add_human("a")
    mem.add_human("b")
    evicted = mem.evict_oldest(1)
    assert evicted[0].content == "a"
    assert len(mem) == 1


def test_long_term_preferences():
    from src.memory.long_term import LongTermMemory
    mem = LongTermMemory()
    mem.set_preference("sess1", "Python", "positive")
    mem.set_preference("sess1", "Java", "negative")
    prefs = mem.get_preferences("sess1")
    assert prefs["Python"] == "positive"
    assert prefs["Java"] == "negative"


def test_long_term_facts():
    from src.memory.long_term import LongTermMemory
    mem = LongTermMemory()
    mem.add_fact("sess2", "User is a backend developer")
    mem.add_fact("sess2", "User prefers CLI tools")
    facts = mem.get_facts("sess2")
    assert len(facts) == 2
    assert "backend developer" in facts[0]


def test_long_term_format():
    from src.memory.long_term import LongTermMemory
    mem = LongTermMemory()
    mem.set_preference("sess3", "Python", "positive")
    mem.set_profile_fact("sess3", "allergy", "soy")
    mem.add_fact("sess3", "Uses Ubuntu")
    ctx = mem.format_for_context("sess3")
    assert "Python" in ctx
    assert "soy" in ctx
    assert "Ubuntu" in ctx


def test_long_term_profile_conflict_overwrite():
    from src.memory.long_term import LongTermMemory
    mem = LongTermMemory()
    mem.set_profile_fact("sess_conflict", "allergy", "milk")
    mem.set_profile_fact("sess_conflict", "allergy", "soy")
    profile = mem.get_profile("sess_conflict")
    assert profile["allergy"] == "soy"


def test_episodic_log_and_retrieve():
    from src.memory.episodic import EpisodicMemory
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        path = f.name
    try:
        mem = EpisodicMemory(log_path=path)
        mem.log("s1", "confusion", "User confused about async")
        episodes = mem.get_by_session("s1")
        assert len(episodes) == 1
        assert episodes[0].content == "User confused about async"
    finally:
        os.unlink(path)


def test_episodic_search():
    from src.memory.episodic import EpisodicMemory
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        path = f.name
    try:
        mem = EpisodicMemory(log_path=path)
        mem.log("s1", "confusion", "User confused about async/await")
        mem.log("s1", "task_complete", "User finished CSV parser")
        results = mem.search("async", session_id="s1")
        assert len(results) == 1
        assert "async" in results[0].content
    finally:
        os.unlink(path)


def test_episodic_format():
    from src.memory.episodic import EpisodicMemory
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        path = f.name
    try:
        mem = EpisodicMemory(log_path=path)
        mem.log("s1", "confusion", "Confused about decorators")
        ctx = mem.format_for_context("s1")
        assert "Past Episodes" in ctx
        assert "Confused about decorators" in ctx
    finally:
        os.unlink(path)


def test_episodic_task_complete():
    from src.memory.episodic import EpisodicMemory
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        path = f.name
    try:
        mem = EpisodicMemory(log_path=path)
        mem.log("s1", "task_complete", "User fixed the CSV parser")
        episodes = mem.get_by_type("task_complete", session_id="s1")
        assert len(episodes) == 1
        assert "fixed the CSV parser" in episodes[0].content
    finally:
        os.unlink(path)


def test_semantic_fallback():
    """Test in-memory keyword fallback."""
    from src.memory.semantic import SemanticMemory, _InMemoryVectorStore
    mem = SemanticMemory.__new__(SemanticMemory)
    mem._using_chroma = False
    mem._store = _InMemoryVectorStore()

    mem._store.add("Python is great for scripting", {"session_id": "s1"})
    mem._store.add("Java is verbose but powerful", {"session_id": "s1"})

    results = mem.search("Python scripting", k=1)
    assert len(results) == 1
    assert "Python" in results[0]


def test_router_intent_preference():
    from src.memory.router import _heuristic_intent, MemoryIntent
    intent = _heuristic_intent("I prefer Python over Java")
    assert intent == MemoryIntent.USER_PREFERENCE


def test_router_intent_factual():
    from src.memory.router import _heuristic_intent, MemoryIntent
    intent = _heuristic_intent("What is the GIL in Python?")
    assert intent == MemoryIntent.FACTUAL_RECALL


def test_router_intent_experience():
    from src.memory.router import _heuristic_intent, MemoryIntent
    intent = _heuristic_intent("Remember when I struggled with async last session?")
    assert intent == MemoryIntent.EXPERIENCE_RECALL


def test_context_manager_basic():
    from src.memory.context_manager import ContextWindowManager
    cwm = ContextWindowManager(max_tokens=500, reserve_tokens=100)
    system, turns, budget = cwm.assemble(
        system_prompt="You are helpful.",
        short_term_turns=[("human", "Hello"), ("ai", "Hi!")],
        memory_context="User Preferences: Python positive",
    )
    assert "You are helpful" in system
    assert len(turns) >= 0
    assert budget.remaining >= 0


def test_context_manager_eviction():
    from src.memory.context_manager import ContextWindowManager
    cwm = ContextWindowManager(max_tokens=50, reserve_tokens=10)
    long_turns = [("human", "word " * 30), ("ai", "response " * 30)]
    system, turns, budget = cwm.assemble(
        system_prompt="Short.",
        short_term_turns=long_turns,
        memory_context="",
    )
    assert len(turns) < len(long_turns)
