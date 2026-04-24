"""
LangGraph node functions for the Multi-Memory Agent.
"""
from __future__ import annotations

import re
from typing import Dict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..memory.short_term import ShortTermMemory
from ..memory.long_term import LongTermMemory
from ..memory.episodic import EpisodicMemory
from ..memory.semantic import SemanticMemory
from ..memory.router import MemoryRouter
from ..memory.context_manager import ContextWindowManager
from ..llm import get_chat_llm, get_default_model
from .state import AgentState

BASE_SYSTEM = """You are a helpful AI assistant with memory across sessions.
When memory context is provided, use it to personalise your response.
Be concise, accurate, and reference prior knowledge naturally.
"""


def _get_llm():
    """Return a LangChain chat model based on env config."""
    return get_chat_llm(model=get_default_model(), temperature=0.7, max_tokens=1024)


def _extract_preferences(text: str) -> Dict[str, str]:
    """Detect simple preference statements."""
    prefs: Dict[str, str] = {}
    for match in re.finditer(
        r"(?:i (?:like|prefer|love|use|enjoy|dislike|hate|avoid)\s+(\w[\w\s]*?))[.,!?]",
        text,
        re.IGNORECASE,
    ):
        raw = match.group(0)
        value = match.group(1).strip()
        sentiment = "positive"
        if any(neg in raw.lower() for neg in ("dislike", "hate", "avoid")):
            sentiment = "negative"
        prefs[value] = sentiment
    return prefs


def _extract_profile_facts(text: str) -> Dict[str, str]:
    """Extract structured profile facts that should overwrite older values."""
    facts: Dict[str, str] = {}

    patterns = [
        ("name", r"\bmy name is ([A-Za-z][A-Za-z\s'-]{0,40})[.!?,]"),
        ("allergy", r"\bi(?:'m| am)? allergic to ([A-Za-z][A-Za-z\s-]{0,40})[.!?,]"),
        ("role", r"\bi(?:'m| am) (?:a|an) ([A-Za-z][A-Za-z\s-]{0,40})[.!?,]"),
    ]
    for key, pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            facts[key] = match.group(1).strip()

    correction = re.search(
        r"(?:actually|correction|sorry|i meant|à nhầm)[^.!?]*allergic to ([A-Za-z][A-Za-z\s-]{0,40})",
        text,
        re.IGNORECASE,
    )
    if correction:
        facts["allergy"] = correction.group(1).strip()

    fallback_correction = re.search(
        r"(?:not|không phải)\s+([A-Za-z][A-Za-z\s-]{0,40})[,.!?]\s*i(?:'m| am)? allergic to ([A-Za-z][A-Za-z\s-]{0,40})",
        text,
        re.IGNORECASE,
    )
    if fallback_correction:
        facts["allergy"] = fallback_correction.group(2).strip()

    return facts


def _detect_confusion(text: str) -> bool:
    confusion_words = [
        "confused",
        "confus",
        "don't understand",
        "not sure",
        "unclear",
        "what does",
        "what is",
        "what's",
        "explain",
    ]
    lowered = text.lower()
    return any(word in lowered for word in confusion_words)


def _detect_task_completion(text: str) -> bool:
    completion_patterns = (
        "it works",
        "working now",
        "fixed it",
        "i fixed it",
        "solved it",
        "done now",
        "that worked",
        "thanks, it works",
        "finished it",
    )
    lowered = text.lower()
    return any(pattern in lowered for pattern in completion_patterns)


def load_memory_node(
    state: AgentState,
    *,
    router: MemoryRouter,
    context_manager: ContextWindowManager,
) -> AgentState:
    """
    Query the appropriate memory backends and assemble the prompt.
    """
    session_id = state["session_id"]
    user_message = state["user_message"]
    use_memory = state.get("use_memory", True)

    memory_context = ""
    intent = "none"
    memory_hit = False

    if use_memory:
        intent = router.classify_intent(user_message).value
        memory_context = router.retrieve(session_id, user_message)
        memory_hit = bool(memory_context.strip())

    history = state.get("conversation_history", [])
    final_system, pruned_history, budget = context_manager.assemble(
        system_prompt=BASE_SYSTEM,
        short_term_turns=history,
        memory_context=memory_context,
    )

    return {
        **state,
        "memory_context": memory_context,
        "final_system_prompt": final_system,
        "conversation_history": pruned_history,
        "intent": intent,
        "memory_hit": memory_hit,
        "token_budget": budget.summary(),
    }


def call_llm_node(state: AgentState) -> AgentState:
    """Call the LLM with the assembled prompt and history."""
    llm = _get_llm()

    messages = [SystemMessage(content=state["final_system_prompt"])]
    for role, content in state.get("conversation_history", []):
        if role == "human":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=state["user_message"]))

    response = llm.invoke(messages)
    ai_text = response.content if hasattr(response, "content") else str(response)

    return {**state, "ai_response": ai_text}


def save_memory_node(
    state: AgentState,
    *,
    short_term: ShortTermMemory,
    long_term: LongTermMemory,
    episodic: EpisodicMemory,
    semantic: SemanticMemory,
) -> AgentState:
    """Persist new information from this turn into the memory backends."""
    if not state.get("use_memory", True):
        short_term.add_human(state["user_message"])
        short_term.add_ai(state["ai_response"])
        return state

    session_id = state["session_id"]
    user_msg = state["user_message"]
    ai_resp = state["ai_response"]

    short_term.add_human(user_msg)
    short_term.add_ai(ai_resp)

    prefs = _extract_preferences(user_msg)
    for key, sentiment in prefs.items():
        long_term.set_preference(session_id, key, sentiment)

    profile_facts = _extract_profile_facts(user_msg)
    for key, value in profile_facts.items():
        long_term.set_profile_fact(session_id, key, value)

    if _detect_confusion(user_msg):
        episodic.log(
            session_id=session_id,
            episode_type="confusion",
            content=user_msg[:200],
            metadata={"ai_response_snippet": ai_resp[:100]},
        )

    if _detect_task_completion(user_msg):
        episodic.log(
            session_id=session_id,
            episode_type="task_complete",
            content=user_msg[:200],
            metadata={"ai_response_snippet": ai_resp[:100]},
        )

    if len(ai_resp) > 50:
        semantic.add(
            content=ai_resp[:500],
            session_id=session_id,
            metadata={"query": user_msg[:100]},
        )

    history = list(state.get("conversation_history", []))
    history.append(("human", user_msg))
    history.append(("ai", ai_resp))

    return {**state, "conversation_history": history}


def route_after_llm(state: AgentState) -> str:
    """Conditional edge: always go to save_memory."""
    return "save_memory"
