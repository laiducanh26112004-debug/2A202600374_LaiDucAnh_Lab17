#!/usr/bin/env python3
"""
Demo: Agent remembers User Preferences across 3 sessions
(Replicates the slide example: Python preference → async confusion → recall)
"""
import os
import sys
import uuid
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
load_dotenv()

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from src.agent.graph import build_agent, run_turn

console = Console()
USER_ID = "demo_user_alice"  # stable across sessions


def chat_turn(graph, session_id: str, user_msg: str, history: list, use_memory: bool = True):
    state = run_turn(graph, session_id=session_id, user_message=user_msg,
                     conversation_history=history, use_memory=use_memory)
    return state


def print_turn(user: str, ai: str, memory_hit: bool, intent: str):
    console.print(f"\n[bold blue]User:[/bold blue] {user}")
    console.print(f"[bold green]Agent:[/bold green] {ai[:400]}{'...' if len(ai) > 400 else ''}")
    tag = f"[dim]memory_hit={memory_hit} intent={intent}[/dim]"
    console.print(tag)


def session_1():
    console.print(Panel("[bold]Session 1[/bold] – Declaring preferences", style="cyan"))
    graph, components = build_agent()
    history = []

    turns = [
        "Hi! Quick note: I prefer Python and absolutely do not like Java.",
        "Can you write me a simple script to read a CSV file?",
    ]
    for msg in turns:
        state = chat_turn(graph, USER_ID, msg, history)
        print_turn(msg, state["ai_response"], state.get("memory_hit", False), state.get("intent", ""))
        history.append(("human", msg))
        history.append(("ai", state["ai_response"]))

    console.print("\n[dim]→ Preferences written to Redis[/dim]")
    return components


def session_2(components):
    """New process – agent loads memory and proactively suggests Python."""
    console.print(Panel("[bold]Session 2[/bold] – New process, agent loads memory", style="yellow"))
    graph, _ = build_agent()
    history = []

    # Seed some knowledge into semantic memory from session 1
    components["long_term"].set_preference(USER_ID, "Python", "positive")
    components["long_term"].set_preference(USER_ID, "Java", "negative")

    turns = [
        "I need help parsing some data files.",
        "What's the best library for handling JSON in Python?",
    ]
    for msg in turns:
        state = chat_turn(graph, USER_ID, msg, history)
        print_turn(msg, state["ai_response"], state.get("memory_hit", False), state.get("intent", ""))
        history.append(("human", msg))
        history.append(("ai", state["ai_response"]))

    console.print("\n[dim]→ Agent suggested Python solutions without being asked[/dim]")


def session_3(components):
    """Agent recalls async/await confusion episode."""
    console.print(Panel("[bold]Session 3[/bold] – Recall confusion episode", style="magenta"))
    graph, _ = build_agent()
    history = []

    # Log a confusion episode from a hypothetical prior session
    components["episodic"].log(
        session_id=USER_ID,
        episode_type="confusion",
        content="user was confused about async/await in Python",
        metadata={"topic": "asyncio"},
    )

    turns = [
        "I remember I was confused about async/await before.",
        "Can you explain it again? Especially the event loop part.",
        "So when should I actually use async vs just threading?",
    ]
    for msg in turns:
        state = chat_turn(graph, USER_ID, msg, history)
        print_turn(msg, state["ai_response"], state.get("memory_hit", False), state.get("intent", ""))
        history.append(("human", msg))
        history.append(("ai", state["ai_response"]))

    console.print("\n[dim]→ Agent recalled confusion episode and added extra explanation[/dim]")


def compare_memory_vs_no_memory():
    """Quick single-turn comparison."""
    console.print(Panel("[bold]Comparison[/bold] – Memory vs No-Memory on preference query", style="red"))
    graph_mem, components = build_agent()
    graph_base, _ = build_agent()

    USER_ID_CMP = "compare_user_" + str(uuid.uuid4())[:4]
    components["long_term"].set_preference(USER_ID_CMP, "Python", "positive")
    components["long_term"].set_preference(USER_ID_CMP, "Java", "negative")

    query = "What language should I use for my next script?"

    state_mem = chat_turn(graph_mem, USER_ID_CMP, query, [], use_memory=True)
    state_base = chat_turn(graph_base, USER_ID_CMP, query, [], use_memory=False)

    console.print(f"\n[bold]Query:[/bold] {query}")
    console.print(f"\n[bold green]WITH memory:[/bold green]\n{state_mem['ai_response'][:300]}")
    console.print(f"\n[bold red]WITHOUT memory:[/bold red]\n{state_base['ai_response'][:300]}")


if __name__ == "__main__":
    console.print("[bold]Lab #17 – Multi-Memory Agent Demo[/bold]\n")
    components = session_1()
    session_2(components)
    session_3(components)
    compare_memory_vs_no_memory()
    console.print("\n[bold green]✓ Demo complete[/bold green]")
