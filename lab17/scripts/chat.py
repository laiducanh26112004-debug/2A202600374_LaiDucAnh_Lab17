#!/usr/bin/env python3
"""
Interactive REPL for testing the Multi-Memory Agent.
"""
import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
load_dotenv()

from rich.console import Console
from src.agent.graph import build_agent, run_turn

console = Console()


def main():
    session_id = os.getenv("SESSION_ID", str(uuid.uuid4())[:8])
    use_memory = os.getenv("USE_MEMORY", "true").lower() == "true"

    console.print(f"[bold]Multi-Memory Agent REPL[/bold]")
    console.print(f"session_id: [cyan]{session_id}[/cyan]  use_memory: [cyan]{use_memory}[/cyan]")
    console.print("Type [bold]exit[/bold] to quit.\n")

    graph, _ = build_agent()
    history = []

    while True:
        try:
            user_msg = console.input("[bold blue]You:[/bold blue] ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if user_msg.lower() in ("exit", "quit", "q"):
            break
        if not user_msg:
            continue

        try:
            state = run_turn(graph, session_id=session_id, user_message=user_msg,
                             conversation_history=history, use_memory=use_memory)
            ai_resp = state["ai_response"]
            memory_hit = state.get("memory_hit", False)
            intent = state.get("intent", "none")
            budget = state.get("token_budget", {})

            console.print(f"\n[bold green]Agent:[/bold green] {ai_resp}")
            console.print(
                f"[dim]intent={intent}  memory_hit={memory_hit}  "
                f"tokens_used={budget.get('__used__', '?')}[/dim]\n"
            )

            history.append(("human", user_msg))
            history.append(("ai", ai_resp))
        except Exception as exc:
            console.print(f"[red]Error:[/red] {exc}")


if __name__ == "__main__":
    main()
