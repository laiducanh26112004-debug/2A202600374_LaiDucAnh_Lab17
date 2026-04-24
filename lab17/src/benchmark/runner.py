"""
Benchmark runner orchestrates all travel-domain conversations
against both agent variants (with/without memory).
"""
from __future__ import annotations

import time
import uuid
from typing import List, Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from ..agent.graph import build_agent, run_turn
from ..llm import get_default_evaluator_model, get_default_model
from ..memory.semantic import SemanticMemory
from ..tools import load_mock_travel_tools
from .conversations import BENCHMARK_CONVERSATIONS
from .metrics import BenchmarkMetrics, ConversationResult, TurnResult
from .evaluator import evaluate_turn

console = Console()


class BenchmarkRunner:
    def __init__(
        self,
        conversations: Optional[List[dict]] = None,
        evaluate: bool = True,
    ) -> None:
        self.conversations = conversations or BENCHMARK_CONVERSATIONS
        self.evaluate = evaluate
        self.agent_model = get_default_model()
        self.evaluator_model = get_default_evaluator_model()

    def run(self) -> tuple[BenchmarkMetrics, BenchmarkMetrics]:
        console.print("\n[bold cyan]Travel Benchmark[/bold cyan]")
        console.print(f"Running {len(self.conversations)} conversations x 2 variants")
        console.print(f"Agent model (both variants): {self.agent_model}")
        console.print(f"Evaluator model: {self.evaluator_model}\n")

        memory_results = BenchmarkMetrics(
            label="with_memory",
            agent_model=self.agent_model,
            evaluator_model=self.evaluator_model,
        )
        baseline_results = BenchmarkMetrics(
            label="without_memory",
            agent_model=self.agent_model,
            evaluator_model=self.evaluator_model,
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Running benchmark...", total=len(self.conversations) * 2)

            for conv in self.conversations:
                progress.update(task, description=f"[green]WITH memory[/green] - {conv['name']}")
                mem_result = self._run_conversation(conv, use_memory=True)
                memory_results.conversations.append(mem_result)
                progress.advance(task)

                progress.update(task, description=f"[red]NO memory[/red] - {conv['name']}")
                base_result = self._run_conversation(conv, use_memory=False)
                baseline_results.conversations.append(base_result)
                progress.advance(task)

        return memory_results, baseline_results

    def _run_conversation(self, conv: dict, use_memory: bool) -> ConversationResult:
        graph, components = build_agent()
        self._seed_travel_documents(components["semantic"])

        session_id = str(uuid.uuid4())[:8]
        history = []
        result = ConversationResult(
            conversation_id=conv["id"],
            conversation_name=conv["name"],
            use_memory=use_memory,
        )

        for idx, user_msg in enumerate(conv["turns"]):
            t0 = time.perf_counter()
            try:
                state = run_turn(
                    graph,
                    session_id=session_id,
                    user_message=user_msg,
                    conversation_history=history,
                    use_memory=use_memory,
                )
                ai_response = state.get("ai_response", "")
                memory_hit = state.get("memory_hit", False)
                intent = state.get("intent", "none")
                budget = state.get("token_budget", {})
                memory_context = state.get("memory_context", "")
            except Exception as exc:
                console.print(f"  [red]Turn failed:[/red] {exc}")
                ai_response = ""
                memory_hit = False
                intent = "none"
                budget = {}
                memory_context = ""

            latency_ms = (time.perf_counter() - t0) * 1000
            used = budget.get("__used__", 1)
            st_tokens = budget.get("short_term", 0)
            efficiency = min(1.0, st_tokens / max(used, 1))

            turn = TurnResult(
                conversation_id=conv["id"],
                turn_index=idx,
                user_message=user_msg,
                ai_response=ai_response,
                use_memory=use_memory,
                latency_ms=latency_ms,
                memory_hit=memory_hit,
                intent_classified=intent,
                token_budget=budget,
                token_efficiency=efficiency,
            )

            if self.evaluate:
                turn = evaluate_turn(turn, memory_context)

            result.turns.append(turn)
            history.append(("human", user_msg))
            history.append(("ai", ai_response))

        return result

    def _seed_travel_documents(self, semantic: SemanticMemory) -> None:
        tools = load_mock_travel_tools()
        semantic.clear()
        for item in tools.build_semantic_documents():
            semantic.add(item["content"], session_id="global", metadata=item["metadata"])
