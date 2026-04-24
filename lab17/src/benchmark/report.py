"""
Report generator produces:
1. Console table
2. JSON report file
3. PNG charts
"""
from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .metrics import BenchmarkMetrics

console = Console()


def generate_report(
    memory_metrics: BenchmarkMetrics,
    baseline_metrics: BenchmarkMetrics,
    output_dir: str = "./data/reports",
) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    _print_console_table(memory_metrics, baseline_metrics)
    _save_json(memory_metrics, baseline_metrics, output_dir)
    _save_charts(memory_metrics, baseline_metrics, output_dir)
    console.print(f"\n[bold green]Reports saved to {output_dir}/[/bold green]")


def _print_console_table(m: BenchmarkMetrics, b: BenchmarkMetrics) -> None:
    console.print("\n[bold]Benchmark Results Summary[/bold]\n")
    console.print(f"Agent model (same for both variants): [cyan]{m.agent_model}[/cyan]")
    console.print(f"Evaluator model: [cyan]{m.evaluator_model}[/cyan]\n")

    table = Table(show_header=True, header_style="bold magenta", show_lines=True)
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("With Memory", justify="right")
    table.add_column("Without Memory", justify="right")
    table.add_column("Delta", justify="right")

    metrics = [
        ("Avg Relevance Score", m.avg_relevance, b.avg_relevance, True),
        ("Avg Context Utilisation", m.avg_context_util, b.avg_context_util, True),
        ("Avg Token Efficiency", m.avg_token_efficiency, b.avg_token_efficiency, True),
        ("Avg Memory Hit Rate", m.avg_memory_hit_rate, b.avg_memory_hit_rate, True),
        ("Avg Latency (ms)", m.avg_latency_ms, b.avg_latency_ms, False),
        ("Total Tokens Used", m.total_tokens, b.total_tokens, False),
    ]

    for name, mv, bv, higher_is_better in metrics:
        delta = mv - bv
        if isinstance(mv, float):
            mv_str = f"{mv:.4f}"
            bv_str = f"{bv:.4f}"
            d_str = f"{delta:+.4f}"
        else:
            mv_str = str(mv)
            bv_str = str(bv)
            d_str = f"{delta:+d}"

        color = "green" if (delta > 0) == higher_is_better else "red"
        table.add_row(name, mv_str, bv_str, f"[{color}]{d_str}[/{color}]")

    console.print(table)


def _save_json(m: BenchmarkMetrics, b: BenchmarkMetrics, output_dir: str) -> None:
    report = {
        "metadata": {
            "agent_model": m.agent_model,
            "agent_model_same_for_both_variants": m.agent_model == b.agent_model,
            "evaluator_model": m.evaluator_model,
            "travel_data_source": "data/mock_travel/travel_data.json",
        },
        "with_memory": m.to_dict(),
        "without_memory": b.to_dict(),
        "summary": {
            "relevance_improvement": round(m.avg_relevance - b.avg_relevance, 4),
            "context_util_improvement": round(m.avg_context_util - b.avg_context_util, 4),
            "token_efficiency_improvement": round(m.avg_token_efficiency - b.avg_token_efficiency, 4),
            "latency_overhead_ms": round(m.avg_latency_ms - b.avg_latency_ms, 2),
        },
    }
    path = Path(output_dir) / "benchmark_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"  JSON: {path}")


def _save_charts(m: BenchmarkMetrics, b: BenchmarkMetrics, output_dir: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        console.print("  [yellow]matplotlib not installed - skipping charts[/yellow]")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Travel Memory Agent Benchmark", fontsize=14, fontweight="bold")

    conv_names = [c.conversation_name[:20] + "..." if len(c.conversation_name) > 20 else c.conversation_name
                  for c in m.conversations]
    x = np.arange(len(conv_names))
    width = 0.35

    ax = axes[0]
    ax.bar(x - width / 2, [c.avg_relevance for c in m.conversations], width, label="With Memory", color="#4CAF50")
    ax.bar(x + width / 2, [c.avg_relevance for c in b.conversations], width, label="Without Memory", color="#F44336")
    ax.set_title("Response Relevance")
    ax.set_xticks(x)
    ax.set_xticklabels(conv_names, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.set_ylabel("Score")

    ax = axes[1]
    ax.bar(x - width / 2, [c.avg_context_util for c in m.conversations], width, label="With Memory", color="#2196F3")
    ax.bar(x + width / 2, [c.avg_context_util for c in b.conversations], width, label="Without Memory", color="#FF9800")
    ax.set_title("Context Utilisation")
    ax.set_xticks(x)
    ax.set_xticklabels(conv_names, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.legend()

    ax = axes[2]
    ax.bar(x - width / 2, [c.avg_token_efficiency for c in m.conversations], width, label="With Memory", color="#9C27B0")
    ax.bar(x + width / 2, [c.avg_token_efficiency for c in b.conversations], width, label="Without Memory", color="#607D8B")
    ax.set_title("Token Efficiency")
    ax.set_xticks(x)
    ax.set_xticklabels(conv_names, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.legend()

    plt.tight_layout()
    path = Path(output_dir) / "benchmark_charts.png"
    plt.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close()
    console.print(f"  Chart: {path}")
