#!/usr/bin/env python3
"""
Run the full benchmark: 10 conversations × 2 agent variants.
Outputs JSON report + PNG charts to ./data/reports/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
load_dotenv()

from src.benchmark import BenchmarkRunner, generate_report

if __name__ == "__main__":
    runner = BenchmarkRunner(evaluate=True)
    memory_metrics, baseline_metrics = runner.run()
    generate_report(memory_metrics, baseline_metrics, output_dir="./data/reports")
