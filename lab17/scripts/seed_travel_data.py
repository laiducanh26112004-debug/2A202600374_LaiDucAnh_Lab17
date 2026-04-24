#!/usr/bin/env python3
"""Seed FAISS semantic memory with mock travel documents."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.memory.semantic import SemanticMemory
from src.tools import load_mock_travel_tools


def main() -> None:
    tools = load_mock_travel_tools()
    semantic = SemanticMemory()

    count = 0
    for item in tools.build_semantic_documents():
        semantic.add(item["content"], session_id="global", metadata=item["metadata"])
        count += 1

    print(f"Seeded {count} mock travel documents into semantic memory ({semantic!r}).")


if __name__ == "__main__":
    main()
