"""
Episodic Memory – JSON/JSONL append-only log
Stores past interaction episodes: events, confusion moments, task outcomes.
Each episode is one JSON object per line for easy streaming / grep.

Priority level: 3
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


class Episode:
    def __init__(
        self,
        session_id: str,
        episode_type: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        episode_id: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        self.episode_id = episode_id or str(uuid.uuid4())[:8]
        self.session_id = session_id
        self.episode_type = episode_type   # e.g. "confusion", "task_complete", "preference"
        self.content = content
        self.metadata = metadata or {}
        self.timestamp = timestamp or time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "session_id": self.session_id,
            "episode_type": self.episode_type,
            "content": self.content,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Episode":
        return cls(
            session_id=d["session_id"],
            episode_type=d["episode_type"],
            content=d["content"],
            metadata=d.get("metadata", {}),
            episode_id=d.get("episode_id"),
            timestamp=d.get("timestamp"),
        )

    def __repr__(self) -> str:
        return f"Episode({self.episode_type!r}, session={self.session_id!r})"


class EpisodicMemory:
    """
    Append-only JSONL log of episodes.
    Supports filtering by session_id, episode_type, and keyword search.

    Priority level: 3
    """

    PRIORITY = 3

    def __init__(self, log_path: Optional[str] = None) -> None:
        path = log_path or os.getenv("EPISODIC_LOG_PATH", "./data/episodic_log.jsonl")
        self.log_path = Path(path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            self.log_path.touch()

    # ── Write ──────────────────────────────────────────────────────────────────

    def log(
        self,
        session_id: str,
        episode_type: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Episode:
        ep = Episode(session_id=session_id, episode_type=episode_type,
                     content=content, metadata=metadata)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ep.to_dict()) + "\n")
        return ep

    # ── Read ───────────────────────────────────────────────────────────────────

    def _all_episodes(self) -> List[Episode]:
        episodes: List[Episode] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        episodes.append(Episode.from_dict(json.loads(line)))
                    except json.JSONDecodeError:
                        pass
        return episodes

    def get_by_session(self, session_id: str) -> List[Episode]:
        return [e for e in self._all_episodes() if e.session_id == session_id]

    def get_by_type(self, episode_type: str, session_id: Optional[str] = None) -> List[Episode]:
        eps = self._all_episodes()
        eps = [e for e in eps if e.episode_type == episode_type]
        if session_id:
            eps = [e for e in eps if e.session_id == session_id]
        return eps

    def search(self, keyword: str, session_id: Optional[str] = None) -> List[Episode]:
        kw = keyword.lower()
        eps = self._all_episodes()
        if session_id:
            eps = [e for e in eps if e.session_id == session_id]
        return [e for e in eps if kw in e.content.lower()]

    def recent(self, n: int = 5, session_id: Optional[str] = None) -> List[Episode]:
        eps = self._all_episodes()
        if session_id:
            eps = [e for e in eps if e.session_id == session_id]
        return sorted(eps, key=lambda e: e.timestamp, reverse=True)[:n]

    # ── Format for context ─────────────────────────────────────────────────────

    def format_for_context(self, session_id: str, max_episodes: int = 5) -> str:
        eps = self.recent(max_episodes, session_id=session_id)
        if not eps:
            return ""
        lines = ["Past Episodes:"]
        for ep in reversed(eps):
            lines.append(f"  [{ep.episode_type}] {ep.content}")
        return "\n".join(lines)

    def clear(self) -> None:
        self.log_path.write_text("")

    def __repr__(self) -> str:
        return f"EpisodicMemory(path={str(self.log_path)!r})"
