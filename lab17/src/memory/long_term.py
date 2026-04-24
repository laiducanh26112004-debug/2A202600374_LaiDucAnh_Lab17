"""
Long-term memory backed by Redis or an in-memory fallback.
Stores persistent user preferences, structured profile facts, and free-form facts.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False


class _InMemoryFallback:
    """Simple dict-based fallback when Redis is not available."""

    def __init__(self) -> None:
        self._store: Dict[str, str] = {}

    def set(self, key: str, value: str, ex: Optional[int] = None) -> None:
        self._store[key] = value

    def get(self, key: str) -> Optional[str]:
        return self._store.get(key)

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def keys(self, pattern: str) -> List[str]:
        import fnmatch
        return [k for k in self._store if fnmatch.fnmatch(k, pattern)]

    def ping(self) -> bool:
        return True


class LongTermMemory:
    """
    Redis-backed key-value store for persistent user knowledge.

    Schema:
        {prefix}{session_id}:preferences -> JSON dict of user preferences
        {prefix}{session_id}:profile -> JSON dict of structured profile facts
        {prefix}{session_id}:facts -> JSON list of fact strings

    Priority level: 2
    """

    PRIORITY = 2

    def __init__(
        self,
        redis_url: Optional[str] = None,
        prefix: Optional[str] = None,
        ttl_seconds: int = 60 * 60 * 24 * 30,
    ) -> None:
        self.prefix = prefix or os.getenv("REDIS_PREFIX", "lab17:memory:")
        self.ttl = ttl_seconds

        if REDIS_AVAILABLE:
            try:
                url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379")
                self._client = redis.from_url(url, decode_responses=True)
                self._client.ping()
            except Exception as exc:
                print(f"[LongTermMemory] Redis unavailable ({exc}). Using in-memory fallback.")
                self._client = _InMemoryFallback()
        else:
            print("[LongTermMemory] redis package not installed. Using in-memory fallback.")
            self._client = _InMemoryFallback()

    def _pkey(self, session_id: str, kind: str) -> str:
        return f"{self.prefix}{session_id}:{kind}"

    def set_preference(self, session_id: str, key: str, value: Any) -> None:
        pkey = self._pkey(session_id, "preferences")
        raw = self._client.get(pkey)
        prefs: Dict[str, Any] = json.loads(raw) if raw else {}
        prefs[key] = value
        prefs["_updated_at"] = time.time()
        self._client.set(pkey, json.dumps(prefs), ex=self.ttl)

    def get_preferences(self, session_id: str) -> Dict[str, Any]:
        pkey = self._pkey(session_id, "preferences")
        raw = self._client.get(pkey)
        return json.loads(raw) if raw else {}

    def get_preference(self, session_id: str, key: str, default: Any = None) -> Any:
        return self.get_preferences(session_id).get(key, default)

    def set_profile_fact(self, session_id: str, key: str, value: Any) -> None:
        """Overwrite older values for the same fact key to avoid contradictions."""
        pkey = self._pkey(session_id, "profile")
        raw = self._client.get(pkey)
        profile: Dict[str, Any] = json.loads(raw) if raw else {}
        profile[key] = value
        profile["_updated_at"] = time.time()
        self._client.set(pkey, json.dumps(profile), ex=self.ttl)

    def get_profile(self, session_id: str) -> Dict[str, Any]:
        pkey = self._pkey(session_id, "profile")
        raw = self._client.get(pkey)
        return json.loads(raw) if raw else {}

    def get_profile_fact(self, session_id: str, key: str, default: Any = None) -> Any:
        return self.get_profile(session_id).get(key, default)

    def add_fact(self, session_id: str, fact: str) -> None:
        pkey = self._pkey(session_id, "facts")
        raw = self._client.get(pkey)
        facts: List[Dict[str, Any]] = json.loads(raw) if raw else []
        facts.append({"fact": fact, "ts": time.time()})
        self._client.set(pkey, json.dumps(facts), ex=self.ttl)

    def get_facts(self, session_id: str) -> List[str]:
        pkey = self._pkey(session_id, "facts")
        raw = self._client.get(pkey)
        if not raw:
            return []
        return [entry["fact"] for entry in json.loads(raw)]

    def load_all(self, session_id: str) -> Dict[str, Any]:
        return {
            "preferences": self.get_preferences(session_id),
            "profile": self.get_profile(session_id),
            "facts": self.get_facts(session_id),
        }

    def format_for_context(self, session_id: str) -> str:
        """Return a compact string suitable for injection into the system prompt."""
        data = self.load_all(session_id)
        lines = []
        if data["preferences"]:
            prefs = {k: v for k, v in data["preferences"].items() if not k.startswith("_")}
            if prefs:
                lines.append("User Preferences: " + json.dumps(prefs))
        if data["profile"]:
            profile = {k: v for k, v in data["profile"].items() if not k.startswith("_")}
            if profile:
                lines.append("User Profile: " + json.dumps(profile))
        if data["facts"]:
            lines.append("Known Facts: " + "; ".join(data["facts"]))
        return "\n".join(lines)

    def clear(self, session_id: str) -> None:
        for kind in ("preferences", "profile", "facts"):
            self._client.delete(self._pkey(session_id, kind))

    def __repr__(self) -> str:
        return f"LongTermMemory(prefix={self.prefix!r})"
