from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


DEFAULT_LLM_MODEL = "qwen/qwen3-32b"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_EVALUATOR_MODEL = "openai/gpt-oss-120b"
RATE_LIMIT_STATE_PATH = Path(os.getenv("GROQ_RATE_LIMIT_STATE", "./data/rate_limits/groq_usage.json"))

try:
    import tiktoken
    _token_encoder = tiktoken.get_encoding("cl100k_base")
except ImportError:
    _token_encoder = None


class GroqRateLimiter:
    _instance: Optional["GroqRateLimiter"] = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self.requests_per_minute = int(os.getenv("GROQ_REQUESTS_PER_MINUTE", "60"))
        self.requests_per_day = int(os.getenv("GROQ_REQUESTS_PER_DAY", "1000"))
        self.tokens_per_minute = int(os.getenv("GROQ_TOKENS_PER_MINUTE", "6000"))
        self.tokens_per_day = int(os.getenv("GROQ_TOKENS_PER_DAY", "500000"))
        self.enabled = os.getenv("GROQ_ENABLE_RATE_LIMIT", "true").lower() == "true"

        self._lock = threading.Lock()
        self._minute_requests: deque[float] = deque()
        self._minute_tokens: deque[tuple[float, int]] = deque()
        self._day_key = self._current_day_key()
        self._day_requests = 0
        self._day_tokens = 0

        RATE_LIMIT_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._load_state()

    @classmethod
    def get(cls) -> "GroqRateLimiter":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def acquire(self, estimated_tokens: int) -> None:
        if not self.enabled:
            return

        while True:
            with self._lock:
                self._roll_windows()

                if self._day_requests + 1 > self.requests_per_day:
                    raise RuntimeError(
                        f"Groq daily request limit would be exceeded ({self.requests_per_day}/day)."
                    )
                if self._day_tokens + estimated_tokens > self.tokens_per_day:
                    raise RuntimeError(
                        f"Groq daily token limit would be exceeded ({self.tokens_per_day}/day)."
                    )

                minute_requests = len(self._minute_requests)
                minute_tokens = sum(tokens for _, tokens in self._minute_tokens)
                requests_ok = minute_requests + 1 <= self.requests_per_minute
                tokens_ok = minute_tokens + estimated_tokens <= self.tokens_per_minute

                if requests_ok and tokens_ok:
                    now = time.time()
                    self._minute_requests.append(now)
                    self._minute_tokens.append((now, estimated_tokens))
                    self._day_requests += 1
                    self._day_tokens += estimated_tokens
                    self._save_state()
                    return

                wait_for_request = 0.0
                wait_for_tokens = 0.0
                if not requests_ok and self._minute_requests:
                    wait_for_request = max(0.0, 60 - (time.time() - self._minute_requests[0]))
                if not tokens_ok and self._minute_tokens:
                    wait_for_tokens = max(0.0, 60 - (time.time() - self._minute_tokens[0][0]))
                sleep_for = max(wait_for_request, wait_for_tokens, 0.5)

            time.sleep(sleep_for)

    def _roll_windows(self) -> None:
        now = time.time()
        while self._minute_requests and now - self._minute_requests[0] >= 60:
            self._minute_requests.popleft()
        while self._minute_tokens and now - self._minute_tokens[0][0] >= 60:
            self._minute_tokens.popleft()

        current_day = self._current_day_key()
        if current_day != self._day_key:
            self._day_key = current_day
            self._day_requests = 0
            self._day_tokens = 0
            self._save_state()

    def _current_day_key(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _load_state(self) -> None:
        if not RATE_LIMIT_STATE_PATH.exists():
            return
        try:
            payload = json.loads(RATE_LIMIT_STATE_PATH.read_text(encoding="utf-8-sig"))
        except Exception:
            return

        if payload.get("day_key") == self._day_key:
            self._day_requests = int(payload.get("day_requests", 0))
            self._day_tokens = int(payload.get("day_tokens", 0))

    def _save_state(self) -> None:
        payload = {
            "day_key": self._day_key,
            "day_requests": self._day_requests,
            "day_tokens": self._day_tokens,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        RATE_LIMIT_STATE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class RateLimitedChatModel:
    def __init__(self, llm: Any, *, model: str, max_tokens: int) -> None:
        self._llm = llm
        self._model = model
        self._max_tokens = max_tokens
        self._limiter = GroqRateLimiter.get()

    def invoke(self, input: Any, *args: Any, **kwargs: Any) -> Any:
        estimated_tokens = estimate_request_tokens(input, self._max_tokens)
        self._limiter.acquire(estimated_tokens)
        return self._llm.invoke(input, *args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._llm, item)


def get_default_model() -> str:
    return os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)


def get_default_evaluator_model() -> str:
    return os.getenv("BENCHMARK_EVAL_MODEL", DEFAULT_EVALUATOR_MODEL)


def _is_anthropic_model(model: str) -> bool:
    return model.startswith("claude")


def _is_groq_model(model: str) -> bool:
    groq_prefixes = ("qwen/", "openai/gpt-oss", "llama", "mixtral", "gemma")
    return model.startswith(groq_prefixes)


def estimate_request_tokens(payload: Any, max_output_tokens: int) -> int:
    text = _flatten_payload(payload)
    input_tokens = _estimate_text_tokens(text)
    return input_tokens + max_output_tokens


def _flatten_payload(payload: Any) -> str:
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, list):
        return "\n".join(_flatten_payload(item) for item in payload)
    if isinstance(payload, tuple):
        return "\n".join(_flatten_payload(item) for item in payload)
    if isinstance(payload, dict):
        return " ".join(_flatten_payload(value) for value in payload.values())

    content = getattr(payload, "content", None)
    if content is not None:
        return _flatten_payload(content)

    text = getattr(payload, "text", None)
    if text is not None:
        return str(text)

    return str(payload)


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    if _token_encoder is not None:
        return len(_token_encoder.encode(text))
    return max(1, len(text.split()) * 4 // 3)


def get_chat_llm(
    *,
    temperature: float,
    max_tokens: int,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
):
    """Return a chat model using the configured provider."""
    selected_model = model or get_default_model()

    if _is_anthropic_model(selected_model):
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=selected_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    from langchain_openai import ChatOpenAI

    kwargs = {
        "model": selected_model,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    llm_base_url = base_url or os.getenv("LLM_BASE_URL")
    llm_api_key = api_key or os.getenv("LLM_API_KEY")

    if _is_groq_model(selected_model):
        kwargs["base_url"] = llm_base_url or os.getenv("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL)
        resolved_api_key = llm_api_key or os.getenv("GROQ_API_KEY")
        if resolved_api_key:
            kwargs["api_key"] = resolved_api_key
    else:
        if llm_base_url:
            kwargs["base_url"] = llm_base_url
        if llm_api_key:
            kwargs["api_key"] = llm_api_key

    llm = ChatOpenAI(**kwargs)
    if _is_groq_model(selected_model):
        return RateLimitedChatModel(llm, model=selected_model, max_tokens=max_tokens)
    return llm
