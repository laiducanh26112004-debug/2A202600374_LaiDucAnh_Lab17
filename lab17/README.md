# Lab #17 - Multi-Memory Agent with LangGraph

> **Course:** AICB · Ngày 17 · Tuần 4 · VinUniversity  
> **Goal:** Build a production-ready Multi-Memory Agent using LangGraph with 4 memory backends, intelligent routing, context window management, FAISS-backed semantic retrieval, and a full benchmark suite.

---

## Architecture

```text
User Message
    |
    v
+------------------------------------------------------+
|                  LangGraph Graph                     |
|                                                      |
|  load_memory --> call_llm --> save_memory --> END    |
|       |                         |                    |
|   MemoryRouter              Persist backends         |
|   ContextWindowMgr                                   |
+------------------------------------------------------+
    |                                   |
    v                                   v
+------------------------------------------------------+
|               Memory Stack (4 levels)                |
|                                                      |
|  P1  ShortTermMemory  --> ConversationBufferMemory   |
|  P2  LongTermMemory   --> Redis / KV profile store   |
|  P3  EpisodicMemory   --> JSON/JSONL append log      |
|  P4  SemanticMemory   --> FAISS vector store         |
+------------------------------------------------------+
```

### Memory Router - Query Intent Classification

| Intent | Memory Sources | Example Query |
|---|---|---|
| `user_preference` | LongTermMemory | "I prefer early morning flights" |
| `factual_recall` | SemanticMemory (FAISS) | "What is the weather in BKK on 2026-04-26?" |
| `experience_recall` | EpisodicMemory | "Remember my previous booking issue?" |
| `mixed` | All sources | General follow-up queries |

### Context Window Management - 4-Level Eviction Hierarchy

When the token budget is exceeded, content is evicted in this order:

```text
Evicted first --> P4 Semantic snippets
                  P3 Episodic episodes
                  P2 Long-term facts (preferences kept)
Evicted last  --> P1 Short-term turns (oldest first)
```

---

## Step-By-Step Setup

### 1. Install dependencies

```bash
cd lab17
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Set at least these variables in `.env`:

```env
GROQ_API_KEY=...
LLM_MODEL=qwen/qwen3-32b
BENCHMARK_EVAL_MODEL=openai/gpt-oss-120b
BENCHMARK_EVAL_BASE_URL=https://api.groq.com/openai/v1
FAISS_PERSIST_DIR=./data/faiss
FAISS_EMBEDDING_DIM=128
```

### 3. (Optional) Start Redis

```bash
docker run -d -p 6379:6379 redis:alpine
```

Without Redis, long-term memory falls back to an in-memory store.

### 4. Seed the mock travel dataset into FAISS

```bash
python scripts/seed_travel_data.py
```

### 5. Run the travel tools demo

```bash
python scripts/travel_tools_demo.py
```

### 6. Run interactive chat

```bash
python scripts/chat.py
```

Examples:

```bash
SESSION_ID=my_session python scripts/chat.py
USE_MEMORY=false python scripts/chat.py
```

### 7. Run the benchmark

```bash
python scripts/run_benchmark.py
```

Generated outputs:
- `data/reports/benchmark_report.json`
- `data/reports/benchmark_charts.png`

### 8. Run tests

```bash
pytest tests/ -v
```

---

## Groq Rate Limits

The app now applies client-side throttling for Groq-backed models before each request.
This protects chat, memory routing fallback, and benchmark evaluation from exceeding your account limits.

Default limits:

```env
GROQ_ENABLE_RATE_LIMIT=true
GROQ_REQUESTS_PER_MINUTE=60
GROQ_REQUESTS_PER_DAY=1000
GROQ_TOKENS_PER_MINUTE=6000
GROQ_TOKENS_PER_DAY=500000
```

Behavior:
- minute limits: the app waits automatically until the rolling 60-second window is safe
- day limits: the app raises a clear error instead of sleeping until the next day
- usage state is persisted locally in `./data/rate_limits/groq_usage.json`
## Mock Travel Data and Tools

The repository includes offline mock travel data for:
- flights
- weather
- ticket prices
- airport local time / time zones

Files and modules:
- `data/mock_travel/travel_data.json`
- `src/tools/travel.py`
- `scripts/seed_travel_data.py`
- `scripts/travel_tools_demo.py`

Available travel tools:
- `search_flights(origin, destination, date, max_price_usd=None, cabin=None)`
- `get_weather(airport_code, date)`
- `get_fare_snapshot(origin, destination, date)`
- `get_local_time(airport_code)`
- `summarize_trip_options(origin, destination, date)`

Semantic retrieval prefers FAISS with local deterministic embeddings so it can run without an external embedding API.

---

## Benchmark Design

The benchmark is tied directly to the travel dataset.

Key guarantees:
- Both benchmarked agent systems use the same agent LLM: `LLM_MODEL`
- The only difference between systems is memory on/off
- Benchmark evaluator uses `openai/gpt-oss-120b` via Groq API
- Benchmark report includes both input and output for every turn

Travel-domain benchmark topics include:
- flight recommendation
- fare comparison
- weather-aware advice
- local time / time zone reasoning
- conflict updates and user preferences
- noisy context with token-budget pressure

See [BENCHMARK.md](d:\BAI_TAP\code\vinvuong\lab17\BENCHMARK.md) for the full benchmark matrix and expected outputs.

---

## Project Structure

```text
lab17/
|-- src/
|   |-- agent/
|   |-- benchmark/
|   |-- memory/
|   |-- tools/
|   `-- llm.py
|-- scripts/
|   |-- chat.py
|   |-- demo.py
|   |-- run_benchmark.py
|   |-- seed_travel_data.py
|   `-- travel_tools_demo.py
|-- data/
|   |-- faiss/
|   |-- mock_travel/
|   |-- episodic_log.jsonl
|   `-- reports/
|-- tests/
|   |-- test_agent.py
|   |-- test_memory.py
|   `-- test_travel_tools.py
|-- BENCHMARK.md
|-- README.md
|-- requirements.txt
`-- .env.example
```

---

## Benchmark Metrics

| Metric | Description |
|---|---|
| **Response Relevance** | 0-1 score: how on-topic is the AI response? |
| **Context Utilisation** | 0-1 score: did the agent use injected memory? |
| **Token Efficiency** | useful tokens / total tokens in context window |
| **Memory Hit Rate** | % of turns where memory was retrieved |
| **Avg Latency (ms)** | wall-clock time per turn including memory ops |

---

## Supported LLM Configuration

| Purpose | Model |
|---|---|
| Agent model for both benchmarked systems | `qwen/qwen3-32b` |
| Benchmark evaluator model | `openai/gpt-oss-120b` |

Both models are configured through Groq's OpenAI-compatible API.

---

## Privacy and Limitations

### Privacy Risks

- The most sensitive memory is long-term profile data because it can store persistent user facts such as name or allergy information.
- Episodic memory can also become sensitive because it records past struggles, outcomes, or workflow details that may reveal personal behavior over time.
- Semantic retrieval is risky when irrelevant chunks are retrieved and injected into the prompt, because stale or unrelated context can leak into a later answer.

### Operational Safeguards

- Long-term memory uses a TTL in `src/memory/long_term.py`.
- Deletion must happen across every backend: long-term profile/preferences/facts, episodic JSONL entries, and FAISS semantic data.
- In a production system, explicit user consent should be required before storing persistent profile memory.

### Current Technical Limitations

- Profile extraction is heuristic, so complex user corrections can still be missed.
- FAISS embeddings here are deterministic local hash embeddings; they are practical for offline demos but weaker than production-grade embedding models.
- The benchmark report is detailed and stores turn-level input/output, but pass/fail interpretation is still based on score summaries and expected-output review.

---

## Deliverables Checklist

- [x] **4 memory backends**: short-term, long-term, episodic, semantic
- [x] **Memory router**: heuristic + LLM-fallback intent classification
- [x] **Context window management**: auto-trim + 4-level priority eviction
- [x] **Benchmark**: 10 multi-turn travel-domain conversations with turn-level input/output
- [x] **BENCHMARK.md**: rubric-facing benchmark plan, coverage matrix, expected outputs
- [x] **Mock travel data**: flights, weather, fares, local time data
- [x] **FAISS semantic retrieval**: seeded from the mock travel dataset
- [x] **Privacy/limitations reflection**: documented in this README
- [x] **JSON report + PNG charts**

