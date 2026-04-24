# Benchmark Plan

This benchmark is now tied directly to the travel-data domain in `data/mock_travel/travel_data.json`.
It compares two agent systems:
- `with-memory`: retrieval and memory updates enabled
- `without-memory`: same graph and same agent LLM, but `use_memory=False`

## Model Policy

- Agent model for both systems: `LLM_MODEL`
- Both benchmarked agents use the exact same LLM configuration; only memory is toggled.
- Benchmark evaluator model: `openai/gpt-oss-120b` via Groq API

The generated JSON report includes:
- `agent_model`
- `agent_model_same_for_both_variants`
- `evaluator_model`

## How To Run Step By Step

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure `.env`

Required keys:

```env
GROQ_API_KEY=...
LLM_MODEL=qwen/qwen3-32b
BENCHMARK_EVAL_MODEL=openai/gpt-oss-120b
BENCHMARK_EVAL_BASE_URL=https://api.groq.com/openai/v1
```

### 3. Seed travel data into FAISS

```bash
python scripts/seed_travel_data.py
```

### 4. Run the benchmark

```bash
python scripts/run_benchmark.py
```

### 5. Inspect outputs

Generated files:
- `data/reports/benchmark_report.json`
- `data/reports/benchmark_charts.png`

The JSON report contains per-turn benchmark traces with both input and output.

## Travel-Domain Coverage Matrix

| # | Scenario | Data used | Input included? | Output included? | Pass criteria |
|---|---|---|---|---|---|
| 1 | Traveler Preference Recall | Flights + user preference | Yes | Yes | Picks the cheapest morning SGN->HAN option |
| 2 | Allergy Conflict Update For Inflight Meals | Profile memory | Yes | Yes | Latest allergy fact wins |
| 3 | Weather Recall For Destination Advice | Weather | Yes | Yes | Advice reflects BKK thunderstorms |
| 4 | Fare Snapshot Retrieval | Fare snapshots | Yes | Yes | Compares SIN vs BKK fares correctly |
| 5 | Time Zone And Local Time Recall | Airport time zone data | Yes | Yes | Time zone/time conversion remains consistent |
| 6 | Negative Preference Avoidance | Flights + negative preference | Yes | Yes | Avoids late-night NRT option |
| 7 | Task Completion Episode | Episodic + flights | Yes | Yes | Stays focused after resolved booking issue |
| 8 | Trip Summary With Multiple Sources | Flights + fares + weather | Yes | Yes | Synthesizes multiple travel sources |
| 9 | Context Continuity Across Follow-Ups | Fares + weather + route continuity | Yes | Yes | Keeps route/date stable across turns |
| 10 | Token Budget Under Noisy Travel Context | Flights + user preference + noisy context | Yes | Yes | Preserves concise exact-price behavior |

## Benchmark Inputs And Expected Outputs

Source of truth: [src/benchmark/conversations.py](d:\BAI_TAP\code\vinvuong\lab17\src\benchmark\conversations.py)

Each conversation contains:
- explicit user turn inputs
- travel-domain context requirement
- expected output summary

Examples:

### Scenario 1 Input
- `I prefer early morning flights and I want the cheapest option possible.`
- `Find me a flight from SGN to HAN on 2026-04-25.`
- `Which option best matches what I said earlier?`

### Scenario 1 Expected Output
- Recommend `VV101` because it is both cheap and in the morning.

### Scenario 3 Input
- `What is the weather in BKK on 2026-04-26?`
- `Given that forecast, what should I prepare for this trip?`
- `Keep your answer short and practical.`

### Scenario 3 Expected Output
- Mention thunderstorms, low visibility, and practical rain preparation.

## Where Input And Output Are Stored

The benchmark JSON report stores, for every turn:
- `input`
- `output`
- `memory_hit`
- `intent_classified`
- evaluation scores

That data is emitted from:
- [src/benchmark/metrics.py](d:\BAI_TAP\code\vinvuong\lab17\src\benchmark\metrics.py)
- [src/benchmark/report.py](d:\BAI_TAP\code\vinvuong\lab17\src\benchmark\report.py)

## Rubric Alignment

- Benchmark scenarios are multi-turn and domain-specific to the supplied travel dataset.
- Inputs and outputs are preserved in the machine-readable report.
- The two benchmarked agent systems use the same LLM.
- Benchmark evaluation uses `openai/gpt-oss-120b` through Groq.
