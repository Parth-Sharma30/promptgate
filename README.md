# PromptGate

Local-first, OpenAI-compatible AI semantic cache, token optimizer, and circuit-breaker failover gateway with a live telemetry console.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Gateway-009688?style=flat-square&logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-4ADE80?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-26%20passing-4ADE80?style=flat-square)

## Why PromptGate?

Production LLM apps hit the same three failure modes: **redundant latency**, **duplicate/paraphrased API spend**, and **provider rate-limit outages (`429`/`5xx`)**.

PromptGate sits in front of your upstream models as a drop-in local OpenAI-compatible gateway (`http://127.0.0.1:8000/v1`). Point any OpenAI SDK or `curl` client at it to gain rate limiting, code-safe prompt trimming, 2-tier exact + semantic caching, automatic circuit-breaker failover, and real-time cost/latency observability — zero Redis, zero Docker, zero build step.

## Architecture Pipeline

```mermaid
flowchart LR
    A["Client / OpenAI SDK"] --> B["Token-Bucket Rate Limiter"]
    B --> C["Code-Safe Prompt Trimmer"]
    C --> D["L1 Exact SHA-256 LRU Cache"]
    D -->|"Miss"| E["L2 SQLite Semantic Cosine Cache"]
    E -->|"Miss"| F["Complexity Router & Circuit Breakers"]
    F --> G["Ollama / Gemini / Groq"]
    D -->|"EXACT_HIT"| H["SQLite Telemetry & Web Console"]
    E -->|"SEMANTIC_HIT (Promote to L1)"| H
    G --> H
```

## Drop-In OpenAI SDK Example

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="local-dev-key",  # Hashed for per-client rate-limit buckets
)

response = client.chat.completions.create(
    model="auto",
    temperature=0.2,
    messages=[{"role": "user", "content": "Explain LRU cache in Python"}],
)
print(response.choices[0].message.content)
```

Or test directly with `curl`:

```bash
curl -i http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "temperature": 0.2,
    "messages": [{"role": "user", "content": "Explain LRU cache in Python"}]
  }'
```

### Observability Response Headers

| Header | Example | Meaning |
| :--- | :--- | :--- |
| `X-PromptGate-Cache` | `EXACT_HIT` \| `SEMANTIC_HIT` \| `MISS` \| `RATE_LIMITED` \| `ERROR` | Pipeline outcome for this request. |
| `X-PromptGate-Provider` | `cache`, `ollama`, `gemini`, `groq` | Provider that fulfilled the request. |
| `X-PromptGate-Similarity` | `1.00`, `0.94` | Cosine similarity score on cache hits. |
| `X-PromptGate-Complexity` | `simple` \| `complex` | Router classification on cache misses. |
| `X-PromptGate-Tokens-Saved` | `72` | Total tokens saved via cache hit and/or trimming. |
| `X-PromptGate-Latency-Ms` | `5.23` | End-to-end gateway latency in milliseconds. |

Pass `X-PromptGate-Provider: groq` to force a preferred upstream provider, or set `"extra_cache_bypass": true` in the JSON body to force a fresh upstream call.

## Real Benchmark Results

Measured with `promptgate bench --rounds 2 --simulate-latency-ms 50` (in-process `TestClient` benchmark running 2 rounds of 9 prompts: 3 unique queries, 3 exact repeats, and 3 paraphrased variants):

| Metric | Value |
| :--- | ---: |
| Total Calls | 18 |
| Exact Hits (`EXACT_HIT`) | 12 |
| Semantic Hits (`SEMANTIC_HIT`) | 3 |
| Misses (`MISS`) | 3 |
| Cache Hit Rate | 83.33% |
| Tokens Saved | 1,080 |
| Upstream Avg / p50 Latency | 74.16 / 72.17 ms |
| Cache Hit Avg / p50 Latency | 5.48 / 5.23 ms |
| Speedup Factor | **13.5x** |

## Core Engineering Highlights

- **2-Tier Exact + Semantic Cache:** `O(1)` thread-safe `OrderedDict` LRU (SHA-256 canonical key + lazy TTL expiry) in front of a persistent SQLite L2 semantic cache with automatic **L2 → L1 hit promotion**.
- **Pluggable Embedders:** Zero-dependency pure-Python `LocalNGramEmbedder` (stopword-filtered word unigrams, `itertools.pairwise` bigrams, lightweight stemming, character 3-grams, L2-normalized) or optional local neural vectors via Ollama `/api/embed`.
- **Circuit Breaker & Complexity Router:** Per-provider `CLOSED → OPEN → HALF_OPEN` state machine skipping unhealthy providers during cooldown, paired with complexity scoring (length, fenced code blocks, reasoning keywords) to route simple prompts locally (`ollama`) and complex prompts to stronger cloud models with automatic failover.
- **Code-Block-Safe Prompt Trimmer:** Drops empty turns, collapses redundant whitespace/blank lines **without** mutating indentation inside fenced ```` ``` ```` blocks, and caps history while always preserving leading `system` messages.
- **SQLite Telemetry & Cost Ledger:** Logs every request with per-1M USD cost accounting and computes linear-interpolated `p50` / `p95` / `p99` / `avg` latency percentiles separately for overall, cache-hit, and upstream traffic.
- **Obsidian Carbon Web Console:** Zero-build, single-file FastAPI dashboard served at `/` with 4 live tabs (`Overview & Traces`, `Live Playground`, `Semantic Cache`, `Circuit Breakers & Routing`), inline SVG latency bars, `trace.json` inspector, and 5-second auto-polling.

## Quickstart & CLI Commands

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows (PowerShell)
# source .venv/bin/activate # macOS / Linux

# 2. Install editable package with all extras
pip install -e ".[all]"

# 3. Start the gateway + live web dashboard (http://127.0.0.1:8000)
promptgate serve --open
```

| Command | Description |
| :--- | :--- |
| `promptgate serve [--host 127.0.0.1] [--port 8000] [--config] [--db] [--open]` | Start the FastAPI gateway server and Obsidian Carbon dashboard. |
| `promptgate stats [--db promptgate.db]` | Print aggregated hit rates, token/cost savings, and p50/p95/p99 latency from SQLite. |
| `promptgate bench [--rounds 2] [--url] [--model] [--simulate-latency-ms 150]` | Benchmark `MISS`, `EXACT_HIT`, and `SEMANTIC_HIT` speedups (in-process or live URL). |
| `promptgate version` | Print the installed PromptGate version. |

## Configuration

Runtime policies live in [config/gateway.yaml](config/gateway.yaml):

- `rate_limit`: `requests_per_minute` (`60`), `burst_capacity` (`10`)
- `trimmer`: `max_history_messages` (`12`), `collapse_whitespace`, `drop_empty_messages`
- `cache`: `exact_max_entries` (`1000`), `ttl_seconds` (`3600`), `semantic_threshold` (`0.85`), `embedder` (`"local_tfidf"` or `"ollama"`)
- `circuit_breaker`: `failure_threshold` (`3`), `recovery_timeout_seconds` (`30`)
- `routing`: `failover_order` (`ollama` → `gemini` → `groq`), `simple_prompt_max_chars` (`280`), per-provider default models and USD per-1M token rates

To enable optional cloud failover providers, copy `config/env.template` to `.env`:

```bash
copy config\env.template .env   # or: cp config/env.template .env
```

Set `GEMINI_API_KEY` and/or `GROQ_API_KEY` (plus optional `OLLAMA_HOST` / `OLLAMA_MODEL` / `PROMPTGATE_DB_PATH`).

## Project Structure

```text
promptgate/
├── config/
│   ├── env.template
│   └── gateway.yaml
├── src/promptgate/
│   ├── cache/          # L1 Exact LRU, n-gram & Ollama embedders, L2 SQLite semantic cache
│   ├── routing/        # Circuit breaker, async Ollama/Gemini/Groq adapters, complexity router
│   ├── web/static/     # Single-file Obsidian Carbon dashboard (index.html)
│   ├── cli.py          # Typer + Rich CLI (serve, stats, bench, version)
│   ├── config.py       # YAML config loader
│   ├── models.py       # Pydantic v2 schemas
│   ├── ratelimit.py    # Thread-safe token-bucket limiter
│   ├── server.py       # OpenAI-compatible FastAPI gateway
│   ├── telemetry.py    # SQLite trace ledger, USD cost & percentile aggregator
│   └── trimmer.py      # Code-block-safe prompt trimmer & token estimator
└── tests/              # Unit, routing, cache, telemetry, server & CLI tests
```

## Development

```bash
pytest -v
ruff check src tests
```

## License

[MIT](LICENSE) © 2026 Parth Sharma
