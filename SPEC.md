# PromptGate — Technical Specification

## 1. Overview
**PromptGate** is a local-first, **OpenAI-compatible AI Semantic Cache, Token Optimizer & Failover Gateway** built with Python, FastAPI, Pydantic, and SQLite. Any OpenAI-compatible client simply points `base_url` to local `127.0.0.1:8000/v1` to gain exact + semantic caching, prompt trimming, rate limiting, circuit-breaker failover, and real-time cost/latency observability.

## 2. Core Pipeline (6 Stages)
1. **Token-Bucket Rate Limiter (`ratelimit.py`):** Per-client-key / IP thread-safe token bucket returning HTTP `429` with `Retry-After` headers when exhausted.
2. **Prompt Trimmer & Token Estimator (`trimmer.py`):** Normalizes redundant whitespace, drops empty turns, caps conversation history (`max_history_messages`), and estimates input tokens saved before upstream calls.
3. **2-Tier Cache Engine (`cache/`):**
   - **L1 Exact Cache (`exact.py`):** `O(1)` in-memory LRU (`OrderedDict`) keyed by SHA-256 of normalized messages + model + temperature, with TTL expiry (`<1ms` hit, `0` tokens).
   - **L2 Semantic Cache (`embedder.py` + `semantic.py`):** Pluggable embedder (`local_tfidf` pure-Python word+char n-gram cosine similarity `<2ms` offline on Python 3.14, or optional `ollama` `/api/embed` neural vectors) backed by SQLite so paraphrased queries (`cosine >= threshold`) hit cache with `0` LLM tokens.
4. **Complexity Router + Circuit Breaker + Failover (`routing/`):**
   - **Circuit Breaker (`circuit.py`):** Per-provider `CLOSED -> OPEN -> HALF_OPEN` state machine tripping after `failure_threshold` consecutive errors and probing after `recovery_timeout_seconds`.
   - **Complexity Router (`router.py`):** Scores prompt complexity (length, code blocks, multi-step keywords) to route simple prompts to fast/cheap/local models (`ollama` / `gemini-3.1-flash-lite`) and complex prompts to stronger models, automatically failing over across healthy providers on `429`/`5xx`/timeouts.
   - **Providers (`providers.py`):** Unified async adapters for `ollama`, `gemini`, and `groq`.
5. **SQLite Telemetry & Cost Ledger (`telemetry.py`):** Records every request (`request_id`, `cache_status`, `provider`, `model`, `prompt_tokens`, `completion_tokens`, `tokens_saved`, `estimated_cost_usd`, `cost_saved_usd`, `latency_ms`, `status_code`) and aggregates Hit Rate %, Tokens Saved, Cost Saved ($), and p50/p95/p99 latency.
6. **Observability & Live Playground UI (`web/static/index.html`):** Stitch-designed Swiss/Linear dashboard served at `GET /` showing live metrics, latency comparison, circuit breaker states, cache inspector with 1-click purge, and an interactive Playground ("Send twice to see 1200ms -> 4ms").

## 3. OpenAI-Compatible API Contract
- `POST /v1/chat/completions` — Standard OpenAI chat completion request/response with extra observability headers (`X-PromptGate-Cache: EXACT_HIT | SEMANTIC_HIT | MISS`, `X-PromptGate-Provider`, `X-PromptGate-Tokens-Saved`, `X-PromptGate-Latency-Ms`).
- `GET /api/health` — Gateway version, active embedder, and provider circuit states.
- `GET /api/metrics` — Aggregated totals, cache hit rates, tokens/cost saved, and p50/p95/p99 latency.
- `GET /api/traces?limit=50` — Recent request traces from SQLite.
- `GET /api/cache` & `DELETE /api/cache` — Inspect or purge cached entries.

## 4. SQLite Schema (`promptgate.db`)
- `request_traces` — Per-request observability & cost accounting.
- `semantic_cache` — Persisted normalized prompt, vector JSON, response JSON, provider/model metadata, created_at, expires_at, hit_count.

## 5. CLI Commands (`promptgate`)
- `promptgate serve [--host 127.0.0.1] [--port 8000] [--open]`
- `promptgate stats [--db promptgate.db]`
- `promptgate bench [--requests 30] [--host 127.0.0.1] [--port 8000]`
