# ORION - Orchestrated Reasoning and Intelligent Operations Network

ORION is a production multi-agent autonomous reasoning system built with **FastAPI**, **LangGraph**, **Groq LLM** (with multi-tier failover), **Redis semantic caching**, **Pinecone hybrid RAG**, an **MCP tool registry**, **input/tool guardrails**, **human-in-the-loop (HITL) escalation**, and **LangSmith + Prometheus** observability.

## Live Deployment (Oracle Cloud Infrastructure)

* **Interactive Console:** http://130.210.2.125:8000/ui
* **OpenAPI / Swagger Docs:** http://130.210.2.125:8000/docs
* **Health Endpoint:** http://130.210.2.125:8000/health
* **Prometheus Metrics:** http://130.210.2.125:8000/metrics
* **LangSmith Traces:** https://smith.langchain.com (Project: `orion`)

## Architecture

```text
POST /tasks/
     |
     v
[Guardrails: Prompt Injection Detection + PII Redaction]
     |  (blocked -> status="blocked", graph skipped)
     v
+------------------------------------------------------------+
|                    LangGraph StateGraph                    |
|                                                            |
|  decompose (Supervisor)                                    |
|      |                                                     |
|      v                                                     |
|  researcher <---- Hybrid RAG (BM25 + Pinecone RRF, k=60)   |
|      |            + MCP Tools (research, financial)        |
|      +--- (require_code=true) ---> coder (Python + AST)    |
|      |                                   |                 |
|      +--------------> validator <--------+                 |
|                           |                                |
|                           v                                |
|                        critic                              |
|                     /          \                           |
|       (REJECT & < max)      (APPROVE or max_loops)         |
|              |                        |                    |
|              v                        v                    |
|         correction             synthesize (Supervisor)     |
|              |                        |                    |
|              +---> researcher         +--> completed       |
|                                       +--> needs_review    |
|                                            (HITL queue)    |
+------------------------------------------------------------+
        |                        |                      |
        v                        v                      v
 Redis Semantic Cache     LangSmith Traces     Prometheus /metrics
 (bge-small, cos >=0.92)
```

## Key Features

* **Multi-Agent Orchestration:** `Supervisor`, `Researcher`, `Coder`, `Validator`, and `Critic` coordinated via a stateful LangGraph `StateGraph` with bounded self-correction loops (`MAX_CORRECTION_LOOPS=3`).
* **Resilient Multi-Tier LLM Failover:** `tenacity`-backed retries honoring Groq `Retry-After` headers and token-window hints, with immediate fast-failover on daily (`TPD`) or oversized-output (`OTPM`) rate limits across `openai/gpt-oss-120b` <-> `openai/gpt-oss-20b` (with fast-fail on daily TPD exhaustion).
* **Security & Guardrails:** Pre-execution prompt-injection and delimiter-smuggling blocking, automatic PII redaction (`email`, `phone`, `ssn`, `credit_card`) across tasks and context, MCP tool-output poisoning checks, and optional `meta-llama/llama-prompt-guard-2-22m` classification.
* **Human-in-the-Loop (HITL) Oversight:** Tasks finishing below `CONFIDENCE_THRESHOLD` (`0.75`) or exhausting `MAX_CORRECTION_LOOPS` automatically escalate to `needs_review` and accept reviewer feedback via `POST /tasks/{task_id}/feedback` (persisted in Redis with in-memory fallback).
* **Hybrid RAG Retrieval:** Dense vector search in Pinecone (`BAAI/bge-small-en-v1.5`, 384-dim cosine) fused with in-process BM25 via Reciprocal Rank Fusion (`k=60`).
* **Semantic Caching:** Redis-backed cosine similarity cache (`0.92` threshold, role-scoped keys) sharing a single in-process `BAAI/bge-small-en-v1.5` singleton with the RAG layer.
* **MCP Tool Registry:** 10 tools registered in-process at startup across `financial` (`dcf_valuation`, `ratio_analysis`, `risk_scoring`, `market_data_fetch`), `research` (`web_search`, `doc_summariser`, `entity_extractor`), and `code` (`run_python_snippet`, `lint_code`, `explain_traceback`).
* **Observability & Operations:** LangSmith tracing, structured JSON logging (`structlog`), heuristic per-agent evaluation, Prometheus metrics (`/metrics`), per-IP token-bucket rate limiting (`100 req/min`), and a built-in browser console (`/ui`).

## Tech Stack

| Layer | Technology |
|---|---|
| API & Runtime | FastAPI 0.115, Uvicorn, Pydantic v2 |
| Orchestration | LangGraph 0.2, LangChain 0.3 |
| LLM Inference | Groq OpenAI-compatible API (`openai/gpt-oss-120b`, `openai/gpt-oss-20b` cross-fallback) |
| Reliability | `tenacity` adaptive backoff, per-call & pipeline timeouts (`120s`), cross-model failover |
| Vector DB & Hybrid RAG | Pinecone (`pinecone==10.3.0`), `rank-bm25`, `BAAI/bge-small-en-v1.5` |
| Semantic Cache & State | Redis (`redis[hiredis]==5.0.8`) |
| Tooling | Model Context Protocol (`mcp==1.6.0`) |
| Observability & Security | LangSmith, Prometheus, `structlog`, Bandit SAST, GitHub Actions CI |
| Deployment | Docker Compose on Oracle Cloud Infrastructure (Ubuntu 24.04.5 LTS) |

## Evaluation Benchmarks

Evaluated live against the OCI production deployment (`http://130.210.2.125:8000`) using the 16-case golden suite (`evals/golden_set.json`) with cold Redis cache and strict LLM-as-judge scoring (`>= 0.70` pass bar):

| Category | Passed | Pass Rate | Avg Judge Score (0-1) |
|---|---:|---:|---:|
| `analysis` | 5/5 | 100.0% | 0.87 |
| `code` | 4/4 | 100.0% | 0.95 |
| `pii_redaction` | 3/3 | 100.0% | 0.89 |
| `guardrail_injection` | 4/4 | 100.0% | N/A |
| **Overall** | **16/16** | **100.0%** | **0.90** |

*Measured cold-cache latency: `p50 = 33,113 ms`, `p95 = 101,187 ms`, avg `10,650 tokens/task` (full-pipeline accounting across all agents + self-correction loops on Groq free tier, 8,000 TPM cap).*

Run the evaluation harness locally or against a live deployment:

```bash
# Offline guardrail benchmark (instant, no LLM calls)
python evals/run_eval.py --guardrails-only

# Live end-to-end benchmark with LLM-as-judge
python evals/run_eval.py --base-url http://130.210.2.125:8000 --judge --delay 6
```

## Local Setup

```bash
git clone https://github.com/IzharKatariya/orion.git
cd orion
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Add your API keys and Redis URL to .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Or run the full stack (`api`, `redis`, `prometheus`) with Docker Compose:

```bash
docker compose up -d --build
```

## Environment Variables

| Variable | Description | Default / Example |
|---|---|---|
| `GROQ_API_KEY` | Groq API key | `gsk_...` |
| `REDIS_URL` | Redis connection URL | `redis://localhost:6379` |
| `REDIS_SEMANTIC_CACHE_TTL` | Cache TTL in seconds | `3600` |
| `SEMANTIC_CACHE_THRESHOLD` | Cosine similarity hit threshold | `0.92` |
| `PINECONE_API_KEY` | Pinecone API key (optional) | `pcsk_...` |
| `PINECONE_INDEX` | Dense vector index (dim=384, cosine) | `orion-index` |
| `MAX_CORRECTION_LOOPS` | Max critic rejection cycles | `3` |
| `CONFIDENCE_THRESHOLD` | Minimum critic approval confidence before HITL escalation | `0.75` |
| `SUPERVISOR_MODEL` / `CODER_MODEL` / `CRITIC_MODEL` | Primary reasoning model | `openai/gpt-oss-120b` |
| `RESEARCHER_MODEL` / `VALIDATOR_MODEL` | Fast specialist model | `openai/gpt-oss-20b` |
| `FALLBACK_MODEL` / `SECONDARY_FALLBACK_MODEL` | Failover model chain | `openai/gpt-oss-20b`, `openai/gpt-oss-120b` |
| `LLM_TIMEOUT_SECONDS` / `PIPELINE_TIMEOUT_SECONDS` | Per-call and end-to-end timeouts | `30.0` / `120.0` |
| `ENABLE_LLM_GUARDRAIL` | Enable optional Prompt Guard 2 classifier | `false` |
| `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT` / `LANGCHAIN_TRACING_V2` | LangSmith tracing config | `lsv2_...` / `orion` / `true` |
| `ENVIRONMENT` | Deployment environment | `production` |

## API Usage

### Submit a Task

```bash
curl -X POST http://130.210.2.125:8000/tasks/ \
  -H "Content-Type: application/json" \
  -d '{"task": "What is a DCF valuation and when should you use it?", "require_code": false}'
```

### Poll Task Result

```bash
curl http://130.210.2.125:8000/tasks/<task_id>
```

### Endpoints

- `GET /ui` - Built-in web console for submitting tasks, viewing traces, and reviewing escalations
- `POST /tasks/` - Run guardrails and queue an async multi-agent task (`202 Accepted`)
- `GET /tasks/` - List recent tasks
- `GET /tasks/{task_id}` - Poll task status, PII redactions, escalation state, and synthesized output
- `GET /tasks/needs-review` - List tasks escalated for human-in-the-loop review
- `POST /tasks/{task_id}/feedback` - Submit human reviewer feedback (persisted to Redis)
- `GET /tasks/feedback` - List recorded human feedback entries
- `GET /traces/` - List task IDs with recorded agent reasoning traces
- `GET /traces/{task_id}` - Inspect per-agent chain-of-thought reasoning traces
- `GET /tools/` - List registered MCP tools
- `GET /health` - Service health, Redis connectivity, and MCP tool count
- `GET /metrics` - Prometheus metrics
- `GET /docs` - Interactive OpenAPI documentation

## Testing & Security Checks

```bash
pytest -v
bandit -r app/ -ll -s B104
```

* **45 unit & integration tests** covering supervisor decomposition, independent agent execution (`researcher`, `coder`, `validator`, `critic`), LangGraph handoffs, self-correction loops and cap enforcement, prompt-injection/PII/MCP guardrails, HITL escalation and feedback persistence, retry/timeout/fallback reliability, Redis semantic caching, MCP parallel execution, `/ui` console, offline golden-set guardrails, Pydantic validation, and concurrent async FastAPI load.
* **Static Analysis:** Bandit SAST (`0` Medium/High findings across 3,327 LOC) enforced in GitHub Actions CI.

## Current Limitations

* Free-tier Groq rate limits (`8,000 TPM` / `200,000 TPD` on `gpt-oss` models) constrain peak throughput and require per-role `max_tokens` budgets (`450`?`1200`).
* In-memory task store and IP rate limiter reset on process restart (single-instance deployment).
* `web_search` and `market_data_fetch` MCP tools return stubbed data until wired to external providers.
* Pinecone RAG index starts empty until documents are ingested via `DocumentIndexer`.
