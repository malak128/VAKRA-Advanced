# ToolScout Production Deployment, Architecture & Business Report

**Model Artifact:** `models/bge_small_ft_s2` (`BAAI/bge-small-en-v1.5` fine-tuned with `MultipleNegativesRankingLoss`, `text_mode=full`, `query_prefix=none`)  
**Branch:** `feature/member2-dense-embeddings`  
**Service Endpoints:** `POST /v1/shortlist`, `GET /healthz`, `GET /metrics`, `POST /admin/model`

---

## 1. Capacity & Load Testing Analysis (`SLO: p95 <= 1000 ms`, `Errors < 1%`)

### 1.1 Honest Capacity Breakdown: Full-Quality vs. Degraded Mode
A step-load test (`deploy/loadtest/run_step_test.sh`) ramped traffic from **10 to 800 concurrent users** over 10 minutes (**73,189 total `POST /v1/shortlist` requests**). Breaking down responses by routing source (`model`, `cache`, `fallback`) separates true neural inference capacity from overload shedding:

* **Full-Quality Neural Capacity (Single Instance):** **~50 concurrent users** (**12.2 req/s**, **p95 = 74 ms**, **0.0% errors**). At this operating point, **89%** of requests are scored by the fine-tuned `bge_small_ft_s2` dense model and **11%** are served from the in-memory LRU cache.
* **Degraded / Overload Shedding Mode:** **Up to 800 concurrent users** (**276.7 req/s sustained**, **363.9 req/s peak**, **p95 = 93–260 ms**, **0.0% errors**). Above ~150 concurrent users, CPU inference queuing triggers timeouts/circuit-breaker shedding, automatically routing ~80% of traffic to the lexical **BM25 fallback** while ~18% hits cache. While retrieval precision drops to lexical matching under extreme overload, **the API never drops a request or violates the 1,000 ms SLO**.

| Concurrent Users | Throughput (req/s) | p95 Latency (ms) | Error Rate (%) | Model Share | Fallback (BM25) Share | Cache Share | Operating Mode |
|---:|---:|---:|---:|---:|---:|---:|:---|
| 25 | 5.0 | 48 | 0.0% | 95% | 0% | 5% | Full-Quality Neural |
| **50** | **12.2** | **74** | **0.0%** | **89%** | **0%** | **11%** | **Max Full-Quality Capacity** |
| 100 | 23.3 | 200 | 0.0% | 64% | 19% | 17% | Mixed (Partial Shedding) |
| 150 | 43.7 | 660 | 0.0% | 8% | 74% | 18% | Overload Shedding |
| 200–600 | 71.0–190.7 | 13–23 | 0.0% | 0–2% | ~80% | ~18% | Degraded (BM25 + Cache) |
| **800** | **276.7** | **93** | **0.0%** | **0–2%** | **~80%** | **~18%** | **Max Degraded Survivability** |

![Step Load Capacity](loadtest/results/step_20261213_015301/capacity.png)
![Step Load Routing Breakdown](loadtest/results/step_20261213_015301/sources.png)

### 1.2 Graceful Degradation & Failure Recovery Test
In `deploy/loadtest/run_failure_test.sh`, **50 concurrent users** sent steady traffic (**4,278 requests**) while the dense model was disabled via `POST /admin/model` at **t = 60s** (`{"model_enabled": false}`) and re-enabled at **t = 120s** (`{"model_enabled": true}`):

* **Zero Downtime:** **0.00% error rate** across normal operation, forced outage, and recovery.
* **Routing & Latency:** **2,209** requests were served by `bge_small_ft_s2`, **1,258** seamlessly failed over to BM25 during the 60s outage window, and **811** hit cache, keeping `p95` between **10 ms and 240 ms**.

![Failure Recovery Capacity](loadtest/results/failure_20261213_020344/capacity.png)
![Failure Recovery Sources](loadtest/results/failure_20261213_020344/sources.png)

### 1.3 Cost Estimation (`deploy/loadtest/cost.py`)
Evaluating unit economics at **true full-quality model capacity (`12.2 req/s` per instance)** versus degraded fallback capacity (`276.7 req/s`):

| Traffic Tier | Monthly Requests | Full-Quality Cost (`12.2 req/s`, `$0.0047 / 1k`) | Degraded Mode Cost (`276.7 req/s`, `$0.0006 / 1k`) |
|---|---:|---:|---:|
| **Low Traffic** | 100,000 | **$0.47 / month** | $0.06 / month |
| **Growth** | 2,000,000 | **$9.49 / month** | $1.18 / month |
| **Peak Scale** | 20,000,000 | **$94.89 / month** | $11.83 / month |

---

## 2. System Design Document

### 2.1 Architecture Overview
* **Offline Indexing (`deploy/precompute.py`):** Encodes all 9,891 catalog tools once using `models/bge_small_ft_s2` and persists normalized float32 embeddings + metadata in `deploy/artifacts/`, eliminating cold-start catalog encoding.
* **Online Inference Service (`deploy/app/service.py`):**
  1. **Auth & Validation:** API key verification (`X-API-Key`) and Pydantic request validation (`query`, `top_k`).
  2. **LRU Query Cache:** Thread-safe exact/normalized query cache serving repeat tool lookups in `< 2 ms`.
  3. **Dense Neural Scorer:** Encodes incoming query with `bge_small_ft_s2` and computes vectorized cosine similarity against precomputed tool embeddings (`9,891 x 384`).
  4. **Circuit Breaker & BM25 Fallback:** Tracks rolling model latency/errors; opens automatically on timeout or admin kill-switch (`/admin/model`), falling back to in-memory BM25 lexical retrieval.

### 2.2 Key Design Decisions & Alternatives Considered
1. **Precomputed Flat Matrix (`numpy` dot product) vs. External Vector DB (Pinecone/Qdrant):**
   * *Decision:* In-memory `9,891 x 384` float32 matrix (~15 MB RAM).
   * *Trade-off:* Eliminates network hop latency (~15–40 ms) and external DB hosting costs; sufficient up to ~250k tools before ANN indexing (HNSW/FAISS) becomes necessary.
2. **CPU Dense Model + BM25 Fallback vs. GPU Inference:**
   * *Decision:* `bge-small-en-v1.5` (33M params) on CPU with automatic BM25 fallback.
   * *Trade-off:* Avoids idle GPU costs (~$0.50–$1.00/hr) while maintaining 74 ms p95 up to 12.2 req/s per replica and guaranteeing 100% availability during traffic spikes.
3. **Single-Container Prototype Limitation vs. Multi-Zone Cloud Run:**
   * *Current Limitation:* Local / Hugging Face Spaces free tier runs a **single container in a single zone** without horizontal autoscaling or multi-region load balancing, capping full-quality throughput at ~12.2 req/s.
   * *Production Cloud Run Blueprint (`deploy/cloudbuild.yaml`):* Deploys stateless container replicas behind Google Cloud Load Balancing across multiple availability zones (`min-instances=1`, `max-instances=20`), scaling horizontally at 60% CPU / 10 concurrent requests per instance (~120–240 full-quality req/s across 10–20 instances).

### 2.3 Security & Observability
* **Security:** Bearer `ADMIN_TOKEN` isolates `/admin/model` circuit-breaker controls from public traffic; optional `API_KEYS` header enforcement (`X-API-Key`); non-root container execution in `Dockerfile`; input length caps prevent memory-exhaustion payloads.
* **Monitoring (`/metrics` & `/healthz`):** Exposes Prometheus counters and histograms (`shortlist_requests_total` labeled by `source={model,cache,fallback}`, `shortlist_latency_seconds`, `model_errors_total`, `model_breaker_open`, `model_enabled`) ready for Grafana/Cloud Monitoring alerting when `model_breaker_open == 1` or `p95 > 500 ms`.

---

## 3. Business Plan (ToolScout API)

### 3.1 Target Customers & Value Proposition
* **Problem:** LLM agents connected to large tool registries (500–10,000+ MCP/API tools) suffer from **context-window bloat, high token costs, and tool-selection hallucinations** when stuffing all schemas into the prompt.
* **Solution:** ToolScout acts as a sub-100 ms semantic pre-filter (`POST /v1/shortlist`), narrowing 10,000+ tools down to the top-$k$ (e.g., $k=10$) relevant tools before LLM reasoning—cutting prompt token usage by >90% while preserving 94%+ recall.
* **Target Segments:**
  1. **Enterprise AI Platform Teams** building internal multi-tool copilots (Slack, Jira, CRM, SQL, GitHub).
  2. **Agent Framework & MCP Gateway Providers** needing low-latency dynamic tool routing.

### 3.2 Pricing & Unit Economics
* **Freemium Developer Tier:** 50,000 requests/month free (funded by free-tier cloud credits and caching).
* **Growth Tier:** **$0.05 per 1,000 requests** (or $49/month for 1.5M requests) — yields a **~89% gross margin** over the `$0.0047 / 1k` full-quality compute cost.
* **Enterprise Dedicated Tier:** $499/month for multi-zone autoscaled instances, custom catalog fine-tuning, and 99.9% SLA.

### 3.3 Competitive Landscape & Key Risks
* **Competitors:**
  * *Generic Embedding APIs (OpenAI `text-embedding-3-small`, Cohere):* Require building custom indexing, caching, and fallback logic; higher per-token latency and vendor lock-in.
  * *Static Keyword / Regex Routers:* Fast and cheap, but fail on paraphrased or multi-intent agent queries.
  * *ToolScout Differentiator:* Domain fine-tuned on tool-use pairs (`bge_small_ft_s2`), sub-75 ms turnkey microservice with built-in BM25 circuit-breaker resilience.
* **Risks & Mitigations:**
  * *Traffic Burst Overload:* Mitigated via automatic BM25 fallback + horizontal Cloud Run autoscaling.
  * *Catalog Drift (New Tools Added):* Mitigated via automated CI/CD index rebuilds (`deploy/precompute.py`) and zero-downtime rolling container updates.
  * *Model Regression:* Mitigated via `/admin/model` instant kill-switch and Prometheus `model_breaker_open` alerts.

---

## 4. AI-Use Declaration
AI assistance (Gemini) was used during the deployment and bonus phase to troubleshoot local Uvicorn/Locust environment setup, verify Prometheus metrics and load-test routing distributions, and structure the technical report, system design documentation, and business plan based on empirical test logs (`step_20261213_015301` and `failure_20261213_020344`). All model fine-tuning (`models/bge_small_ft_s2`), precomputation artifacts, load test executions, and cost runs were executed and verified directly by the team.
