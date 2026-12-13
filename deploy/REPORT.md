# ToolScout Production Deployment & Load Testing Report (Bonus Task)

## 1. Deployment Architecture & Model Configuration
* **Model Artifact:** Fine-tuned dense retriever `models/bge_small_ft_s2` (trained with MultipleNegativesRankingLoss, `text_mode=full`, `query_prefix=none`).
* **Precomputed Index:** Generated offline via `deploy/precompute.py` into `deploy/artifacts` to eliminate cold-start embedding latency across the 9,891-tool catalog.
* **Service Runtime:** Containerized FastAPI + Uvicorn inference service (`deploy/app/service.py`) exposing `/v1/shortlist`, `/healthz`, `/metrics` (Prometheus instrumentation), and admin circuit-breaker controls (`/admin/model`).
* **Repository Branch:** `feature/member2-dense-embeddings` (`https://github.com/malak128/VAKRA-Advanced/tree/feature/member2-dense-embeddings`).

## 2. Step Load & Capacity Testing (`SLO: p95 <= 1000 ms`, `Errors < 1%`)
Using Locust (`deploy/loadtest/run_step_test.sh`), traffic ramped progressively from **10 to 800 concurrent users** over 10 minutes (**73,189 total `POST /v1/shortlist` requests**).

* **Maximum Passing Concurrency:** **800 concurrent users**
* **Sustained Throughput at Max Step:** **276.7 req/s** (peaking at **363.9 req/s**)
* **Tail Latency (`p95`) at 800 Users:** **93 ms – 260 ms** (well below the 1,000 ms SLO)
* **Error Rate:** **0.00%** (0 failures across 73,189 requests)
* **Request Routing Breakdown:**
  * `fallback` (BM25 fast path under heavy concurrency): **55,345 requests** (75.6%)
  * `cache` (in-memory LRU cache hits): **13,414 requests** (18.3%)
  * `model` (dense `bge_small_ft_s2` semantic scoring): **4,430 requests** (6.1%)

| Concurrent Users | Throughput (req/s) | p95 Latency (ms) | Error Rate (%) | Meets SLO (`<= 1000 ms`) |
|---:|---:|---:|---:|:---:|
| 20 | 5.0 | 48 | 0.0% | Yes |
| 50 | 12.2 | 74 | 0.0% | Yes |
| 100 | 23.3 | 200 | 0.0% | Yes |
| 150 | 43.7 | 660 | 0.0% | Yes |
| 200 | 71.0 | 17 | 0.0% | Yes |
| 300 | 97.4 | 13 | 0.0% | Yes |
| 400 | 145.6 | 18 | 0.0% | Yes |
| 600 | 190.7 | 23 | 0.0% | Yes |
| **800** | **276.7** | **93** | **0.0%** | **Yes** |
| **800 (Peak)** | **363.9** | **260** | **0.0%** | **Yes** |

### Capacity & Routing Plots
![Step Load Capacity](loadtest/results/step_20261213_015301/capacity.png)
![Step Load Sources](loadtest/results/step_20261213_015301/sources.png)

## 3. Graceful Degradation & Failure Recovery Test
To verify resilience under model outages (`deploy/loadtest/run_failure_test.sh`), 50 concurrent users sent continuous traffic (**4,278 requests**) while the dense model was toggled **OFF at t=60s** (`{"model_enabled": false}`) and restored **ON at t=120s** (`{"model_enabled": true}`).

* **Availability During Outage:** **100% uptime (0.00% error rate)** across all phases.
* **Traffic Handled:** **2,209** requests served via dense model, **1,258** automatically routed to BM25 fallback during the 60s outage window, and **811** served from cache.
* **Latency Stability:** `p95` remained between **10 ms and 240 ms** throughout degradation and recovery, well within the 1,000 ms SLO.

### Failure Recovery Plots
![Failure Capacity](loadtest/results/failure_20261213_020344/capacity.png)
![Failure Sources](loadtest/results/failure_20261213_020344/sources.png)

## 4. Production Cost Estimation (`deploy/loadtest/cost.py`)
Based on sustained single-instance capacity of **276.7 req/s** (`1 instance`):

* **Compute Rate:** `$0.00005 / second`
* **Unit Cost:** **`$0.0006` per 1,000 requests** (worst-case continuous utilization, before free-tier credits)

| Traffic Tier | Monthly Request Volume | Estimated Monthly Cost |
|---|---:|---:|
| **Low Traffic** | 100,000 req/month | **$0.06 / month** |
| **Growth** | 2,000,000 req/month | **$1.18 / month** |
| **Peak Scale** | 20,000,000 req/month | **$11.83 / month** |
