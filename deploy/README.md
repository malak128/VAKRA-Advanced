# Bonus: cloud deployment of the tool shortlister ("ToolScout")

The Member 2 dense retriever runs as a cloud API. The BM25-split shortlister is its
fallback, so the API keeps answering when the model is down, slow or switched off.

```
client ──HTTPS──► Cloud Run (Google load balancer, autoscaling, multi-zone)
                     │
                     ├─ in-memory LRU cache ──hit──► answer (source=cache)
                     ├─ dense model (BGE-small, timeout + circuit breaker) ──► answer (source=model)
                     └─ on timeout/error/off ─► BM25-split fallback ──► answer (source=fallback)
                     │
                     └─ /metrics ─► Cloud Monitoring dashboards + alerts
```

## Files
| File | What it does |
|---|---|
| `app/service.py` | FastAPI service: `/v1/shortlist`, `/healthz`, `/readyz`, `/metrics`, `/admin/model/{on,off}` |
| `app/metrics.py` | Prometheus counters/histograms (requests by source, latency, model errors, breaker) |
| `app/toolsets.py` | Builds the per-(capability, domain) tool pools exactly like the offline evaluator |
| `precompute.py` | Runs at image build: downloads the model and encodes every tool once (fast cold start) |
| `Dockerfile`, `requirements.txt` | CPU-only container |
| `loadtest/locustfile.py` | Real dev-split questions, users raised in steps until failure |
| `loadtest/run_step_test.sh` | Capacity test -> CSV, HTML report, graphs, max-users verdict |
| `loadtest/run_failure_test.sh` | Model switched OFF at 60 s and ON at 120 s under load |
| `loadtest/plot_results.py` | Graphs (`capacity.png`, `sources.png`) + `steps.csv` + `summary.md` |
| `loadtest/cost.py` | Cloud cost per 1,000 requests from the load-test numbers |
| `../tests/test_service.py` | Unit tests: model→cache, admin switch→fallback, timeout→fallback, auth, 404 |

## 1. Run locally (sanity check)
```bash
pip install -r deploy/requirements.txt
ADMIN_TOKEN=dev uvicorn deploy.app.service:app --port 8080
curl -X POST localhost:8080/v1/shortlist -H "content-type: application/json" \
  -d '{"query":"how many households in the county","capability":"capability_2_dashboard_apis","domain":"address"}'
```
To serve the **fine-tuned** model: `MODEL_PATH=models/bge_small_ft_s2` (and for the public
model with its training setup: `MODEL_TEXT_MODE=bm25_split MODEL_QUERY_PREFIX=auto`).

## 2. Deploy to Google Cloud Run
Prerequisites: a Google Cloud project with billing ($300 trial credit for new accounts),
the `gcloud` CLI, and **a budget alert first** (Billing → Budgets & alerts → e.g. $5 with
50/90/100% email alerts).

```bash
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# Build in the cloud (no Docker needed on your laptop).
# Public model, with the settings it scored best with (87.61%):
gcloud builds submit --config deploy/cloudbuild.yaml \
  --substitutions=_MODEL_PATH=BAAI/bge-small-en-v1.5,_TEXT_MODE=bm25_split,_QUERY_PREFIX=auto
# OR your fine-tuned model (94.56%): first copy it into the repo folder models/bge_small_ft_s2
gcloud builds submit --config deploy/cloudbuild.yaml \
  --substitutions=_MODEL_PATH=models/bge_small_ft_s2,_TEXT_MODE=full,_QUERY_PREFIX=none

gcloud run deploy toolscout \
  --image gcr.io/YOUR_PROJECT_ID/toolscout \
  --region europe-west1 \
  --cpu 2 --memory 2Gi \
  --concurrency 20 --min-instances 1 --max-instances 5 \
  --timeout 30 \
  --set-env-vars ADMIN_TOKEN=CHANGE_ME,API_KEYS=demo-key-123,WORKERS=1,MODEL_THREADS=2 \
  --allow-unauthenticated
```
Cloud Run gives you, without extra setup: an HTTPS URL behind Google's load balancer,
request-based autoscaling (1 → 5 instances here), instances spread across the zones of
the region, automatic restarts, and request logs/metrics in Cloud Monitoring.

Health checks (add once, in the console: Cloud Run → toolscout → Edit → Container → Health checks):
- **Startup probe**: HTTP `GET /readyz`, period 5 s, failure threshold 24 (2 min to warm up)
- **Liveness probe**: HTTP `GET /healthz`, period 10 s

## 3. Load tests (evidence for the report)
```bash
pip install locust matplotlib
export API_KEY=demo-key-123
SLO_MS=1000 bash deploy/loadtest/run_step_test.sh https://toolscout-XXXX.run.app
ADMIN_TOKEN=CHANGE_ME bash deploy/loadtest/run_failure_test.sh https://toolscout-XXXX.run.app
```
Each run writes a folder in `deploy/loadtest/results/` with the raw CSVs, an HTML report,
graphs and `summary.md` (max concurrent users at p95 ≤ SLO and < 1% errors).
During the step test, screenshot **Cloud Run → Metrics** (request count, latency,
instance count, CPU) as dashboard evidence.

Then compute the cost from the max passing step (read the instance count from the dashboard):
```bash
python deploy/loadtest/cost.py --rps 40 --instances 5 --vcpu 2 --mem-gib 2 --price-per-1k 0.50
```

## 4. Monitoring and alerts
Cloud Monitoring → Alerting → Create policy:
- p95 request latency > 1 s for 5 min
- 5xx ratio > 1% for 5 min
- Log-based metric on `source":"fallback"` rate (model degraded)

## 5. Shut everything down after the demo (required by the rules)
```bash
gcloud run services delete toolscout --region europe-west1
gcloud container images delete gcr.io/YOUR_PROJECT_ID/toolscout --force-delete-tags
```
Rules: test only your own deployment; keep the budget alert on.
