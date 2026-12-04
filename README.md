# VAKRA-Advanced

A research project on tool retrieval and shortlisting for the VAKRA benchmark.

Our system retrieves and ranks candidate tool schemas for a natural-language request. Tool execution and final answer generation are separate stages.

## Dataset

| File | Contents |
|---|---|
| `configs/tools_catalog.json` | 9,891 tool schemas |
| `configs/dev_subset.json` | Development subset configuration |
| `results/gold_tools.json` | 2,206 queries with gold tool names |

Each gold record contains a UUID, capability, domain, query, and list of gold tools.

## Current methods

| Method | Implementation |
|---|---|
| TF-IDF | `src/shortlisters/tfidf.py` |
| BM25 | `src/shortlisters/bm25.py` |
| BM25-split | `src/shortlisters/bm25_split.py` |
| Dense embeddings | `src/shortlisters/embeddings.py` |
| Hybrid retrieval | `src/shortlisters/hybrid.py` |

The evaluator fits separate shortlisters for capability-domain pairs using their verified tool inventories.

All methods implement:
- `fit(tools)` to prepare the retrieval index.
- `rank(query, top_k=20)` to return an ordered list of tool names.

All team methods should implement:
- `fit(tools)` to prepare the retrieval index.
- `rank(query, top_k=20)` to return an ordered list of tool names.

## Development results

All results below use the 331-task development split, seed 42, and MCP-verified capability-domain inventories.

| Method | All-gold@10 | All-gold@20 | All-gold@50 | Precision@20 | Recall@20 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 64.35% | 75.83% | 92.75% | 4.53% | 79.20% | 0.4175 |
| BM25 | 66.47% | 77.04% | 93.35% | 4.56% | 80.72% | 0.4759 |
| BM25-split | 70.39% | 81.87% | 93.66% | 4.82% | 84.74% | 0.4933 |
| Embeddings | 76.44% | 87.31% | 95.77% | 5.11% | 90.13% | 0.5574 |
| Hybrid | 80.97% | 87.61% | 98.19% | 5.14% | 90.43% | 0.5966 |

Hybrid achieved the strongest overall development retrieval results. These are internal retrieval metrics, not official VAKRA leaderboard scores. All-gold@k measures whether every gold tool for a task appears in the top-k results; it does not measure complete tool execution or workflow correctness.

### Runtime comparison

| Method | Fit time (s) | Mean latency (ms) | Median latency (ms) | P95 latency (ms) |
|---|---:|---:|---:|---:|
| TF-IDF | 0.144 | 0.625 | 0.588 | 0.712 |
| BM25 | 0.177 | 0.661 | 0.522 | 1.508 |
| BM25-split | 0.494 | 0.547 | 0.418 | 1.320 |
| Embeddings | 151.190 | 19.034 | 18.588 | 23.343 |
| Hybrid | 155.255 | 19.063 | 18.816 | 23.768 |

Fit time covers 54 capability-domain models. Query latency is per query. Runtime is environment-dependent.

See `results/reports/` for the detailed method comparison, BM25 tuning, and error analysis.

## Setup

Create a Python virtual environment, activate it, and install dependencies:

- Linux / WSL: `python3 -m venv .venv` then `source .venv/bin/activate`
- Windows PowerShell: `py -m venv .venv` then `.venv\Scripts\Activate.ps1`
- Install: `pip install -r requirements.txt`

## Reproduce the baselines

From the repository root, with dependencies installed. The Member 1 experiments were tested in WSL using Python 3.14.4:

```
python -m unittest discover -s tests
for m in tfidf bm25; do for sm in basic expanded; do
  python -m scripts.run_experiment --method $m --split dev --schema-mode $sm \
    --top-k 1 5 10 20 50 --seed 42 --inventory configs/mcp_inventory.json --run-name mcp_${sm}_v1
done; done
python -m scripts.error_analysis results/experiments/bm25/dev/mcp_basic_v1 --k 20
```

Optional: regenerate the tool inventory (separate venv with `requirements-mcp.txt`, plus a clone of
https://github.com/IBM/vakra): `python -m scripts.extract_mcp_inventory --runtime-root /path/to/vakra`.
See `docs/HANDOFF.md` for the team contract.

## Team workflow

- Keep `main` stable.
- Each member works on a separate feature branch.
- Submit changes through GitHub pull requests.
- Keep the shared data and evaluation interface consistent.
- Record experiment parameters, seeds, metrics, and error examples.

Retrieval-only development does not require the Docker runtime.

## Reproducibility and AI assistance

Record environment versions, configurations, random seeds, and evaluation details. AI assistants supported code development, debugging, documentation, and experiment planning. The team is responsible for reviewing and understanding all submitted work.

## Data sharing

### Run the additional methods

BM25-split:

```bash
python -m scripts.run_experiment --method bm25_split --split dev \
  --top-k 10 20 50 --seed 42 \
  --inventory configs/mcp_inventory.json --run-name bm25_split_dev
```

Keep this repository private until the benchmark and dataset redistribution terms have been checked.
