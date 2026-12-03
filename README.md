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

- TF-IDF: `src/shortlisters/tfidf.py`
- BM25: `src/shortlisters/bm25.py`

All team methods should implement:
- `fit(tools)` to prepare the retrieval index.
- `rank(query, top_k=20)` to return an ordered list of tool names.

## Baseline results (dev split, MCP-verified inventory, all-gold@k %)

| Method | Text | @10 | @20 | @50 |
|---|---|---:|---:|---:|
| TF-IDF | basic | 64.35 | 75.83 | 92.75 |
| TF-IDF | expanded | 60.42 | 74.02 | 91.84 |
| BM25 | basic | 66.47 | 77.04 | 93.35 |
| BM25 | expanded | 66.47 | 78.55 | 93.66 |

Internal development results on 331 dev tasks (one task = 0.3 points), not official leaderboard scores.
Earlier global-catalogue numbers are obsolete (different problem setup).

## Setup

Create a Python virtual environment, activate it, and install dependencies:

- Linux / WSL: `python3 -m venv .venv` then `source .venv/bin/activate`
- Windows PowerShell: `py -m venv .venv` then `.venv\Scripts\Activate.ps1`
- Install: `pip install -r requirements.txt`

## Reproduce the baselines

From the repository root (Python 3.13, `requirements.txt` installed):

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

Keep this repository private until the benchmark and dataset redistribution terms have been checked.
