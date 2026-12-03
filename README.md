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

## Initial baseline results

Metric: all-gold@k (all gold tools must appear in the top-k results).

| Method | @10 | @20 | @50 |
|---|---:|---:|---:|
| TF-IDF | 51.45% | 62.92% | 77.02% |
| BM25 | 57.57% | 66.64% | 79.37% |

These are internal development results, not verified official leaderboard scores.

## Setup

Create a Python virtual environment, activate it, and install dependencies:

- Linux / WSL: `python3 -m venv .venv` then `source .venv/bin/activate`
- Windows PowerShell: `py -m venv .venv` then `.venv\Scripts\Activate.ps1`
- Install: `pip install -r requirements.txt`

## Run baseline evaluation

From the repository root, run:

`python -m scripts.eval_shortlisters`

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
