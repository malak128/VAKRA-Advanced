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
| TF-IDF | `src/shortlisters/tfidf.py` (configurable unigram, bigram, and trigram ranges) |
| BM25 | `src/shortlisters/bm25.py` |
| BM25-split | `src/shortlisters/bm25_split.py` |
| Dense embeddings | `src/shortlisters/embeddings.py` |
| Hybrid retrieval | `src/shortlisters/hybrid.py` |

The evaluator fits separate shortlisters for capability-domain pairs using their verified tool inventories.

All team methods should implement:
- `fit(tools)` to prepare the retrieval index.
- `rank(query, top_k=20)` to return an ordered list of tool names.

## Development results

The results below use the 331-task development split, seed 42, and MCP-verified capability-domain inventories. They are internal retrieval metrics, not official VAKRA leaderboard scores.

| Method | All-gold@10 | All-gold@20 | All-gold@50 | Precision@20 | Recall@20 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF Basic (unigram baseline) | 64.35% | 75.83% | 92.75% | 4.53% | 79.20% | 0.4175 |
| TF-IDF Basic (1–2 grams) | 62.54% | **77.64%** | 92.45% | — | — | 0.4126 |
| TF-IDF Basic (1–3 grams) | 62.24% | **77.64%** | 92.75% | — | — | 0.4153 |
| TF-IDF Expanded (unigram baseline) | 60.42% | 74.02% | 91.84% | — | — | 0.3868 |
| TF-IDF Expanded (1–2 grams) | 57.40% | 74.02% | 91.84% | — | — | 0.3969 |
| TF-IDF Expanded (1–3 grams) | 58.61% | 74.92% | 91.54% | — | — | 0.3991 |
| BM25 baseline | 66.47% | 77.04% | 93.35% | 4.56% | 80.72% | 0.4759 |
| BM25 tuned (k1=1.5, b=1.0) | 67.07% | 78.25% | 92.45% | 4.59% | 81.02% | 0.4683 |
| BM25-split | 70.39% | 81.87% | 93.66% | 4.82% | 84.74% | 0.4933 |

TF-IDF n-gram results are historical experiment results transcribed from the earlier experiment session; the raw per-query artifacts were not available during this repository update. Basic (1–2) and (1–3) grams both reached 77.64% All-gold@20, compared with 75.83% for the original Basic unigram model. These gains are not consistent across every cutoff. BM25 tuning improved All-gold@20 from 77.04% to 78.25% compared with the baseline, while BM25-split achieved the strongest All-gold@20 result in these verified runs (81.87%). The tuned BM25 configuration did not improve every metric; its MRR@20 is lower than the baseline.

All-gold@k measures whether every gold tool for a task appears in the top-k results. It does not measure complete tool execution or workflow correctness.

Dense embedding and hybrid implementations are present in the repository, but their previous reported scores are not included here because corresponding verified experiment artifacts are not available in this results snapshot.

### Runtime comparison

| Method | Fit time (s) | Mean latency (ms) | Median latency (ms) | P95 latency (ms) |
|---|---:|---:|---:|---:|
| TF-IDF | 0.144 | 0.625 | 0.588 | 0.712 |
| BM25 baseline | 0.108 | 0.427 | 0.361 | 1.007 |
| BM25 tuned (k1=1.5, b=1.0) | 0.100 | 0.387 | 0.320 | 0.948 |
| BM25-split | 0.336 | 0.481 | 0.395 | 1.118 |

Fit time covers 54 capability-domain models. Query latency is per query. Runtime is environment-dependent.

See `results/reports/` for the detailed method comparison, TF-IDF n-gram results, BM25 tuning, and error analysis. For the TF-IDF n-gram protocol and interpretation, see `results/reports/tfidf_ngram_comparison.md`.

## Setup

Create a Python virtual environment, activate it, and install dependencies:

- Linux / WSL: `python3 -m venv .venv` then `source .venv/bin/activate`
- Windows PowerShell: `py -m venv .venv` then `.venv\Scripts\Activate.ps1`
- Install: `pip install -r requirements.txt`

## Reproduce the baselines

From the repository root, with dependencies installed. The repository tests were run in WSL using Python 3.14.4:

```
python -m unittest discover -s tests
for m in tfidf bm25; do for sm in basic expanded; do
  python -m scripts.run_experiment --method $m --split dev --schema-mode $sm \
    --top-k 1 5 10 20 50 --seed 42 --inventory configs/mcp_inventory.json --run-name mcp_${sm}_v1
done; done
bash scripts/run_tfidf_ngram_experiments.sh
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


## Data sharing

### Run the additional methods

BM25-split:

```bash
python -m scripts.run_experiment --method bm25_split --split dev \
  --top-k 10 20 50 --seed 42 \
  --inventory configs/mcp_inventory.json --run-name bm25_split_dev
```

Keep this repository private until the benchmark and dataset redistribution terms have been checked.

## Team contributions and work division

The project is organized into four complementary workstreams. Each member is
responsible for implementing and evaluating their assigned component, recording
the experiments, analysing failures, and contributing to the final report and
presentation. The member labels below are role labels; add the team members'
names when the final author list is confirmed.

### Member 1 — Lexical retrieval and tool catalogue

**Focus:** build the lexical retrieval baselines and prepare the tool text used
for matching user queries to MCP tool schemas.

**Main responsibilities**
- Prepare and inspect the tool catalogue, verified inventories, and gold-tool
  mappings used by the retrieval experiments.
- Implement and compare TF-IDF, BM25, and BM25-split shortlisting.
- Experiment with schema representations (Basic and Expanded), BM25 parameters,
  and TF-IDF n-gram ranges (unigram, bigram, and trigram).
- Record retrieval metrics, runtime, and representative retrieval errors.

**Main files and outputs**
- `src/shortlisters/schema_text.py`
- `src/shortlisters/tfidf.py`
- `src/shortlisters/bm25.py`
- `src/shortlisters/bm25_split.py`
- `scripts/run_experiment.py`
- `scripts/run_tfidf_ngram_experiments.sh`
- `results/reports/tfidf_ngram_comparison.md`
- `results/reports/experiment_comparison.csv`

The strongest reported lexical result in the current comparison is BM25-split
(All-gold@20: 81.87%). Basic TF-IDF with bigrams or trigrams reaches 77.64%.
These are development-set retrieval results, not official benchmark scores.

### Member 2 — Dense embedding retrieval

**Focus:** develop semantic retrieval so that tools can be retrieved when the
query uses wording different from the tool name or description.

**Main responsibilities**
- Encode tool schemas and user queries using sentence-embedding models.
- Compare pretrained embedding models, query prefixes, and tool-text
  representations.
- Fine-tune the selected embedding model using training data and mined
  same-domain hard negatives; evaluate on the development split.
- Cache tool embeddings, run the model ablations, and analyse dense-retrieval
  errors against the lexical baseline.

**Main files and outputs**
- `src/shortlisters/embeddings.py`
- `scripts/finetune_embeddings.py`
- `scripts/run_member2_all.sh`
- `scripts/member2_summary.py`
- `results/reports/member2_dense_summary.md`
- `models/` and `cache/` (generated artifacts; not committed)

The detailed dense-retrieval configurations, results, and head-to-head error
analysis are documented in
`results/reports/member2_dense_summary.md`.

### Member 3 — Hybrid retrieval and fusion

**Focus:** combine lexical and semantic retrieval to benefit from both exact
term matching and semantic similarity.

**Main responsibilities**
- Integrate Member 1's BM25-split retriever with Member 2's dense embedding
  retriever without duplicating their implementations.
- Implement and compare rank-based fusion (weighted Reciprocal Rank Fusion,
  RRF) and normalized-score fusion.
- Evaluate fusion settings, including component weights and the RRF constant,
  against the standalone lexical and dense systems.
- Inspect cases where one retriever succeeds and the other fails, and use
  these complementary cases to guide hybrid experiments.

**Main files and outputs**
- `src/shortlisters/hybrid.py`
- `scripts/hybrid_sweep.py`
- `tests/` (hybrid fusion and integration tests)
- Hybrid experiment outputs under `results/experiments/hybrid/`, when generated.

The current hybrid implementation uses BM25-split and dense embeddings, with
weighted RRF as its default fusion method. TF-IDF n-gram experiments are
separate lexical experiments and do not automatically change the hybrid.

### Member 4 — Evaluation, reproducibility, and error analysis

**Focus:** ensure that the retrieval methods are compared fairly and that
results can be reproduced and interpreted.

**Main responsibilities**
- Maintain and use the shared evaluation protocol, development split, verified
  inventories, and gold-tool mappings.
- Run comparable experiments with consistent seeds and Top-K cutoffs.
- Track metrics such as All-gold@K, Precision@K, Recall@K, MRR, and runtime.
- Analyse failed queries, missed gold tools, and performance differences across
  capabilities and capability-domain pairs.
- Maintain the experiment comparison, reproducibility instructions, and
  result summaries used in the paper and presentation.

**Main files and outputs**
- `src/evaluation.py`
- `scripts/run_experiment.py`
- `scripts/error_analysis.py`
- `results/reports/experiment_comparison.csv`
- `results/reports/` (experiment summaries and analysis)
- `tests/` (shared regression and evaluation tests)

### Shared responsibilities

All four members should review the shared evaluation protocol, understand the
final system pipeline, check that reported metrics are supported by saved
experiment outputs, and contribute to the paper and presentation. Component
ownership identifies the primary workstream; it does not mean that other
members are excluded from reviewing, testing, or improving that component.

