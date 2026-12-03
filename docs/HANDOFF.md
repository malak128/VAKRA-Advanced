# Team handoff: shared evaluation foundation (Member 1)

Status date: 3 Dec 2026. Branch: `feature/member1-evaluation`.

## 1. What you can rely on
| Item | Where | Evidence it works |
|---|---|---|
| 2,206 tasks, 70/15/15 split (seed 42), 331 dev / 331 internal test | `configs/internal_splits.json` | `tests/test_schema_and_inventory.py::test_splits_partition_all_tasks` |
| Gold labels resolve to tools (3 audited aliases) | `configs/gold_tool_aliases.json` | same file, `test_inventory_verified_and_covers_every_pair_and_gold_tool` |
| MCP-verified tool inventory for all 68 (capability, domain) pairs | `configs/mcp_inventory.json` | produced by real `session.list_tools()` calls (`scripts/extract_mcp_inventory.py`) |
| Pair-scoped evaluator + metrics (all-gold, P, R, MRR @k, latency) | `src/evaluation/` | 18 unit/integration tests |
| Contract checker for new methods | `scripts/check_shortlister.py` | exits non-zero on violations |

Important inventory fact: IBM's MCP wrapper exposes every endpoint whose path starts with `/v1/<domain>`.
So the `world` pair has **236** tools (89 `world` + 147 `world_development_indicators`). All other pairs match the catalogue exactly.
No Docker or database is needed to list tools or to run retrieval experiments.

## 2. The contract your method must satisfy
```python
class MyShortlister:
    def __init__(self, top_k=20, **config): ...
    def fit(self, tools): ...            # tools = list of schema dicts of ONE pair (exact inventory)
    def rank(self, query, top_k=20): ... # ordered list[str] of tool names, no duplicates, only from `tools`
```
Register it in `METHODS` in `scripts/run_experiment.py` and record every hyper-parameter in `method_config`.
Check before every PR: `python -m scripts.check_shortlister --import src.shortlisters.<file>:<Class>`.

## 3. Rules
1. Tune on `dev` only. `internal_test` is run once, by the coordinator, after methods are frozen (`--final-comparison`).
2. Always run with `--inventory configs/mcp_inventory.json`. Runs without it are labelled provisional and must not be reported.
3. Every experiment gets a unique `--run-name`; commit `metrics.json` (small). Never commit caches, embeddings, `.venv`, data.
4. Fixed seeds: use `--seed 42` plus two more seeds (1, 2) for anything stochastic (training, sampling). TF-IDF and BM25 are deterministic.
5. Pull request to `main`, reviewed by another member, with the numbers in the PR description.

## 4. What each member delivers (acceptance checklist)
- Code passing `check_shortlister` and `python -m unittest discover -s tests`.
- >= 3 controlled variants (course rule: each result attributable to one change), run on dev with the verified inventory.
- `metrics.json`, `predictions.jsonl`, `errors.jsonl` for each variant under `results/experiments/<method>/dev/<run>/`.
- Output of `python -m scripts.error_analysis <run_dir>` plus 5 hand-read failure examples.
- Fit time and latency (already in `metrics.json`).
- A paragraph for the paper: method, configuration, results, limitations.

## 5. Baselines to beat (dev, all-gold@k, verified inventory, `basic` text)
| Method | @10 | @20 | @50 |
|---|---:|---:|---:|
| TF-IDF | 64.35 | 75.83 | 92.75 |
| BM25 | 66.47 | 77.04 | 93.35 |
BM25 @20: capability 2 = 83.5%, capability 3 (multi-hop) = 42.3%. Two-gold-tool tasks: 43.1% vs 83.5% for one-gold-tool tasks.
Retrieval all-gold@k is NOT the official VAKRA metric.
