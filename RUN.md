# Member 4 (V4) — Cross-Encoder Reranker

## Headline result (dev, 331 tasks, seed 42)
| method | All-Gold@10 | All-Gold@20 | MRR@20 | p95 ms |
|---|---:|---:|---:|---:|
| BM25-split (M1) | 70.39 | 81.87 | 0.493 | — |
| Dense ft (M2) | 89.12 | 94.56 | 0.739 | — |
| Hybrid (M3) | 89.73 | 94.86 | 0.728 | — |
| **Your fine-tuned reranker** | **90.03** | **95.17** | 0.738 | 44 |

## Files
- `src/shortlisters/reranker.py` — the two-stage reranker (shared `fit`/`rank` contract)
- `scripts/finetune_reranker.py` — fine-tunes a cross-encoder on the VAKRA train split
- `scripts/member4_compare.py` — prints the comparison table
- `tests/test_reranker.py` — unit tests (offline, 7 tests)
- `scripts/run_experiment.py` — edited to register the `reranker` method
- `models/ce_vakra_minilm/` — your trained cross-encoder (already included)

---

## 1. One-time setup
Python 3.12 and the needed packages are already installed on this machine. If you
ever move to a fresh machine, install them with:
```powershell
pip install -r requirements.txt -r requirements-embeddings.txt
pip install datasets        # only needed to re-run fine-tuning
```

## 2. Run the tests (fast, no models downloaded)
```powershell
python -m pytest tests/test_reranker.py -q
```

## 3. Reproduce the winning result (fine-tuned reranker on dev)
```powershell
python scripts/run_experiment.py --method reranker --split dev --embedding-model models/bge_small_ft_s2 --inventory configs/mcp_inventory.json --cross-encoder-model models/ce_vakra_minilm --reranker-text-mode name_desc --run-name my_rerank_ft --overwrite
```

## 4. The ablation runs (why generic rerankers fail, when reranking helps)
```powershell
# generic reranker on the fine-tuned dense (hurts)
python scripts/run_experiment.py --method reranker --split dev --embedding-model models/bge_small_ft_s2 --inventory configs/mcp_inventory.json --cross-encoder-model BAAI/bge-reranker-base --reranker-text-mode name_desc --run-name my_rerank_generic_ftdense --overwrite

# generic reranker rescues weak BM25 (helps +4.8)
python scripts/run_experiment.py --method reranker --split dev --reranker-base bm25_split --inventory configs/mcp_inventory.json --cross-encoder-model BAAI/bge-reranker-base --reranker-text-mode name_desc --run-name my_rerank_bm25 --overwrite
```

## 5. Re-train the cross-encoder from scratch (optional, ~a few min on your GPU)
```powershell
python scripts/finetune_reranker.py --output-dir models/ce_vakra_minilm
```

## 6. See the comparison table
```powershell
python scripts/member4_compare.py
```


git push -u origin feature/member4-reranker
```
Then open a pull request on GitHub and have your backup (Member 3) review it.

> Note: this folder is kept **out of OneDrive** on purpose, so git and the large
> model files don't conflict with cloud sync.
