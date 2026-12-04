#!/usr/bin/env bash
# Member 2 (V2) dense-retrieval experiment grid on the 331-task dev split.
# Change ONE factor at a time against the default (bge-small, bm25_split text, auto prefix).
set -euo pipefail
COMMON="--method embeddings --split dev --top-k 1 5 10 20 50 --seed 42 --inventory configs/mcp_inventory.json"

# 1) Default model and text, effect of the BGE query instruction
python -m scripts.run_experiment $COMMON --run-name bge_small_default
python -m scripts.run_experiment $COMMON --embedding-query-prefix none --run-name bge_small_noprefix

# 2) Tool-text representation
for tm in name name_desc full; do
  python -m scripts.run_experiment $COMMON --embedding-text-mode $tm --run-name bge_small_text_$tm
done

# 3) Model comparison (keep the best text mode from step 2; edit TM below)
TM=${TM:-bm25_split}
python -m scripts.run_experiment $COMMON --embedding-text-mode $TM --embedding-model sentence-transformers/all-MiniLM-L6-v2 --run-name minilm_$TM
python -m scripts.run_experiment $COMMON --embedding-text-mode $TM --embedding-model BAAI/bge-base-en-v1.5 --run-name bge_base_$TM
