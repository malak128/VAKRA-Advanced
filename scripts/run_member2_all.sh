#!/usr/bin/env bash
# Member 2 (V2): every dense-retrieval experiment, in order. Dev split only.
# Runtime on a laptop CPU: roughly 1-3 hours in total (fine-tuning is the slow part).
set -euo pipefail
C="--method embeddings --split dev --top-k 1 5 10 20 50 --seed 42 --inventory configs/mcp_inventory.json --overwrite"
run() { echo; echo "=== $1 ==="; python -m scripts.run_experiment $C --run-name "$@"; }

# 1) Pretrained baseline
run bge_small_default

# 2) Ablation: query instruction prefix
run bge_small_noprefix --embedding-query-prefix none

# 3) Ablation: tool text representation
for tm in name name_desc full; do run bge_small_text_$tm --embedding-text-mode $tm; done

# 4) Ablation: model
run minilm_full --embedding-model sentence-transformers/all-MiniLM-L6-v2 --embedding-text-mode full
run bge_base_full --embedding-model BAAI/bge-base-en-v1.5 --embedding-text-mode full

# 5) Advanced: fine-tune on TRAIN split, 3 seeds, evaluate on dev
for s in 42 1 2; do
  python -m scripts.finetune_embeddings --seed $s --hard-negatives --output models/bge_small_ft_s$s
  run bge_small_ft_s$s --embedding-model models/bge_small_ft_s$s --embedding-text-mode full --embedding-query-prefix none
done

# 6) Error analysis on the best run (edit if another run wins)
python -m scripts.error_analysis results/experiments/embeddings/dev/bge_small_ft_s42 --k 20
python -m scripts.member2_summary
