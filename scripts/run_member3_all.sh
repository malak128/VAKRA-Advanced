#!/usr/bin/env bash
# Member 3: hybrid (BM25-split + dense) experiments on the DEV split, using Member 2's model.
# Run from the repo root:  bash scripts/run_member3_all.sh
set -euo pipefail
FT=models/bge_small_ft_s1
if [ ! -s "$FT/model.safetensors" ] || [ "$(stat -c%s "$FT/model.safetensors")" -lt 1000000 ]; then
  echo "ERROR: $FT/model.safetensors is missing or still a Git-LFS placeholder. Run the 'download model' cell first."; exit 1
fi
INV="--inventory configs/mcp_inventory.json"
FTARGS="--embedding-model $FT --embedding-text-mode full --embedding-query-prefix none"
BASE="--split dev --top-k 1 5 10 20 50 --seed 42 $INV --overwrite"
run() { name=$1; shift; echo; echo "=== $name ==="; python -m scripts.run_experiment --method hybrid $BASE --run-name "$name" "$@"; }

# 0) Sanity: dense-only with this model must reproduce Member 2's bge_small_ft_s1 (~94.3% All-Gold@20)
echo "=== dense-only sanity check ==="
python -m scripts.run_experiment --method embeddings $BASE $FTARGS --run-name member3_dense_check_s1

# 1) Fast fusion sweep (scores each dev query once, tries 32 fusion settings)
python -m scripts.hybrid_sweep $FTARGS --run-name ft_s1
python -m scripts.hybrid_sweep --run-name pretrained

# 2) Official runs, one change at a time
run member3_rrf_pretrained_default                              # original hybrid, pretrained bge-small
run member3_rrf_ft_s1_default $FTARGS                           # change 1: Member 2's fine-tuned dense model
run member3_rrf10_wd2_s1 $FTARGS --hybrid-rrf-k 10 --hybrid-dense-weight 2.0          # change 2: small rrf_k, heavier dense weight
run member3_score_minmax_wd09_s1 $FTARGS --hybrid-fusion score --hybrid-normalize minmax \
    --hybrid-bm25-weight 0.1 --hybrid-dense-weight 0.9                                 # change 3: score fusion

python -m scripts.error_analysis results/experiments/hybrid/dev/member3_rrf10_wd2_s1 --k 20
