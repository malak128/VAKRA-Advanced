#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. These experiments use the same dev split,
# seed, verified MCP inventory, and Top-K cutoffs as the lexical baselines.
for schema in basic expanded; do
  for max_n in 2 3; do
    run_name="mcp_${schema}_ngram_1_${max_n}_v1"
    python -m scripts.run_experiment \
      --method tfidf \
      --split dev \
      --schema-mode "$schema" \
      --tfidf-ngram-min 1 \
      --tfidf-ngram-max "$max_n" \
      --top-k 1 5 10 20 50 \
      --seed 42 \
      --inventory configs/mcp_inventory.json \
      --run-name "$run_name"
  done
done
