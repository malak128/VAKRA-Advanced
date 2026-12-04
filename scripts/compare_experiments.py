import csv
import json
from pathlib import Path

ROOT = Path("results/experiments")
OUTPUT = Path("results/reports/experiment_comparison.csv")

# Explicitly select the intended 10 runs.
RUNS = [
    ("tfidf", "dev", "mcp_basic_v1"),
    ("bm25", "dev", "member1_bm25_tuning_baseline"),
    ("bm25", "dev", "member1_bm25_tuning_k1_1_b_0p75"),
    ("bm25", "dev", "member1_bm25_tuning_k1_2_b_0p75"),
    ("bm25", "dev", "member1_bm25_tuning_k1_1p5_b_0p50"),
    ("bm25", "dev", "member1_bm25_tuning_k1_1p5_b_1"),
    ("bm25", "dev", "member1_bm25_tuning_k1_2_b_0p50"),
    ("bm25_split", "dev", "bm25_split_dev"),
    ("embeddings", "dev", "embeddings_dev"),
    ("hybrid", "dev", "hybrid_dev"),
]


def load_record(method, split, experiment):
    path = ROOT / method / split / experiment / "metrics.json"

    if not path.exists():
        raise FileNotFoundError(f"Missing experiment metrics: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    metadata = data["metadata"]
    config = metadata.get("method_config", {})
    overall = data["overall"]

    if not metadata.get("inventory_verified", False):
        raise ValueError(f"Unverified inventory in {path}")

    at10 = overall["10"]
    at20 = overall["20"]
    at50 = overall["50"]

    latency = metadata.get("query_latency_ms") or {}

    return {
        "method": metadata.get("method", method),
        "split": metadata.get("split", split),
        "experiment": experiment,
        "inventory_verified": metadata.get("inventory_verified"),
        "seed": metadata.get("seed"),
        "num_tasks": metadata.get("num_tasks"),
        "num_domains": metadata.get("num_domains"),
        "num_capability_domain_pairs": metadata.get(
            "num_capability_domain_pairs"
        ),
        "constructor_top_k": config.get("constructor_top_k"),
        "schema_mode": config.get("schema_mode"),
        "bm25_k1": config.get("bm25_k1"),
        "bm25_b": config.get("bm25_b"),
        "bm25_split_k1": config.get("bm25_split_k1"),
        "bm25_split_b": config.get("bm25_split_b"),
        "embedding_model_name": config.get("embedding_model_name"),
        "embedding_batch_size": config.get("embedding_batch_size"),
        "hybrid_rrf_k": config.get("hybrid_rrf_k"),
        "hybrid_bm25_weight": config.get("hybrid_bm25_weight"),
        "hybrid_dense_weight": config.get("hybrid_dense_weight"),
        "fit_seconds": metadata.get("fit_seconds_total"),
        "mean_latency_ms": latency.get("mean"),
        "median_latency_ms": latency.get("median"),
        "p95_latency_ms": latency.get("p95"),
        "all_gold_at_10": at10.get("all_gold"),
        "all_gold_at_20": at20.get("all_gold"),
        "all_gold_at_50": at50.get("all_gold"),
        "precision_at_20": at20.get("precision"),
        "recall_at_20": at20.get("recall"),
        "mrr_at_20": at20.get("mrr"),
    }


rows = []
for run in RUNS:
    try:
        rows.append(load_record(*run))
    except FileNotFoundError as exc:
        print(f"WARNING: skipped, run not found: {exc}")
if not rows:
    raise SystemExit("No experiment runs found.")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {len(rows)} experiment records to {OUTPUT}")
print("\nMain method comparison:")

for row in rows:
    if row["method"] in {"tfidf", "bm25", "bm25_split", "embeddings", "hybrid"}:
        print(
            f'{row["method"]:12} '
            f'@20={row["all_gold_at_20"]:.4f} '
            f'MRR={row["mrr_at_20"]:.4f} '
            f'fit={row["fit_seconds"]:.3f}s '
            f'latency={row["mean_latency_ms"]}ms'
        )

print("\nAll selected runs have verified inventories.")
