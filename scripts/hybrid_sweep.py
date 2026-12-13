"""Member 3: fast fusion sweep on the DEV split.

Encodes/scores every dev query ONCE with BM25-split and the dense model, then tries
many fusion settings on the cached score vectors (seconds, no re-encoding).
Use it to choose a small number of configurations, then run each chosen config
through the official evaluator (scripts.run_experiment --method hybrid ...) so the
saved metrics.json / predictions.jsonl / errors.jsonl are comparable with the others.

Example (fine-tuned dense model from Member 2):
  python -m scripts.hybrid_sweep --embedding-model models/bge_small_ft_s42 \
      --embedding-text-mode full --embedding-query-prefix none \
      --inventory configs/mcp_inventory.json --run-name ft_s42

Only train/dev are allowed here; the internal test split is never touched.
"""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from src.evaluation import load_split_rows, load_tools
from src.evaluation.evaluator import (
    _build_pair_toolsets,
    _pair,
    load_gold_aliases,
    resolve_gold_rows,
)
from src.evaluation.metrics import query_metrics
from src.shortlisters.hybrid import HybridShortlister, fuse_scores

KS = (10, 20, 50)


def collect(rows, pair_tools, aliases, **hybrid_kwargs):
    """Per-query component score vectors: list of dicts."""
    metric_rows, _ = resolve_gold_rows(rows, pair_tools, aliases)
    by_pair = {}
    for row in metric_rows:
        by_pair.setdefault(_pair(row), []).append(row)
    records = []
    for pair in sorted(by_pair):
        model = HybridShortlister(top_k=max(KS), **hybrid_kwargs).fit(pair_tools[pair])
        for row in by_pair[pair]:
            bm25, dense = model.component_scores(row["query"])
            records.append({
                "uuid": row["uuid"], "capability": pair[0], "names": model._names,
                "gold": row["gold_tools"], "bm25": bm25, "dense": dense,
            })
        print(f"scored {pair}: {len(by_pair[pair])} queries", flush=True)
    return records


def evaluate(records, fusion, rrf_k=60, wb=1.0, wd=1.0, normalize="minmax", ks=KS):
    """Macro metrics over `records` for one fusion setting."""
    hits = {k: [] for k in ks}
    mrr20 = []
    rec20 = []
    for r in records:
        fused = fuse_scores(r["bm25"], r["dense"], fusion, rrf_k, wb, wd, normalize)
        order = np.argsort(-fused, kind="stable")
        ranked = [r["names"][int(i)] for i in order[: max(ks)]]
        for k in ks:
            hits[k].append(query_metrics(r["gold"], ranked, k)["all_gold"])
        m = query_metrics(r["gold"], ranked, 20)
        mrr20.append(m["mrr"])
        rec20.append(m["recall"])
    out = {f"all_gold@{k}": 100 * float(np.mean(hits[k])) for k in ks}
    out["recall@20"] = 100 * float(np.mean(rec20))
    out["mrr@20"] = float(np.mean(mrr20))
    return out


def build_grid():
    grid = [("bm25_only", dict(fusion="rrf", wb=1.0, wd=0.0)),
            ("dense_only", dict(fusion="rrf", wb=0.0, wd=1.0))]
    for rrf_k, wd in product((10, 30, 60, 100), (1.0, 1.5, 2.0, 3.0, 5.0)):
        grid.append((f"rrf_k{rrf_k}_wd{wd}", dict(fusion="rrf", rrf_k=rrf_k, wb=1.0, wd=wd)))
    for norm, wd in product(("minmax", "zscore"), (0.5, 0.6, 0.7, 0.8, 0.9)):
        grid.append((f"score_{norm}_wd{wd}", dict(fusion="score", normalize=norm, wb=round(1 - wd, 2), wd=wd)))
    return grid


def oracle(records, k=20):
    """Upper bound: a task counts if EITHER retriever alone gets all gold in top-k."""
    ok = []
    for r in records:
        got = []
        for key in ("bm25", "dense"):
            order = np.argsort(-r[key], kind="stable")[:k]
            got.append(set(r["gold"]) <= {r["names"][int(i)] for i in order})
        ok.append(any(got))
    return 100 * float(np.mean(ok))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev", choices=["train", "dev"])
    ap.add_argument("--inventory", default="configs/mcp_inventory.json")
    ap.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--embedding-text-mode", default="bm25_split",
                    choices=["name", "name_desc", "full", "bm25_split"])
    ap.add_argument("--embedding-query-prefix", default="auto")
    ap.add_argument("--embedding-cache-dir", default="cache/embeddings")
    ap.add_argument("--run-name", default="sweep")
    ap.add_argument("--out-dir", default="results/reports")
    args = ap.parse_args()

    tools, rows = load_tools(), load_split_rows(args.split)
    _, pair_tools, _, verified = _build_pair_toolsets(tools, rows, args.inventory)
    if not verified:
        raise SystemExit("Inventory is not verified; refusing to run.")
    records = collect(
        rows, pair_tools, load_gold_aliases(),
        model_name=args.embedding_model, text_mode=args.embedding_text_mode,
        query_prefix=args.embedding_query_prefix,
        cache_dir=None if args.embedding_cache_dir == "none" else args.embedding_cache_dir,
    )

    results = []
    for name, cfg in build_grid():
        results.append({"config": name, **cfg, **evaluate(records, **cfg)})
    results.sort(key=lambda r: (r["all_gold@20"], r["mrr@20"]), reverse=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"member3_hybrid_sweep_{args.run_name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for r in results for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    print(f"\nOracle (either retriever correct) all-gold@20: {oracle(records):.2f}%")
    print(f"{'config':<26}{'@10':>8}{'@20':>8}{'@50':>8}{'MRR@20':>9}")
    for r in results[:12]:
        print(f"{r['config']:<26}{r['all_gold@10']:>8.2f}{r['all_gold@20']:>8.2f}"
              f"{r['all_gold@50']:>8.2f}{r['mrr@20']:>9.4f}")
    for anchor in ("bm25_only", "dense_only"):
        r = next(x for x in results if x["config"] == anchor)
        print(f"{'['+anchor+']':<26}{r['all_gold@10']:>8.2f}{r['all_gold@20']:>8.2f}"
              f"{r['all_gold@50']:>8.2f}{r['mrr@20']:>9.4f}")
    print(f"\nSaved {csv_path}")
    (out_dir / f"member3_hybrid_sweep_{args.run_name}.json").write_text(
        json.dumps({"args": vars(args), "oracle_all_gold@20": oracle(records), "best": results[0]}, indent=2))


if __name__ == "__main__":
    main()
