"""Quantitative error analysis from a saved run directory.

    python -m scripts.error_analysis results/experiments/bm25/dev/mcp_basic_v1 --k 20
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--k", type=int, default=20)
    a = ap.parse_args()
    d = Path(a.run_dir)
    m = json.loads((d / "metrics.json").read_text())
    preds = [json.loads(l) for l in (d / "predictions.jsonl").open()]
    k = str(a.k)
    print(f"== {d}  (all-gold@{k})")
    print("By capability:")
    for cap, v in m["by_capability"].items():
        print(f"  {cap:36s} {v[k]['all_gold']*100:5.1f}%  n={v[k]['num_tasks']}")
    pairs = sorted(m["by_capability_domain"].items(), key=lambda kv: kv[1][k]["all_gold"])
    print("Weakest pairs (n>=5):")
    for pair, v in [p for p in pairs if p[1][k]["num_tasks"] >= 5][:8]:
        print(f"  {pair:60s} {v[k]['all_gold']*100:5.1f}%  n={v[k]['num_tasks']}")
    miss_tools, by_ngold = Counter(), {}
    for p in preds:
        ranked = p["ranked_tools"][: a.k]
        gold = p["resolved_gold_tools"]
        missed = [g for g in gold if g not in ranked]
        s = by_ngold.setdefault(len(gold), [0, 0]); s[1] += 1
        if not missed:
            s[0] += 1
        miss_tools.update(missed)
    print("All-gold hit rate by number of gold tools (hits, tasks):")
    for n, (h, t) in sorted(by_ngold.items()):
        print(f"  {n} gold tool(s): {h}/{t} = {h/t*100:.1f}%")
    print("Most frequently missed gold tools:", miss_tools.most_common(5))


if __name__ == "__main__":
    main()
