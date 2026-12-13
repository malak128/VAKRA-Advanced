"""Member 3: is the hybrid really better? Compare saved runs on the dev split.

Prints the official metrics side by side and a paired win/loss count per task
(how many tasks the hybrid fixes vs breaks relative to each other run).

Example:
  python -m scripts.member3_compare \
      --hybrid hybrid/member3_rrf_ft_s42 \
      --others bm25_split/bm25_split_dev embeddings/bge_small_ft_s42
Run names are  <method>/<run_name>  under results/experiments/<method>/dev/.
"""
import argparse
import json
from pathlib import Path

ROOT = Path("results/experiments")


def load(run):
    method, name = run.split("/", 1)
    d = ROOT / method / "dev" / name
    metrics = json.loads((d / "metrics.json").read_text())
    preds = {r["uuid"]: r for r in map(json.loads, (d / "predictions.jsonl").open())}
    return metrics, preds


def hit(rec, k):
    return set(rec["resolved_gold_tools"]) <= set(rec["ranked_tools"][:k])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hybrid", required=True)
    ap.add_argument("--others", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=20)
    a = ap.parse_args()

    runs = [a.hybrid] + a.others
    data = {r: load(r) for r in runs}
    print(f"{'run':<44}{'@10':>8}{'@20':>8}{'@50':>8}{'Rec@20':>8}{'MRR@20':>9}")
    for r in runs:
        o = data[r][0]["overall"]
        print(f"{r:<44}{o['10']['all_gold']*100:>8.2f}{o['20']['all_gold']*100:>8.2f}"
              f"{o['50']['all_gold']*100:>8.2f}{o['20']['recall']*100:>8.2f}{o['20']['mrr']:>9.4f}")

    print(f"\nPaired comparison at k={a.k} (same {len(data[a.hybrid][1])} dev tasks):")
    hp = data[a.hybrid][1]
    for r in a.others:
        op = data[r][1]
        both = fixed = broke = neither = 0
        for u, rec in hp.items():
            h, o = hit(rec, a.k), hit(op[u], a.k)
            both += h and o
            fixed += h and not o
            broke += (not h) and o
            neither += (not h) and not o
        print(f"  hybrid vs {r}: both right {both} | hybrid fixes {fixed} | hybrid breaks {broke} | both wrong {neither}")
    print("\nRule of thumb: a gain of 1-2 tasks (fixes - breaks) out of ~331 is noise, not a real improvement.")


if __name__ == "__main__":
    main()
