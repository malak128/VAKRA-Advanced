"""Tabulate Member 4 reranker runs against the baselines on the dev split.

Reads results/experiments/reranker/dev/*/metrics.json and prints a markdown
table of All-Gold@10/20/50, MRR@20 and latency. Baseline rows (dense, hybrid)
are passed in so the comparison lives in one place.
"""
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Reference numbers from Member 2 (dense) and Member 3 (hybrid) dev runs.
REFERENCE = [
    ("BM25-split (M1)", 70.39, 81.87, 93.66, 0.4933, None),
    ("Dense ft_s2 (M2)", 89.12, 94.56, 99.70, 0.7389, None),
    ("Hybrid best (M3)", 89.73, 94.86, 99.40, 0.7278, None),
]


def pct(x):
    return round(100 * x, 2) if x is not None else None


def load_run(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    o = d.get("overall", {})
    meta = d.get("metadata", {})
    lat = meta.get("query_latency_ms", {}) or {}

    def ag(k):
        return pct(o.get(str(k), {}).get("all_gold"))

    mrr20 = o.get("20", {}).get("mrr")
    return (
        Path(path).parent.name,
        ag(10),
        ag(20),
        ag(50),
        round(mrr20, 4) if mrr20 is not None else None,
        round(lat.get("p95", 0) or 0, 1),
    )


def main():
    rows = list(REFERENCE)
    for mp in sorted(glob.glob(str(ROOT / "results/experiments/reranker/dev/*/metrics.json"))):
        rows.append(load_run(mp))

    header = ["method", "AG@10", "AG@20", "AG@50", "MRR@20", "p95 ms"]
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        cells = [str(r[0])] + [("" if v is None else str(v)) for v in r[1:]]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
