"""Member 2 report: one table of every dense run vs. BM25-split, seed mean/std
for fine-tuned runs, and a head-to-head (dense vs. BM25-split) with examples.

Writes results/reports/member2_dense_summary.md
Usage: python -m scripts.member2_summary [--best RUN_NAME] [--k 20]
"""

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path("results/experiments")
BASELINE = ROOT / "bm25_split/dev/bm25_split_dev"
OUT = Path("results/reports/member2_dense_summary.md")


def metrics(run_dir):
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def hits(run_dir, k):
    result = {}
    for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        gold = set(r.get("resolved_gold_tools") or r["gold_tools"])
        result[r["uuid"]] = (gold <= set(r["ranked_tools"][:k]), r)
    return result


def row(name, m, k):
    o = m["overall"]
    def g(kk, f):
        return o.get(str(kk), {}).get(f, float("nan"))
    return (f"| {name} | {g(10,'all_gold')*100:.2f}% | {g(k,'all_gold')*100:.2f}% | "
            f"{g(50,'all_gold')*100:.2f}% | {g(k,'recall')*100:.2f}% | {g(k,'mrr'):.4f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", default=None, help="Dense run for head-to-head (default: best All-Gold@k).")
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()
    k = args.k

    runs = sorted(p for p in (ROOT / "embeddings/dev").glob("*") if (p / "metrics.json").exists())
    if not runs:
        raise SystemExit("No embeddings runs found. Run scripts/run_member2_all.sh first.")

    lines = ["# Member 2: dense retrieval results (dev, 331 tasks)", "",
             f"| Run | All-Gold@10 | All-Gold@{k} | All-Gold@50 | Recall@{k} | MRR@{k} |",
             "|---|---:|---:|---:|---:|---:|"]
    if BASELINE.exists():
        lines.append(row("BM25-split (Member 1 baseline)", metrics(BASELINE), k))
    scores = {}
    for r in runs:
        m = metrics(r)
        scores[r.name] = m["overall"][str(k)]["all_gold"]
        lines.append(row(r.name, m, k))

    ft = [v for n, v in scores.items() if "_ft_s" in n]
    if len(ft) >= 2:
        lines += ["", f"Fine-tuned over {len(ft)} seeds: All-Gold@{k} mean "
                  f"{statistics.mean(ft)*100:.2f}% ± {statistics.stdev(ft)*100:.2f} (std)."]

    best = args.best or max(scores, key=scores.get)
    if BASELINE.exists():
        dense, lex = hits(ROOT / "embeddings/dev" / best, k), hits(BASELINE, k)
        common = dense.keys() & lex.keys()
        groups = {
            "dense right, BM25 wrong": [u for u in common if dense[u][0] and not lex[u][0]],
            "BM25 right, dense wrong": [u for u in common if lex[u][0] and not dense[u][0]],
            "both wrong": [u for u in common if not lex[u][0] and not dense[u][0]],
        }
        both = sum(1 for u in common if lex[u][0] and dense[u][0])
        lines += ["", f"## Head-to-head at k={k}: `{best}` vs BM25-split", "",
                  f"- both right: {both}"]
        lines += [f"- {g}: {len(us)}" for g, us in groups.items()]
        lines += [f"- oracle (either right): {(both + len(groups['dense right, BM25 wrong']) + len(groups['BM25 right, dense wrong'])) / len(common) * 100:.2f}%"
                  "  ← upper bound a hybrid could reach", ""]
        for g, us in groups.items():
            lines += [f"### Examples: {g}", ""]
            for u in sorted(us)[:5]:
                r = dense[u][1]
                lines += [f"- **Q:** {r['query']}  ",
                          f"  gold: `{', '.join(sorted(r.get('resolved_gold_tools') or r['gold_tools']))}`  ",
                          f"  dense top-3: `{', '.join(r['ranked_tools'][:3])}`  ",
                          f"  BM25 top-3: `{', '.join(lex[u][1]['ranked_tools'][:3])}`"]
            lines.append("")
        Path("results/reports").mkdir(parents=True, exist_ok=True)
        (Path("results/reports") / "member2_dense_wins_uuids.json").write_text(
            json.dumps(groups["dense right, BM25 wrong"], indent=1))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
