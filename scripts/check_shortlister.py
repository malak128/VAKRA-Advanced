"""Check that a shortlister class satisfies the team contract on real data.

    python -m scripts.check_shortlister --import src.shortlisters.bm25:Bm25Shortlister
Exit code 0 = pass. Run this BEFORE opening a pull request.
"""
import argparse
import importlib
import sys

from src.evaluation import load_tools, load_split_rows
from src.evaluation.contract import check_shortlister


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--import", dest="target", required=True, help="module:Class")
    ap.add_argument("--pairs", type=int, default=5, help="number of pairs to spot-check")
    args = ap.parse_args()
    module, cls = args.target.split(":")
    factory = getattr(importlib.import_module(module), cls)
    tools, rows = load_tools(), load_split_rows("dev")
    seen, failed = set(), False
    for row in rows:
        pair = (row["capability"], row["domain"])
        if pair in seen:
            continue
        seen.add(pair)
        pool = [t for t in tools if t["domain"] == row["domain"]]
        qs = [r["query"] for r in rows if (r["capability"], r["domain"]) == pair][:3]
        problems = check_shortlister(factory, pool, qs)
        print(("FAIL" if problems else "ok  "), pair)
        for p in problems:
            print("     -", p)
        failed |= bool(problems)
        if len(seen) >= args.pairs:
            break
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
