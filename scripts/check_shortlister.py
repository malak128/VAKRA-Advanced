"""Check that a shortlister satisfies the team contract on exact pair inventories.

Example:
    python -m scripts.check_shortlister \
        --import src.shortlisters.bm25:Bm25Shortlister
"""
import argparse
import importlib
import sys
from pathlib import Path

from src.evaluation import load_tools, load_split_rows
from src.evaluation.contract import check_shortlister
from src.evaluation.evaluator import _build_pair_toolsets


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--import", dest="target", required=True, help="module:Class")
    ap.add_argument("--pairs", type=int, default=5,
                    help="number of capability-domain pairs to check")
    ap.add_argument(
        "--inventory",
        default=str(PROJECT_ROOT / "configs/mcp_inventory.json"),
        help="capability-domain inventory JSON",
    )
    ap.add_argument(
        "--allow-unverified-inventory",
        action="store_true",
        help="allow provisional inventory for testing only",
    )
    args = ap.parse_args()

    if args.pairs < 1:
        ap.error("--pairs must be at least 1")

    try:
        module, cls = args.target.split(":")
        factory = getattr(importlib.import_module(module), cls)

        tools = load_tools()
        rows = load_split_rows("dev")

        rows_by_pair, pair_tools, source, verified = _build_pair_toolsets(
            tools,
            rows,
            inventory_path=args.inventory,
            allow_unverified_inventory=args.allow_unverified_inventory,
        )

        if not verified and not args.allow_unverified_inventory:
            raise ValueError("Inventory is not verified.")

        print(f"Inventory source: {source}")
        print(f"Inventory verified: {verified}")
        print(f"Available capability-domain pairs: {len(rows_by_pair)}")

        failed = False
        checked = 0

        for pair in sorted(rows_by_pair):
            scoped_tools = pair_tools[pair]
            queries = [row["query"] for row in rows_by_pair[pair][:3]]

            problems = check_shortlister(factory, scoped_tools, queries)

            print(
                ("FAIL" if problems else "PASS"),
                f"{pair} — {len(scoped_tools)} tools",
            )

            for problem in problems:
                print("   -", problem)

            failed |= bool(problems)
            checked += 1

            if checked >= args.pairs:
                break

        print(f"\nChecked {checked} capability-domain pairs.")
        sys.exit(1 if failed else 0)

    except Exception as exc:
        print(f"Contract check could not complete: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
