import argparse
from functools import partial
import random
from datetime import datetime, timezone
from pathlib import Path

from src.shortlisters.tfidf import TfidfShortlister
from src.shortlisters.bm25 import Bm25Shortlister

from src.evaluation import (
    load_tools,
    load_split_rows,
    run_evaluation,
)


METHODS = {
    "tfidf": TfidfShortlister,
    "bm25": Bm25Shortlister,
}


def set_seed(seed):
    random.seed(seed)

    import numpy as np
    np.random.seed(seed)

    # PyTorch is optional. Seed it when an implementation uses it.
    try:
        import torch
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a reproducible VAKRA retrieval experiment."
    )

    parser.add_argument(
        "--method",
        required=True,
        choices=sorted(METHODS),
    )

    parser.add_argument(
        "--split",
        default="dev",
        choices=["train", "dev", "internal_test"],
    )

    parser.add_argument(
        "--top-k",
        type=int,
        nargs="+",
        default=[10, 20, 50],
    )

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--final-comparison",
        action="store_true",
        help="Allow evaluation on the reserved internal test split.",
    )

    parser.add_argument(
        "--schema-mode",
        default="basic",
        choices=["basic", "expanded"],
        help="Tool text representation used by the lexical shortlisters.",
    )

    parser.add_argument("--run-name", default=None)

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing experiment output directory.",
    )

    parser.add_argument(
        "--inventory",
        default=None,
        help="Path to MCP-verified capability-domain tool inventory JSON.",
    )

    parser.add_argument(
        "--allow-unverified-inventory",
        action="store_true",
        help="Allow an inventory marked verified=false for provisional experiments.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.split == "internal_test" and not args.final_comparison:
        raise SystemExit(
            "Internal test evaluation is reserved. "
            "Use --final-comparison only after freezing the methods."
        )

    if any(k <= 0 for k in args.top_k):
        raise SystemExit("All top-k values must be positive.")

    if args.seed < 0:
        raise SystemExit("Seed must be non-negative.")

    set_seed(args.seed)

    tools = load_tools()
    rows = load_split_rows(args.split)

    shortlister_class = METHODS[args.method]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or timestamp

    output_dir = (
        Path("results/experiments")
        / args.method
        / args.split
        / run_name
    )

    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(
                f"Output directory already exists: {output_dir}\n"
                "Choose another --run-name or use --overwrite."
            )

    run_evaluation(
        shortlister_factory=partial(shortlister_class, schema_mode=args.schema_mode),
        tools=tools,
        rows=rows,
        method_name=args.method,
        split_name=args.split,
        ks=args.top_k,
        seed=args.seed,
        output_dir=output_dir,
        inventory_path=args.inventory,
        allow_unverified_inventory=args.allow_unverified_inventory,
        method_config={
            "constructor_top_k": max(args.top_k),
            "schema_mode": args.schema_mode,
        },
    )


if __name__ == "__main__":
    main()
