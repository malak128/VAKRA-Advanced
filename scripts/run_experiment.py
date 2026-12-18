import argparse
from functools import partial
import random
from datetime import datetime, timezone
from pathlib import Path

from src.evaluation import (
    load_tools,
    load_split_rows,
    run_evaluation,
)


# Store import paths instead of importing every method at startup.
# This keeps optional dependencies isolated to the methods that need them.
METHODS = {
    "tfidf": ("src.shortlisters.tfidf", "TfidfShortlister"),
    "bm25": ("src.shortlisters.bm25", "Bm25Shortlister"),
    "bm25_split": ("src.shortlisters.bm25_split", "Bm25SplitShortlister"),
    "embeddings": ("src.shortlisters.embeddings", "EmbeddingShortlister"),
    "hybrid": ("src.shortlisters.hybrid", "HybridShortlister"),
    "reranker": ("src.shortlisters.reranker", "RerankerShortlister"),
    "llm_caller": ("src.shortlisters.llm_select", "LlmToolCallerShortlister"),
    "llm_verifier": ("src.shortlisters.llm_select", "LlmVerifierShortlister"),
}


def get_shortlister_class(method):
    module_name, class_name = METHODS[method]
    module = __import__(module_name, fromlist=[class_name])
    return getattr(module, class_name)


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

    parser.add_argument(
        "--bm25-k1",
        type=float,
        default=1.5,
        help="BM25 term-frequency saturation parameter.",
    )

    parser.add_argument(
        "--bm25-b",
        type=float,
        default=0.75,
        help="BM25 document-length normalization parameter.",
    )

    parser.add_argument(
        "--embedding-model",
        default="BAAI/bge-small-en-v1.5",
        help="sentence-transformers model for the embeddings method.",
    )

    parser.add_argument(
        "--embedding-text-mode",
        default="bm25_split",
        choices=["name", "name_desc", "full", "bm25_split"],
        help="How each tool is turned into text before encoding.",
    )

    parser.add_argument(
        "--embedding-query-prefix",
        default="auto",
        help="'auto' (model-recommended), 'none', or a literal prefix string.",
    )

    parser.add_argument("--embedding-batch-size", type=int, default=64)

    parser.add_argument(
        "--embedding-cache-dir",
        default="cache/embeddings",
        help="Tool-vector cache directory; pass 'none' to disable.",
    )

    # Hybrid (Member 3). The embedding flags above also configure the hybrid's dense half.
    parser.add_argument("--hybrid-fusion", default="rrf", choices=["rrf", "score"])
    parser.add_argument("--hybrid-normalize", default="minmax", choices=["minmax", "zscore"],
                        help="Score normalisation for --hybrid-fusion score.")
    parser.add_argument("--hybrid-rrf-k", type=int, default=60)
    parser.add_argument("--hybrid-bm25-weight", type=float, default=1.0)
    parser.add_argument("--hybrid-dense-weight", type=float, default=1.2)

    # Reranker (Member 4). The embedding flags above configure the dense base.
    parser.add_argument("--reranker-base", default="dense", choices=["dense", "bm25_split"],
                        help="First-stage retriever that proposes candidates for the reranker.")
    parser.add_argument("--reranker-pool-size", type=int, default=50,
                        help="Candidates the cross-encoder reranks.")
    parser.add_argument("--cross-encoder-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2",
                        help="Cross-encoder model for the reranker stage.")
    parser.add_argument("--reranker-text-mode", default="full",
                        choices=["name", "name_desc", "full", "bm25_split"],
                        help="How each tool is turned into text for the cross-encoder.")

    # LLM selector (Member 3 tool-caller / Member 4 verifier), local via Ollama.
    parser.add_argument("--llm-model", default="llama3.2:3b",
                        help="Ollama model for the llm_caller / llm_verifier methods.")
    parser.add_argument("--llm-prompt-mode", default="zero_shot", choices=["zero_shot", "few_shot"],
                        help="Prompting mode for llm_caller (verifier always verifies).")
    parser.add_argument("--llm-base", default=None, choices=["dense", "bm25_split", "reranker"],
                        help="First-stage retriever feeding the LLM selector.")
    parser.add_argument("--llm-few-shot-k", type=int, default=3,
                        help="Few-shot examples sampled from the TRAIN split (few_shot mode).")

    parser.add_argument("--tfidf-ngram-min", type=int, default=1, help="Minimum TF-IDF n-gram size.")
    parser.add_argument("--tfidf-ngram-max", type=int, default=1, help="Maximum TF-IDF n-gram size.")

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

    if args.tfidf_ngram_min < 1 or args.tfidf_ngram_max < args.tfidf_ngram_min:
        raise SystemExit("TF-IDF n-gram bounds must satisfy 1 <= min <= max.")

    if args.bm25_k1 <= 0:
        raise SystemExit("BM25 k1 must be greater than 0.")

    if not 0 <= args.bm25_b <= 1:
        raise SystemExit("BM25 b must be between 0 and 1.")

    set_seed(args.seed)

    tools = load_tools()
    rows = load_split_rows(args.split)

    shortlister_class = get_shortlister_class(args.method)

    # TF-IDF and standard BM25 support the schema_text basic/expanded modes.
    # BM25 additionally exposes k1 and b for parameter tuning.
    if args.method == "embeddings":
        shortlister_factory = partial(
            shortlister_class,
            model_name=args.embedding_model,
            batch_size=args.embedding_batch_size,
            text_mode=args.embedding_text_mode,
            query_prefix=args.embedding_query_prefix,
            cache_dir=None if args.embedding_cache_dir == "none" else args.embedding_cache_dir,
        )
    elif args.method == "hybrid":
        shortlister_factory = partial(
            shortlister_class,
            model_name=args.embedding_model,
            batch_size=args.embedding_batch_size,
            text_mode=args.embedding_text_mode,
            query_prefix=args.embedding_query_prefix,
            cache_dir=None if args.embedding_cache_dir == "none" else args.embedding_cache_dir,
            fusion=args.hybrid_fusion,
            normalize=args.hybrid_normalize,
            rrf_k=args.hybrid_rrf_k,
            bm25_weight=args.hybrid_bm25_weight,
            dense_weight=args.hybrid_dense_weight,
        )
    elif args.method == "bm25":
        shortlister_factory = partial(
            shortlister_class,
            schema_mode=args.schema_mode,
            k1=args.bm25_k1,
            b=args.bm25_b,
        )
    elif args.method == "tfidf":
        shortlister_factory = partial(
            shortlister_class,
            schema_mode=args.schema_mode,
            ngram_range=(args.tfidf_ngram_min, args.tfidf_ngram_max),
        )
    elif args.method == "reranker":
        shortlister_factory = partial(
            shortlister_class,
            base_retriever=args.reranker_base,
            pool_size=args.reranker_pool_size,
            base_model_name=args.embedding_model,
            cross_encoder_name=args.cross_encoder_model,
            text_mode=args.reranker_text_mode,
            base_text_mode=args.embedding_text_mode,
            base_query_prefix=args.embedding_query_prefix,
            batch_size=args.embedding_batch_size,
            cache_dir=None if args.embedding_cache_dir == "none" else args.embedding_cache_dir,
        )
    elif args.method in {"llm_caller", "llm_verifier"}:
        few_shot = []
        if args.llm_prompt_mode == "few_shot":
            import random as _r
            sample = list(load_split_rows("train"))
            _r.Random(args.seed).shuffle(sample)
            few_shot = [(row["query"], list(row["gold_tools"])) for row in sample[: args.llm_few_shot_k]]
        kwargs = dict(
            prompt_mode=args.llm_prompt_mode,
            llm_model=args.llm_model,
            base_model_name=args.embedding_model,
            few_shot_examples=few_shot,
        )
        if args.llm_base:
            kwargs["base_retriever"] = args.llm_base
        shortlister_factory = partial(shortlister_class, **kwargs)
    else:
        shortlister_factory = shortlister_class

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
        shortlister_factory=shortlister_factory,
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
            "schema_mode": args.schema_mode if args.method in {"tfidf", "bm25"} else None,
            "tfidf_ngram_min": args.tfidf_ngram_min if args.method == "tfidf" else None,
            "tfidf_ngram_max": args.tfidf_ngram_max if args.method == "tfidf" else None,
            "bm25_k1": args.bm25_k1 if args.method == "bm25" else None,
            "bm25_b": args.bm25_b if args.method == "bm25" else None,
            "bm25_split_k1": 1.5 if args.method in {"bm25_split", "hybrid"} else None,
            "bm25_split_b": 0.75 if args.method in {"bm25_split", "hybrid"} else None,
            "embedding_model_name": (
                args.embedding_model if args.method in {"embeddings", "hybrid"} else None
            ),
            "embedding_batch_size": (
                args.embedding_batch_size if args.method in {"embeddings", "hybrid"} else None
            ),
            "embedding_text_mode": (
                args.embedding_text_mode if args.method in {"embeddings", "hybrid"} else None
            ),
            "embedding_query_prefix": (
                args.embedding_query_prefix if args.method in {"embeddings", "hybrid"} else None
            ),
            "reranker_base": args.reranker_base if args.method == "reranker" else None,
            "reranker_pool_size": args.reranker_pool_size if args.method == "reranker" else None,
            "cross_encoder_model": args.cross_encoder_model if args.method == "reranker" else None,
            "reranker_text_mode": args.reranker_text_mode if args.method == "reranker" else None,
            "llm_model": args.llm_model if args.method in {"llm_caller", "llm_verifier"} else None,
            "llm_prompt_mode": (
                args.llm_prompt_mode if args.method == "llm_caller"
                else "verify" if args.method == "llm_verifier" else None
            ),
            "llm_base": args.llm_base if args.method in {"llm_caller", "llm_verifier"} else None,
            "hybrid_fusion": args.hybrid_fusion if args.method == "hybrid" else None,
            "hybrid_normalize": (
                args.hybrid_normalize
                if args.method == "hybrid" and args.hybrid_fusion == "score" else None
            ),
            "hybrid_rrf_k": (
                args.hybrid_rrf_k
                if args.method == "hybrid" and args.hybrid_fusion == "rrf" else None
            ),
            "hybrid_bm25_weight": args.hybrid_bm25_weight if args.method == "hybrid" else None,
            "hybrid_dense_weight": args.hybrid_dense_weight if args.method == "hybrid" else None,
        },
    )


if __name__ == "__main__":
    main()
