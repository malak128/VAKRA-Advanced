"""Fine-tune a sentence-embedding model for tool retrieval (Member 2, V2 advanced).

Training data: TRAIN split only (never dev / internal_test).
Each example is (query, text of one gold tool). Loss: MultipleNegativesRankingLoss
(contrastive; other tools in the batch act as negatives), optionally with one
hard negative per example: a non-gold tool from the same domain that the
pretrained model ranks highest.

Usage:
  python -m scripts.finetune_embeddings --seed 42 --output models/bge_small_ft_s42
  python -m scripts.run_experiment --method embeddings --split dev \
      --embedding-model models/bge_small_ft_s42 --embedding-text-mode full --embedding-query-prefix none \
      --top-k 10 20 50 --seed 42 --inventory configs/mcp_inventory.json \
      --run-name bge_small_ft_s42
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.evaluation import load_split_rows, load_tools
from src.evaluation.evaluator import load_gold_aliases
from src.shortlisters.embeddings import TEXT_MODES, resolve_query_prefix


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--text-mode", default="full", choices=sorted(TEXT_MODES))
    p.add_argument("--query-prefix", default="none",
                   help="Use the SAME value for --embedding-query-prefix at evaluation.")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--hard-negatives", action="store_true",
                   help="Add one mined same-domain hard negative per example.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    return p.parse_args()


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_examples(args):
    tools = load_tools()
    aliases = load_gold_aliases()
    to_text = TEXT_MODES[args.text_mode]
    q_prefix = resolve_query_prefix(args.base_model, args.query_prefix)

    by_domain = defaultdict(dict)
    for t in tools:
        by_domain[t["domain"]].setdefault(t["name"], t)

    rows = load_split_rows("train")
    examples, skipped = [], 0
    for row in rows:
        dom = row["domain"]
        for gold in row["gold_tools"]:
            name = aliases.get((dom, gold), gold)
            tool = by_domain[dom].get(name)
            if tool is None:
                skipped += 1
                continue
            examples.append({
                "domain": dom,
                "gold": set(row["gold_tools"]) | {aliases.get((dom, g), g) for g in row["gold_tools"]},
                "anchor": q_prefix + row["query"],
                "positive": to_text(tool),
            })
    print(f"train queries={len(rows)} pairs={len(examples)} skipped_unknown_tools={skipped}")
    return examples, by_domain, to_text


def mine_hard_negatives(model, examples, by_domain, to_text):
    """For each example, pick the highest-scoring non-gold tool of its domain."""
    cache = {}
    for dom, tools in by_domain.items():
        names = list(tools)
        texts = [to_text(tools[n]) for n in names]
        cache[dom] = (names, texts, model.encode(texts, normalize_embeddings=True, batch_size=64))
    anchors = model.encode([e["anchor"] for e in examples], normalize_embeddings=True, batch_size=64)
    for e, q in zip(examples, anchors):
        names, texts, emb = cache[e["domain"]]
        for i in np.argsort(-(emb @ q)):
            if names[i] not in e["gold"]:
                e["negative"] = texts[i]
                break
        else:
            e["negative"] = e["positive"]


def main():
    args = parse_args()
    set_seed(args.seed)

    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers

    examples, by_domain, to_text = build_examples(args)
    model = SentenceTransformer(args.base_model)

    cols = ["anchor", "positive"]
    if args.hard_negatives:
        mine_hard_negatives(model, examples, by_domain, to_text)
        cols.append("negative")

    random.Random(args.seed).shuffle(examples)
    dataset = Dataset.from_dict({c: [e[c] for e in examples] for c in cols})

    out = Path(args.output)
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # avoid false in-batch negatives
        save_strategy="no",
        logging_steps=20,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        loss=MultipleNegativesRankingLoss(model),
    )
    trainer.train()

    model.save(str(out))
    (out / "finetune_config.json").write_text(json.dumps({
        **vars(args), "train_pairs": len(examples), "split_used": "train",
    }, indent=2))
    print(f"Saved fine-tuned model to {out}")


if __name__ == "__main__":
    main()
