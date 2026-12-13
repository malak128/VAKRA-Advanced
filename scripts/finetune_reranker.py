"""Fine-tune a cross-encoder reranker on the VAKRA train split (Member 4, V4).

Why: an off-the-shelf cross-encoder cannot out-rank Member 2's dense model,
which was fine-tuned on VAKRA. This script removes that disadvantage by
training the cross-encoder on VAKRA too, so the (more expressive) cross-encoder
can compete with / beat the fine-tuned bi-encoder.

Training data (train split ONLY -- dev and internal_test are never touched):
  positive : (query, gold tool)            -> label 1
  negative : (query, non-gold tool)        -> label 0
Hard negatives are the non-gold tools the fine-tuned dense retriever ranks
highest for that query (the ones it confuses), which give the strongest signal.

Output: a saved cross-encoder usable via
  run_experiment.py --method reranker --cross-encoder-model <output_dir>
"""
import argparse
import random
from collections import defaultdict

import numpy as np

from src.evaluation import load_split_rows, load_tools
from src.evaluation.evaluator import load_gold_aliases, load_pair_inventories
from src.shortlisters.embeddings import TEXT_MODES, EmbeddingShortlister


def build_catalogue_by_domain(tools):
    by_domain = defaultdict(dict)
    for t in tools:
        domain, name = t.get("domain"), t.get("name")
        if domain and name:
            by_domain[domain].setdefault(name, t)
    return by_domain


def resolve_gold(gold_names, domain, aliases):
    return {aliases.get((domain, g), g) for g in gold_names}


def mine_examples(args):
    from sentence_transformers import InputExample

    random.seed(args.seed)
    np.random.seed(args.seed)

    tools = load_tools()
    rows = load_split_rows("train")
    pair_inventories, verified, _ = load_pair_inventories(args.inventory)
    aliases = load_gold_aliases()
    by_domain = build_catalogue_by_domain(tools)
    to_text = TEXT_MODES[args.text_mode]

    rows_by_pair = defaultdict(list)
    for row in rows:
        rows_by_pair[(row["capability"], row["domain"])].append(row)

    examples = []
    n_pos = n_neg = 0

    for (capability, domain), pair_rows in rows_by_pair.items():
        names = sorted(pair_inventories.get((capability, domain), set()))
        tool_dicts = [by_domain[domain][n] for n in names if n in by_domain.get(domain, {})]
        if len(tool_dicts) < 2:
            continue
        text_by_name = {t["name"]: to_text(t) for t in tool_dicts}
        present = set(text_by_name)

        # Fit the fine-tuned dense retriever once per pair to mine hard negatives.
        dense = EmbeddingShortlister(
            top_k=args.hard_pool, model_name=args.dense_model,
            text_mode="bm25_split", query_prefix="auto", cache_dir=args.cache_dir,
        ).fit(tool_dicts)

        for row in pair_rows:
            query = row["query"]
            gold = resolve_gold(row["gold_tools"], domain, aliases) & present
            if not gold:
                continue
            ranked = dense.rank(query, top_k=args.hard_pool)
            hard = [n for n in ranked if n not in gold][: args.hard_negs]
            pool_neg = [n for n in present if n not in gold and n not in hard]
            random.shuffle(pool_neg)
            negs = hard + pool_neg[: args.rand_negs]

            for g in gold:
                examples.append(InputExample(texts=[query, text_by_name[g]], label=1.0))
                n_pos += 1
            for nneg in negs:
                examples.append(InputExample(texts=[query, text_by_name[nneg]], label=0.0))
                n_neg += 1

    random.shuffle(examples)
    print(f"Mined {len(examples)} examples: {n_pos} positive, {n_neg} negative "
          f"(verified inventory={verified}).")
    return examples


def main():
    p = argparse.ArgumentParser(description="Fine-tune a cross-encoder reranker on VAKRA.")
    p.add_argument("--base-cross-encoder", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    p.add_argument("--dense-model", default="models/bge_small_ft_s2",
                   help="Retriever used only to mine hard negatives.")
    p.add_argument("--output-dir", default="models/ce_vakra_minilm")
    p.add_argument("--inventory", default="configs/mcp_inventory.json")
    p.add_argument("--text-mode", default="name_desc", choices=list(TEXT_MODES))
    p.add_argument("--hard-pool", type=int, default=30)
    p.add_argument("--hard-negs", type=int, default=6)
    p.add_argument("--rand-negs", type=int, default=2)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--cache-dir", default="cache/embeddings")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    import torch
    from sentence_transformers import CrossEncoder
    from torch.utils.data import DataLoader

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    examples = mine_examples(args)
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)

    model = CrossEncoder(args.base_cross_encoder, num_labels=1)
    warmup = int(len(loader) * args.epochs * 0.1)
    print(f"Training {args.base_cross_encoder} for {args.epochs} epoch(s), "
          f"{len(loader)} steps/epoch, warmup={warmup}, device={model.device}")
    model.fit(
        train_dataloader=loader,
        epochs=args.epochs,
        warmup_steps=warmup,
        optimizer_params={"lr": args.lr},
        loss_fct=torch.nn.BCEWithLogitsLoss(),
        use_amp=torch.cuda.is_available(),
        show_progress_bar=True,
    )
    model.save(args.output_dir)
    print(f"Saved fine-tuned cross-encoder to {args.output_dir}")


if __name__ == "__main__":
    main()
