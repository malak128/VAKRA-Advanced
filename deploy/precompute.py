"""Run at Docker build time: download the model and encode every tool once, so containers
start in seconds (tool vectors are loaded from cache/embeddings instead of re-encoded)."""

import os

from deploy.app.toolsets import build_all_pair_tools
from src.shortlisters.embeddings import EmbeddingShortlister


def main():
    pairs = build_all_pair_tools()
    for i, (pair, tools) in enumerate(sorted(pairs.items()), 1):
        EmbeddingShortlister(
            model_name=os.environ.get("MODEL_PATH", "BAAI/bge-small-en-v1.5"),
            text_mode=os.environ.get("MODEL_TEXT_MODE", "full"),
            query_prefix=os.environ.get("MODEL_QUERY_PREFIX", "none"),
        ).fit(tools)
        print(f"[{i}/{len(pairs)}] cached {pair}: {len(tools)} tools", flush=True)


if __name__ == "__main__":
    main()
