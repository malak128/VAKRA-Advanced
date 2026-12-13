"""Cross-encoder reranker shortlister (Member 4, V4).

Two-stage retrieval:

1. A fast base retriever (dense embeddings, re-using Member 2's shortlister)
   proposes a candidate pool of ``pool_size`` tools from the pair inventory.
   Dense retrieval already keeps almost every gold tool in the pool
   (All-Gold@50 ~= 99.4% on dev) -- the tools are present, just ranked too low.

2. A cross-encoder re-scores each ``(query, tool_text)`` pair *jointly* (the
   query and one tool are read together in a single forward pass, unlike the
   bi-encoder base which embeds them separately) and reorders the pool. The
   ``top_k`` reranked tools are returned.

So the cross-encoder's job is precision: lift the gold tools the base left
stranded between rank ``top_k`` and ``pool_size`` up into the top-k.

Experiment knobs:
- base_model_name: sentence-transformers model (or local path) for stage 1.
- cross_encoder_name: cross-encoder model for stage 2.
- pool_size: how many candidates the cross-encoder reranks (depth vs. cost).
- text_mode: how a tool is turned into text for the cross-encoder.

The result is deterministic: the base retriever is deterministic and ties in
the cross-encoder scores are broken by the base-retriever order (stable sort).
"""

from typing import Any

import numpy as np

from src.shortlisters.embeddings import TEXT_MODES, EmbeddingShortlister

_CE_CACHE: dict[str, Any] = {}


def _get_cross_encoder(model_name: str, device: str | None = None):
    key = f"{model_name}@{device}"
    if key not in _CE_CACHE:
        from sentence_transformers import CrossEncoder

        _CE_CACHE[key] = CrossEncoder(model_name, device=device)
    return _CE_CACHE[key]


class RerankerShortlister:
    def __init__(
        self,
        top_k: int = 20,
        pool_size: int = 50,
        base_retriever: str = "dense",
        base_model_name: str = "BAAI/bge-small-en-v1.5",
        cross_encoder_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        text_mode: str = "full",
        base_text_mode: str = "bm25_split",
        base_query_prefix: str | None = "auto",
        batch_size: int = 64,
        cache_dir: str | None = "cache/embeddings",
        device: str | None = None,
        base: Any = None,
        cross_encoder: Any = None,
    ) -> None:
        if text_mode not in TEXT_MODES:
            raise ValueError(
                f"Unknown text_mode {text_mode!r}; choose from {sorted(TEXT_MODES)}"
            )
        self.top_k = top_k
        self.pool_size = max(pool_size, top_k)
        self.base_retriever = base_retriever
        self.cross_encoder_name = cross_encoder_name
        self.text_mode = text_mode
        self.batch_size = batch_size
        self.device = device
        self._ce = cross_encoder  # injectable for tests
        self._base = base if base is not None else self._build_base(
            base_retriever, base_model_name, base_text_mode,
            base_query_prefix, batch_size, cache_dir, device,
        )
        self._tool_text: dict[str, str] = {}

    def _build_base(
        self, kind, model_name, text_mode, query_prefix, batch_size, cache_dir, device
    ):
        """First-stage retriever that proposes the candidate pool."""
        if kind == "dense":
            return EmbeddingShortlister(
                top_k=self.pool_size, model_name=model_name, text_mode=text_mode,
                query_prefix=query_prefix, batch_size=batch_size,
                cache_dir=cache_dir, device=device,
            )
        if kind == "bm25_split":
            from src.shortlisters.bm25_split import Bm25SplitShortlister

            return Bm25SplitShortlister(top_k=self.pool_size)
        raise ValueError(f"Unknown base_retriever {kind!r}; use 'dense' or 'bm25_split'.")

    @property
    def cross_encoder(self):
        if self._ce is None:
            self._ce = _get_cross_encoder(self.cross_encoder_name, self.device)
        return self._ce

    def fit(self, tools: list[dict[str, Any]]) -> "RerankerShortlister":
        self._base.fit(tools)
        to_text = TEXT_MODES[self.text_mode]
        self._tool_text = {}
        for tool in tools:
            name = tool.get("name", "")
            if name and name not in self._tool_text:
                self._tool_text[name] = to_text(tool)
        return self

    def rank(self, query: str, top_k: int | None = None) -> list[str]:
        k = top_k or self.top_k
        candidates = self._base.rank(query, top_k=self.pool_size)
        if len(candidates) <= 1:
            return candidates[:k]

        pairs = [[query, self._tool_text.get(name, name)] for name in candidates]
        scores = np.asarray(
            self.cross_encoder.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        # Stable sort keeps the base-retriever order on ties -> deterministic.
        order = np.argsort(-scores, kind="stable")[:k]
        return [candidates[int(i)] for i in order]
