from collections import defaultdict
from typing import Any

from src.shortlisters.bm25_split import Bm25SplitShortlister
from src.shortlisters.embeddings import EmbeddingShortlister


class HybridShortlister:
    def __init__(
        self,
        top_k: int = 20,
        model_name: str = "BAAI/bge-small-en-v1.5",
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.2,
    ) -> None:
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self._bm25 = Bm25SplitShortlister(top_k=max(top_k, 100))
        self._dense = EmbeddingShortlister(top_k=max(top_k, 100), model_name=model_name)
        self._pool_size = 0

    def fit(self, tools: list[dict[str, Any]]) -> "HybridShortlister":
        self._pool_size = max(len(tools), self.top_k)
        self._bm25.fit(tools)
        self._dense.fit(tools)
        return self

    def rank(self, query: str, top_k: int | None = None) -> list[str]:
        k = top_k or self.top_k
        depth = max(self._pool_size, k)
        bm25_ranked = self._bm25.rank(query, top_k=depth)
        dense_ranked = self._dense.rank(query, top_k=depth)

        fused: defaultdict[str, float] = defaultdict(float)
        for rank_idx, name in enumerate(bm25_ranked, start=1):
            fused[name] += self.bm25_weight / (self.rrf_k + rank_idx)
        for rank_idx, name in enumerate(dense_ranked, start=1):
            fused[name] += self.dense_weight / (self.rrf_k + rank_idx)

        ordered = sorted(fused.items(), key=lambda pair: pair[1], reverse=True)
        return [name for name, _ in ordered[:k]]
