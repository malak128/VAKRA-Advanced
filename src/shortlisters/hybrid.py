"""Hybrid shortlister (Member 3): fuse BM25-split (lexical) with dense embeddings.

Both retrievers are fitted on the SAME pair-specific inventory and score the SAME
tools, so their outputs can be fused per query. Member 1's BM25-split and
Member 2's EmbeddingShortlister are reused, not re-implemented.

Fusion methods (``fusion``):
- "rrf":   weighted Reciprocal Rank Fusion  score = sum_i w_i / (rrf_k + rank_i)
- "score": weighted sum of per-query normalised scores
           (``normalize`` = "minmax" or "zscore")

Defaults reproduce the original hybrid (RRF, k=60, weights 1.0 / 1.2, pretrained
bge-small). To use Member 2's fine-tuned model pass
``model_name="models/bge_small_ft_s42", text_mode="full", query_prefix="none"``
(the same settings Member 2 used to evaluate it).
"""
from typing import Any

import numpy as np

from src.shortlisters.bm25_split import (
    Bm25SplitShortlister,
    _tokenize_identifiers,
)
from src.shortlisters.embeddings import EmbeddingShortlister

FUSIONS = ("rrf", "score")
NORMALIZERS = ("minmax", "zscore")


class _ScoredBm25(Bm25SplitShortlister):
    """BM25-split plus a ``score_by_name`` helper (Member 1's file is untouched)."""

    def score_by_name(self, query: str) -> dict[str, float]:
        q_tokens = _tokenize_identifiers(query)
        out: dict[str, float] = {}
        for idx, counts in enumerate(self._doc_freqs):
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                tf = counts.get(term, 0)
                if tf == 0 or term not in self._idf:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-9)))
                score += self._idf[term] * ((tf * (self.k1 + 1.0)) / denom)
            name = self._tools[idx].get("name", "")
            if name and (name not in out or score > out[name]):
                out[name] = score
        return out


def _normalise(scores: np.ndarray, how: str) -> np.ndarray:
    if scores.size == 0:
        return scores
    if how == "minmax":
        lo, hi = float(scores.min()), float(scores.max())
        return (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)
    if how == "zscore":
        std = float(scores.std())
        return (scores - float(scores.mean())) / std if std > 0 else np.zeros_like(scores)
    raise ValueError(f"normalize must be one of {NORMALIZERS}, got {how!r}")


def _ranks(scores: np.ndarray) -> np.ndarray:
    """1-based rank of every item; ties broken by position (deterministic)."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def fuse_scores(
    bm25: np.ndarray,
    dense: np.ndarray,
    fusion: str = "rrf",
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.2,
    normalize: str = "minmax",
) -> np.ndarray:
    """Fuse two aligned score vectors into one (higher = better). Pure function,
    also used by scripts/hybrid_sweep.py so the sweep and the shortlister agree."""
    if fusion == "rrf":
        return bm25_weight / (rrf_k + _ranks(bm25)) + dense_weight / (rrf_k + _ranks(dense))
    if fusion == "score":
        return bm25_weight * _normalise(bm25, normalize) + dense_weight * _normalise(dense, normalize)
    raise ValueError(f"fusion must be one of {FUSIONS}, got {fusion!r}")


class HybridShortlister:
    def __init__(
        self,
        top_k: int = 20,
        model_name: str = "BAAI/bge-small-en-v1.5",
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.2,
        fusion: str = "rrf",
        normalize: str = "minmax",
        text_mode: str = "bm25_split",
        query_prefix: str | None = "auto",
        batch_size: int = 64,
        cache_dir: str | None = "cache/embeddings",
        device: str | None = None,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        model: Any = None,  # injectable encoder for tests
    ) -> None:
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, got {fusion!r}")
        if normalize not in NORMALIZERS:
            raise ValueError(f"normalize must be one of {NORMALIZERS}, got {normalize!r}")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        if bm25_weight < 0 or dense_weight < 0 or (bm25_weight + dense_weight) == 0:
            raise ValueError("weights must be non-negative and not both zero")
        self.top_k = top_k
        self.fusion = fusion
        self.normalize = normalize
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self._bm25 = _ScoredBm25(top_k=top_k, k1=bm25_k1, b=bm25_b)
        self._dense = EmbeddingShortlister(
            top_k=top_k,
            model_name=model_name,
            batch_size=batch_size,
            text_mode=text_mode,
            query_prefix=query_prefix,
            cache_dir=cache_dir,
            device=device,
            model=model,
        )
        self._names: list[str] = []

    def fit(self, tools: list[dict[str, Any]]) -> "HybridShortlister":
        self._bm25.fit(tools)
        self._dense.fit(tools)
        self._names = list(self._dense._tool_names)  # deduplicated, inventory order
        return self

    def component_scores(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        """(bm25, dense) score vectors aligned with the fitted tool order."""
        by_name = self._bm25.score_by_name(query)
        bm25 = np.array([by_name.get(n, 0.0) for n in self._names], dtype=np.float64)
        dense = self._dense.scores(query).astype(np.float64)
        return bm25, dense

    def rank(self, query: str, top_k: int | None = None) -> list[str]:
        k = top_k or self.top_k
        if not self._names:
            return []
        bm25, dense = self.component_scores(query)
        fused = fuse_scores(
            bm25, dense, self.fusion, self.rrf_k,
            self.bm25_weight, self.dense_weight, self.normalize,
        )
        order = np.argsort(-fused, kind="stable")[:k]
        return [self._names[int(i)] for i in order]
