from typing import Any
import numpy as np
from sentence_transformers import SentenceTransformer

from src.shortlisters.bm25_split import format_tool_text

_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def _get_model(model_name: str) -> SentenceTransformer:
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


class EmbeddingShortlister:
    def __init__(
        self,
        top_k: int = 20,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 64,
    ) -> None:
        self.top_k = top_k
        self.model_name = model_name
        self.batch_size = batch_size
        self._tool_names: list[str] = []
        self._doc_embeddings: np.ndarray | None = None

    def fit(self, tools: list[dict[str, Any]]) -> "EmbeddingShortlister":
        dedup_tools: list[dict[str, Any]] = []
        seen: set[str] = set()
        for tool in tools:
            name = tool.get("name", "")
            if name and name not in seen:
                seen.add(name)
                dedup_tools.append(tool)

        self._tool_names = [t["name"] for t in dedup_tools]
        if not dedup_tools:
            self._doc_embeddings = None
            return self

        texts = [format_tool_text(t) for t in dedup_tools]
        model = _get_model(self.model_name)
        self._doc_embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return self

    def rank(self, query: str, top_k: int | None = None) -> list[str]:
        k = top_k or self.top_k
        if self._doc_embeddings is None or not self._tool_names:
            return []

        model = _get_model(self.model_name)
        q_emb = model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores = self._doc_embeddings @ q_emb
        top_indices = np.argsort(-scores)[:k]
        return [self._tool_names[int(i)] for i in top_indices]
