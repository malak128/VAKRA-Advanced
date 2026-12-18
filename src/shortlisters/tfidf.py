from typing import Any

from src.shortlisters.schema_text import format_tool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfShortlister:
    def __init__(self, top_k: int = 20, schema_mode: str = "basic", ngram_range: tuple[int, int] = (1, 1)) -> None:
        self.top_k = top_k
        self.schema_mode = schema_mode
        if (len(ngram_range) != 2 or ngram_range[0] < 1 or ngram_range[1] < ngram_range[0]):
            raise ValueError("ngram_range must be a valid inclusive (min_n, max_n) pair")
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=ngram_range)
        self._tools: list[dict[str, Any]] = []
        self._matrix = None

    def _format_tool(self, tool: dict[str, Any]) -> str:
        return format_tool(tool, self.schema_mode)

    def fit(self, tools: list[dict[str, Any]]) -> "TfidfShortlister":
        self._tools = tools
        corpus = [self._format_tool(t) for t in tools]
        self._matrix = self.vectorizer.fit_transform(corpus)
        return self

    def rank(self, query: str, top_k: int | None = None) -> list[str]:
        k = top_k or self.top_k
        if not self._tools or self._matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self._matrix).ravel()
        top_idx = scores.argsort()[::-1][:k]
        return [self._tools[i].get("name", "") for i in top_idx if self._tools[i].get("name")]
