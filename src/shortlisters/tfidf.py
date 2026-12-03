from typing import Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfShortlister:
    def __init__(self, top_k: int = 20) -> None:
        self.top_k = top_k
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self._tools: list[dict[str, Any]] = []
        self._matrix = None

    @staticmethod
    def _format_tool(tool: dict[str, Any]) -> str:
        params = " ".join(tool.get("parameters", {}).keys())
        return f"{tool.get('name', '')} {tool.get('domain', '')} {tool.get('description', '')} {params}"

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
