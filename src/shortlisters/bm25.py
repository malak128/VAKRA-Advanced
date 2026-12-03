import math
import re
from collections import Counter
from typing import Any


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class Bm25Shortlister:
    def __init__(self, top_k: int = 20, k1: float = 1.5, b: float = 0.75) -> None:
        self.top_k = top_k
        self.k1 = k1
        self.b = b
        self._tools: list[dict[str, Any]] = []
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}

    @staticmethod
    def _format_tool(tool: dict[str, Any]) -> str:
        params = " ".join(tool.get("parameters", {}).keys())
        return f"{tool.get('name', '')} {tool.get('domain', '')} {tool.get('description', '')} {params}"

    def fit(self, tools: list[dict[str, Any]]) -> "Bm25Shortlister":
        self._tools = tools
        self._doc_freqs = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for tool in tools:
            tokens = _tokenize(self._format_tool(tool))
            counts = Counter(tokens)
            self._doc_freqs.append(counts)
            self._doc_lens.append(len(tokens))
            for term in counts:
                df[term] += 1

        n_docs = len(tools)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 1.0
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        return self

    def rank(self, query: str, top_k: int | None = None) -> list[str]:
        k = top_k or self.top_k
        if not self._tools:
            return []
        q_tokens = _tokenize(query)
        scores: list[tuple[float, int]] = []

        for idx, counts in enumerate(self._doc_freqs):
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                tf = counts.get(term, 0)
                if tf == 0 or term not in self._idf:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-9)))
                score += self._idf[term] * ((tf * (self.k1 + 1.0)) / denom)
            scores.append((score, idx))

        scores.sort(key=lambda pair: pair[0], reverse=True)
        return [self._tools[i].get("name", "") for _, i in scores[:k] if self._tools[i].get("name")]
