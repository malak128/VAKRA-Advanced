import math
import re
from collections import Counter
from typing import Any


def _tokenize_identifiers(text: str) -> list[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    spaced = spaced.replace("_", " ").replace("-", " ").replace("/", " ")
    base_tokens = re.findall(r"[a-z0-9]+", spaced.lower())
    expanded: list[str] = []
    for tok in base_tokens:
        expanded.append(tok)
        parts = re.findall(r"[a-z]+|[0-9]+", tok)
        if len(parts) > 1:
            expanded.extend(parts)
    return expanded


def format_tool_text(tool: dict[str, Any]) -> str:
    name = tool.get("name", "")
    readable_name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).replace("_", " ")
    desc = tool.get("description", "")
    params_obj = tool.get("parameters", {})
    param_parts: list[str] = []
    if isinstance(params_obj, dict):
        props = params_obj.get("properties") if isinstance(params_obj.get("properties"), dict) else params_obj
        for pname, pmeta in props.items():
            pdesc = pmeta.get("description", "") if isinstance(pmeta, dict) else ""
            param_parts.append(f"{pname.replace('_', ' ')} {pdesc}".strip())
    return f"{name} {readable_name} {desc} {' '.join(param_parts)}".strip()


class Bm25SplitShortlister:
    def __init__(self, top_k: int = 20, k1: float = 1.5, b: float = 0.75) -> None:
        self.top_k = top_k
        self.k1 = k1
        self.b = b
        self._tools: list[dict[str, Any]] = []
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}

    def fit(self, tools: list[dict[str, Any]]) -> "Bm25SplitShortlister":
        self._tools = tools
        self._doc_freqs = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for tool in tools:
            tokens = _tokenize_identifiers(format_tool_text(tool))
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
        q_tokens = _tokenize_identifiers(query)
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
        seen: set[str] = set()
        ranked: list[str] = []
        for _, i in scores:
            name = self._tools[i].get("name", "")
            if name and name not in seen:
                seen.add(name)
                ranked.append(name)
                if len(ranked) >= k:
                    break
        return ranked
