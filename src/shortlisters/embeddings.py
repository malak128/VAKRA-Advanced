"""Dense embedding shortlister (Member 2, V2).

Encodes each tool of a capability-domain inventory with a pretrained
sentence-embedding model and ranks tools by cosine similarity to the query.

Experiment knobs:
- model_name: any sentence-transformers model.
- text_mode: how a tool is turned into text (see TEXT_MODES).
- query_prefix: instruction prepended to queries. "auto" picks the prefix
  the model's authors recommend (BGE / E5), otherwise none.
- cache_dir: on-disk cache of tool vectors keyed by model + tool text, so
  repeated runs do not re-encode the catalogue.
"""

import ast
import hashlib
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.shortlisters.bm25_split import format_tool_text

_MODEL_CACHE: dict[str, Any] = {}

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _readable(name: str) -> str:
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", name).replace("_", " ").strip()


def _param_text(tool: dict[str, Any]) -> str:
    params_obj = tool.get("parameters", {})
    if isinstance(params_obj, str):
        # The catalogue stores parameters as a Python-literal string.
        try:
            params_obj = ast.literal_eval(params_obj)
        except (ValueError, SyntaxError):
            return params_obj
    parts: list[str] = []
    if isinstance(params_obj, dict):
        props = params_obj.get("properties")
        if not isinstance(props, dict):
            props = params_obj
        required = set(params_obj.get("required", []) or [])
        for pname, pmeta in props.items():
            if not isinstance(pmeta, dict):
                continue
            pdesc = pmeta.get("description", "")
            flag = " (required)" if pname in required else ""
            parts.append(f"{_readable(pname)}{flag}: {pdesc}".strip(" :"))
    return "; ".join(parts)


def text_name(tool: dict[str, Any]) -> str:
    return _readable(tool.get("name", ""))


def text_name_desc(tool: dict[str, Any]) -> str:
    desc = tool.get("description", "") or ""
    return f"{text_name(tool)}. {desc}".strip(" .")


def text_full(tool: dict[str, Any]) -> str:
    params = _param_text(tool)
    base = text_name_desc(tool)
    return f"{base}. Parameters: {params}" if params else base


TEXT_MODES: dict[str, Callable[[dict[str, Any]], str]] = {
    "name": text_name,
    "name_desc": text_name_desc,
    "full": text_full,
    "bm25_split": format_tool_text,  # same text as the lexical baseline
}


def resolve_query_prefix(model_name: str, query_prefix: str | None) -> str:
    if query_prefix is None or query_prefix == "none":
        return ""
    if query_prefix != "auto":
        return query_prefix
    lowered = model_name.lower()
    if "bge" in lowered and "-en" in lowered:
        return BGE_QUERY_PREFIX
    if "e5" in lowered:
        return "query: "
    return ""


def _passage_prefix(model_name: str, query_prefix: str | None) -> str:
    # E5 models expect "passage: " on documents when "query: " is used.
    if query_prefix == "auto" and "e5" in model_name.lower():
        return "passage: "
    return ""


def _get_model(model_name: str, device: str | None = None):
    key = f"{model_name}@{device}"
    if key not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        _MODEL_CACHE[key] = SentenceTransformer(model_name, device=device)
    return _MODEL_CACHE[key]


class EmbeddingShortlister:
    def __init__(
        self,
        top_k: int = 20,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 64,
        text_mode: str = "bm25_split",
        query_prefix: str | None = "auto",
        cache_dir: str | None = "cache/embeddings",
        device: str | None = None,
        model: Any = None,
    ) -> None:
        if text_mode not in TEXT_MODES:
            raise ValueError(f"Unknown text_mode {text_mode!r}; choose from {sorted(TEXT_MODES)}")
        self.top_k = top_k
        self.model_name = model_name
        self.batch_size = batch_size
        self.text_mode = text_mode
        self.query_prefix = resolve_query_prefix(model_name, query_prefix)
        self.passage_prefix = _passage_prefix(model_name, query_prefix)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.device = device
        self._model = model  # injectable for tests
        self._tool_names: list[str] = []
        self._doc_embeddings: np.ndarray | None = None

    @property
    def model(self):
        if self._model is None:
            self._model = _get_model(self.model_name, self.device)
        return self._model

    def _encode(self, texts: list[str] | str) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def _cache_path(self, texts: list[str]) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256()
        digest.update(self.model_name.encode())
        for t in texts:
            digest.update(b"\x00" + t.encode())
        safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", self.model_name)
        return self.cache_dir / safe_model / f"{digest.hexdigest()[:24]}.npy"

    def fit(self, tools: list[dict[str, Any]]) -> "EmbeddingShortlister":
        dedup: list[dict[str, Any]] = []
        seen: set[str] = set()
        for tool in tools:
            name = tool.get("name", "")
            if name and name not in seen:
                seen.add(name)
                dedup.append(tool)

        self._tool_names = [t["name"] for t in dedup]
        if not dedup:
            self._doc_embeddings = None
            return self

        to_text = TEXT_MODES[self.text_mode]
        texts = [self.passage_prefix + to_text(t) for t in dedup]

        path = self._cache_path(texts)
        if path is not None and path.exists():
            self._doc_embeddings = np.load(path)
            return self

        self._doc_embeddings = self._encode(texts)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self._doc_embeddings)
        return self

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity of the query to every fitted tool (for fusion/analysis)."""
        if self._doc_embeddings is None:
            return np.zeros(0, dtype=np.float32)
        q_emb = self._encode(self.query_prefix + query)
        return self._doc_embeddings @ q_emb

    def rank(self, query: str, top_k: int | None = None) -> list[str]:
        k = top_k or self.top_k
        if self._doc_embeddings is None or not self._tool_names:
            return []
        scores = self.scores(query)
        # Stable sort: ties broken by inventory order, so output is deterministic.
        order = np.argsort(-scores, kind="stable")[:k]
        return [self._tool_names[int(i)] for i in order]
