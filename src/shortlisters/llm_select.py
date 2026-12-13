"""LLM-based tool selection over a retrieved shortlist.

Two components share one engine (an LLM re-selects/reorders candidate tools):

- LlmToolCallerShortlister (Member 3, V3): the LLM picks the tools to call from
  a retrieved shortlist, in zero-shot or few-shot mode.
- LlmVerifierShortlister (Member 4, V4 part 2): a second LLM pass that verifies
  and self-corrects an existing shortlist (default base = the cross-encoder
  reranker), keeping the tools truly needed and dropping the rest.

The LLM runs locally through Ollama (no API key). Calls are deterministic
(temperature 0, fixed seed) and cached to disk by prompt hash, so a rerun --
including the instructor's reproduction -- needs no model running.
"""
import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Callable

from src.shortlisters.embeddings import TEXT_MODES


class OllamaClient:
    """Minimal OpenAI-free client for a local Ollama server, with a disk cache."""

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        seed: int = 42,
        num_predict: int = 512,
        cache_dir: str | None = "cache/llm",
        timeout: int = 120,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.seed = seed
        self.num_predict = num_predict
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout = timeout

    def _key(self, system: str, user: str) -> str:
        h = hashlib.sha256()
        for part in (self.model, str(self.temperature), str(self.seed), system, user):
            h.update(b"\x00" + part.encode("utf-8"))
        return h.hexdigest()

    def chat(self, system: str, user: str) -> str:
        path = self.cache_dir / f"{self._key(system, user)}.json" if self.cache_dir else None
        if path is not None and path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["content"]

        body = json.dumps({
            "model": self.model,
            "stream": False,
            "options": {"temperature": self.temperature, "seed": self.seed,
                        "num_predict": self.num_predict},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/api/chat", data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data.get("message", {}).get("content", "") or ""

        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"content": content}), encoding="utf-8")
        return content


def parse_selection(text: str, valid_names: set[str]) -> list[str]:
    """Extract an ordered, de-duplicated list of valid tool names from LLM text."""
    ordered: list[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        if name in valid_names and name not in seen:
            seen.add(name)
            ordered.append(name)

    # 1) Prefer a JSON array of names.
    match = re.search(r"\[.*?\]", text, re.DOTALL)
    if match:
        try:
            for item in json.loads(match.group(0)):
                if isinstance(item, str):
                    add(item.strip())
        except (ValueError, TypeError):
            pass

    # 2) Fall back to scanning lines for a bare tool name.
    if not ordered:
        for line in text.splitlines():
            add(line.strip().strip("\"'`,-*[]0123456789. ").strip())

    # 3) Last resort: find valid names anywhere in the text (longest first).
    if not ordered:
        for name in sorted(valid_names, key=len, reverse=True):
            if name in text:
                add(name)
    return ordered


def _candidates_block(names: list[str], text_by_name: dict[str, str]) -> str:
    return "\n".join(f"- {n}: {text_by_name.get(n, n)}" for n in names)


class LlmToolCallerShortlister:
    """LLM selects the tools to call from a retrieved shortlist (V3)."""

    MODES = ("zero_shot", "few_shot", "verify")

    def __init__(
        self,
        top_k: int = 20,
        pool_size: int = 20,
        base_retriever: str = "dense",
        prompt_mode: str = "zero_shot",
        base_model_name: str = "models/bge_small_ft_s2",
        cross_encoder_name: str = "models/ce_vakra_minilm",
        text_mode: str = "name_desc",
        llm_model: str = "llama3.2:3b",
        cache_dir: str | None = "cache/embeddings",
        llm_cache_dir: str | None = "cache/llm",
        few_shot_examples: list[tuple[str, list[str]]] | None = None,
        base: Any = None,
        client: Any = None,
        device: str | None = None,
    ) -> None:
        if prompt_mode not in self.MODES:
            raise ValueError(f"prompt_mode must be one of {self.MODES}")
        if text_mode not in TEXT_MODES:
            raise ValueError(f"Unknown text_mode {text_mode!r}")
        self.top_k = top_k
        self.pool_size = max(pool_size, top_k)
        self.prompt_mode = prompt_mode
        self.text_mode = text_mode
        self.few_shot_examples = few_shot_examples or []
        self._client = client or OllamaClient(model=llm_model, cache_dir=llm_cache_dir)
        self._base = base if base is not None else self._build_base(
            base_retriever, base_model_name, cross_encoder_name, cache_dir, device
        )
        self._tool_text: dict[str, str] = {}

    def _build_base(self, kind, base_model_name, cross_encoder_name, cache_dir, device):
        if kind == "dense":
            from src.shortlisters.embeddings import EmbeddingShortlister
            return EmbeddingShortlister(
                top_k=self.pool_size, model_name=base_model_name,
                text_mode="bm25_split", query_prefix="auto", cache_dir=cache_dir, device=device,
            )
        if kind == "bm25_split":
            from src.shortlisters.bm25_split import Bm25SplitShortlister
            return Bm25SplitShortlister(top_k=self.pool_size)
        if kind == "reranker":
            from src.shortlisters.reranker import RerankerShortlister
            return RerankerShortlister(
                top_k=self.pool_size, pool_size=max(self.pool_size, 50),
                base_model_name=base_model_name, cross_encoder_name=cross_encoder_name,
                text_mode="name_desc", cache_dir=cache_dir, device=device,
            )
        raise ValueError(f"Unknown base_retriever {kind!r}")

    def _system(self) -> str:
        if self.prompt_mode == "verify":
            return ("You verify a shortlist of API tools for a question. Keep only the "
                    "tools actually needed to answer it, ordered most relevant first. "
                    "Reply with a JSON array of tool names, drawn only from the given list.")
        return ("You select the API tools needed to answer a question. Choose from the "
                "given list only, ordered most relevant first. "
                "Reply with a JSON array of tool names.")

    def _user(self, query: str, names: list[str]) -> str:
        parts = []
        if self.prompt_mode == "few_shot" and self.few_shot_examples:
            parts.append("Examples:")
            for ex_q, ex_tools in self.few_shot_examples:
                parts.append(f"Question: {ex_q}\nTools: {json.dumps(ex_tools)}")
            parts.append("")
        verb = "Shortlist to verify" if self.prompt_mode == "verify" else "Available tools"
        parts.append(f"Question: {query}\n{verb}:\n{_candidates_block(names, self._tool_text)}")
        parts.append("\nAnswer with a JSON array of tool names.")
        return "\n".join(parts)

    def fit(self, tools: list[dict[str, Any]]) -> "LlmToolCallerShortlister":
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
        try:
            out = self._client.chat(self._system(), self._user(query, candidates))
            selected = parse_selection(out, set(candidates))
        except Exception:
            selected = []
        # LLM order first, then any remaining candidates in base order (never
        # drop below k, never leave the inventory).
        result = list(selected)
        for name in candidates:
            if name not in result:
                result.append(name)
        return result[:k]


class LlmVerifierShortlister(LlmToolCallerShortlister):
    """Second LLM pass that verifies/corrects a reranked shortlist (V4 part 2)."""

    def __init__(self, top_k: int = 20, pool_size: int = 20,
                 base_retriever: str = "reranker", prompt_mode: str = "verify", **kw) -> None:
        super().__init__(top_k=top_k, pool_size=pool_size,
                         base_retriever=base_retriever, prompt_mode=prompt_mode, **kw)
