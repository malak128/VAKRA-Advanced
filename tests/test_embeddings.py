import tempfile
import unittest

import numpy as np

from src.shortlisters.embeddings import (
    BGE_QUERY_PREFIX,
    EmbeddingShortlister,
    TEXT_MODES,
    resolve_query_prefix,
)


class FakeModel:
    """Bag-of-words hashing encoder: deterministic, no download needed."""

    dim = 64

    def __init__(self):
        self.calls = 0

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in text.lower().replace(".", " ").replace(":", " ").split():
            v[sum(map(ord, tok)) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts, **kwargs):
        self.calls += 1
        if isinstance(texts, str):
            return self._vec(texts)
        return np.stack([self._vec(t) for t in texts])


TOOLS = [
    {"name": "get_stock_price", "description": "Stock price of a company",
     "parameters": {"properties": {"ticker": {"description": "company ticker"}},
                    "required": ["ticker"]}},
    {"name": "get_weather", "description": "Weather forecast for a city",
     "parameters": {"properties": {"city": {"description": "city name"}}}},
    {"name": "list_books", "description": "List books by author", "parameters": {}},
    {"name": "get_weather", "description": "duplicate", "parameters": {}},
]


def make(**kw):
    kw.setdefault("cache_dir", None)
    kw.setdefault("query_prefix", "none")
    return EmbeddingShortlister(model=FakeModel(), **kw)


class TestEmbeddingShortlister(unittest.TestCase):
    def test_contract_valid_unique_bounded(self):
        s = make().fit(TOOLS)
        out = s.rank("stock price of apple", top_k=2)
        self.assertEqual(len(out), 2)
        self.assertEqual(len(set(out)), len(out))
        self.assertTrue(set(out) <= {t["name"] for t in TOOLS})
        self.assertEqual(out[0], "get_stock_price")

    def test_top_k_larger_than_inventory(self):
        s = make().fit(TOOLS)
        self.assertEqual(len(s.rank("anything", top_k=50)), 3)

    def test_empty_inventory(self):
        self.assertEqual(make().fit([]).rank("query"), [])

    def test_deterministic(self):
        s = make().fit(TOOLS)
        self.assertEqual(s.rank("weather city"), s.rank("weather city"))

    def test_all_text_modes(self):
        for mode in TEXT_MODES:
            s = make(text_mode=mode).fit(TOOLS)
            self.assertEqual(len(s.rank("books")), 3)
        self.assertIn("(required)", TEXT_MODES["full"](TOOLS[0]))

    def test_bad_text_mode(self):
        with self.assertRaises(ValueError):
            make(text_mode="nope")

    def test_query_prefix_resolution(self):
        self.assertEqual(resolve_query_prefix("BAAI/bge-small-en-v1.5", "auto"), BGE_QUERY_PREFIX)
        self.assertEqual(resolve_query_prefix("intfloat/e5-small-v2", "auto"), "query: ")
        self.assertEqual(resolve_query_prefix("all-MiniLM-L6-v2", "auto"), "")
        self.assertEqual(resolve_query_prefix("BAAI/bge-small-en-v1.5", "none"), "")
        self.assertEqual(resolve_query_prefix("x", "custom: "), "custom: ")

    def test_vector_cache_reused(self):
        with tempfile.TemporaryDirectory() as d:
            make(cache_dir=d).fit(TOOLS)
            model = FakeModel()
            s = EmbeddingShortlister(model=model, cache_dir=d, query_prefix="none").fit(TOOLS)
            self.assertEqual(model.calls, 0)  # tool vectors came from disk
            self.assertEqual(s.rank("stock", top_k=1), ["get_stock_price"])


if __name__ == "__main__":
    unittest.main()
