import unittest

import numpy as np

from src.evaluation.contract import check_shortlister
from src.shortlisters.bm25_split import Bm25SplitShortlister
from src.shortlisters.hybrid import HybridShortlister, fuse_scores


class FakeModel:
    """Bag-of-words hashing encoder: deterministic, no download needed."""

    dim = 64

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in text.lower().replace(".", " ").replace(":", " ").split():
            v[sum(map(ord, tok)) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts, **kwargs):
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
    return HybridShortlister(model=FakeModel(), **kw)


class FusionMathTests(unittest.TestCase):
    def test_rrf_prefers_item_good_in_both(self):
        bm25 = np.array([3.0, 2.0, 1.0])
        dense = np.array([0.1, 0.9, 0.2])
        fused = fuse_scores(bm25, dense, "rrf", 60, 1.0, 1.0)
        self.assertEqual(int(np.argmax(fused)), 1)  # rank 2 + rank 1 beats rank 1 + rank 3

    def test_zero_weight_reduces_to_single_retriever(self):
        bm25 = np.array([0.3, 5.0, 1.0, 2.0])
        dense = np.array([0.9, 0.1, 0.5, 0.2])
        for fusion in ("rrf", "score"):
            f = fuse_scores(bm25, dense, fusion, 60, 0.0, 1.0)
            self.assertEqual(list(np.argsort(-f, kind="stable")), list(np.argsort(-dense, kind="stable")))

    def test_constant_scores_do_not_crash(self):
        z = np.zeros(4)
        for norm in ("minmax", "zscore"):
            out = fuse_scores(z, z, "score", normalize=norm)
            self.assertTrue(np.all(np.isfinite(out)))


class HybridShortlisterTests(unittest.TestCase):
    def test_contract(self):
        problems = check_shortlister(
            lambda top_k: make(top_k=top_k), TOOLS[:3], ["weather in a city", "books by author"]
        )
        self.assertEqual(problems, [])

    def test_contract_score_fusion(self):
        problems = check_shortlister(
            lambda top_k: make(top_k=top_k, fusion="score", bm25_weight=0.3, dense_weight=0.7),
            TOOLS[:3], ["stock price of company"],
        )
        self.assertEqual(problems, [])

    def test_duplicates_removed_and_inventory_only(self):
        out = make().fit(TOOLS).rank("weather forecast", top_k=10)
        self.assertEqual(len(out), len(set(out)))
        self.assertTrue(set(out) <= {t["name"] for t in TOOLS})

    def test_empty_and_small_inventory(self):
        self.assertEqual(make().fit([]).rank("anything"), [])
        self.assertEqual(make().fit(TOOLS[:1]).rank("anything", top_k=5), ["get_stock_price"])

    def test_bm25_only_matches_member1_bm25_split(self):
        queries = ["weather forecast city", "stock price ticker", "books author"]
        ref = Bm25SplitShortlister().fit(TOOLS)
        hyb = make(bm25_weight=1.0, dense_weight=0.0).fit(TOOLS)
        for q in queries:
            self.assertEqual(hyb.rank(q, top_k=3), ref.rank(q, top_k=3))

    def test_deterministic(self):
        h = make().fit(TOOLS)
        self.assertEqual(h.rank("weather", top_k=3), h.rank("weather", top_k=3))

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            make(fusion="nope")
        with self.assertRaises(ValueError):
            make(bm25_weight=0.0, dense_weight=0.0)


if __name__ == "__main__":
    unittest.main()
