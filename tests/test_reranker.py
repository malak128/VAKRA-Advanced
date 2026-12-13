"""Unit tests for the cross-encoder reranker (Member 4, V4).

The real models are never loaded here: a fake base retriever and a fake
cross-encoder are injected so the tests are fast and offline. They check the
shared shortlister contract plus the reranker's own behaviour (that the
cross-encoder scores actually reorder the base candidates, deterministically).
"""
import unittest

from src.evaluation.contract import check_shortlister
from src.shortlisters.reranker import RerankerShortlister


TOOLS = [
    {"name": "get_country_by_car_name", "description": "origin country of a car",
     "parameters": {}},
    {"name": "get_percentage_produced_in_usa", "description": "percentage produced in usa",
     "parameters": {}},
    {"name": "get_percentage_produced_in_country", "description": "percentage produced in a country",
     "parameters": {}},
    {"name": "get_weather_today", "description": "weather for a city", "parameters": {}},
    {"name": "list_books", "description": "list books by author", "parameters": {}},
    {"name": "get_weather_today", "description": "duplicate name", "parameters": {}},
]


class FakeBase:
    """Deterministic base retriever: returns fitted tool names in order."""

    def __init__(self):
        self._names = []

    def fit(self, tools):
        seen = set()
        self._names = []
        for t in tools:
            n = t.get("name", "")
            if n and n not in seen:
                seen.add(n)
                self._names.append(n)
        return self

    def rank(self, query, top_k=20):
        return self._names[:top_k]


class FakeCrossEncoder:
    """Scores a (query, tool_text) pair by shared-word overlap."""

    def predict(self, pairs, batch_size=64, show_progress_bar=False):
        scores = []
        for query, text in pairs:
            q = set(query.lower().split())
            d = set(text.lower().split())
            scores.append(float(len(q & d)))
        return scores


def make(top_k=20, pool_size=50):
    return RerankerShortlister(
        top_k=top_k, pool_size=pool_size,
        base=FakeBase(), cross_encoder=FakeCrossEncoder(),
    )


class TestRerankerShortlister(unittest.TestCase):
    def test_contract_checker_passes(self):
        factory = lambda top_k=20: make(top_k=top_k)  # noqa: E731
        problems = check_shortlister(
            factory, TOOLS,
            ["percentage produced in a country", "weather for a city"],
            top_k=3,
        )
        self.assertEqual(problems, [], msg=f"contract violations: {problems}")

    def test_cross_encoder_reorders_base(self):
        s = make(top_k=3, pool_size=6).fit(TOOLS)
        # Base order puts get_country_by_car_name first; the query overlaps most
        # with the "percentage produced in a country" tool, so the CE lifts it.
        out = s.rank("percentage produced in a country", top_k=3)
        self.assertEqual(out[0], "get_percentage_produced_in_country")

    def test_valid_unique_bounded_from_inventory(self):
        s = make(top_k=3).fit(TOOLS)
        out = s.rank("weather for a city", top_k=3)
        self.assertLessEqual(len(out), 3)
        self.assertEqual(len(set(out)), len(out))
        self.assertTrue(set(out) <= {t["name"] for t in TOOLS})

    def test_deterministic(self):
        s = make(top_k=4).fit(TOOLS)
        q = "percentage produced"
        self.assertEqual(s.rank(q, top_k=4), s.rank(q, top_k=4))

    def test_pool_size_never_below_top_k(self):
        s = make(top_k=20, pool_size=5)
        self.assertGreaterEqual(s.pool_size, 20)

    def test_empty_and_single(self):
        self.assertEqual(make().fit([]).rank("anything"), [])
        single = make(top_k=5).fit([TOOLS[0]])
        self.assertEqual(single.rank("origin country"), ["get_country_by_car_name"])

    def test_bad_text_mode_rejected(self):
        with self.assertRaises(ValueError):
            RerankerShortlister(text_mode="nope")


if __name__ == "__main__":
    unittest.main()
