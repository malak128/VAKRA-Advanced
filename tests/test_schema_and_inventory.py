import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation import load_tools, load_split_rows
from src.evaluation.contract import check_shortlister
from src.evaluation.evaluator import (
    PROJECT_ROOT, _build_pair_toolsets, load_gold_aliases, resolve_gold_rows,
)
from src.shortlisters.bm25 import Bm25Shortlister
from src.shortlisters.schema_text import format_tool
from src.shortlisters.tfidf import TfidfShortlister

TOOL = {"name": "get_x", "domain": "d", "method": "GET", "path": "/v1/d/x",
        "description": "desc", "parameters": {"p": {"type": "str", "description": "pdesc"}}}


def _inv(pairs, verified=True):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump({"schema_version": 1, "source": "test", "verified": verified, "pairs": pairs}, f)
    f.close()
    return f.name


class SchemaText(unittest.TestCase):
    def test_modes(self):
        basic, expanded = format_tool(TOOL, "basic"), format_tool(TOOL, "expanded")
        self.assertNotIn("pdesc", basic)
        for token in ("pdesc", "GET", "v1", "str"):
            self.assertIn(token, expanded)
        with self.assertRaises(ValueError):
            format_tool(TOOL, "bogus")


class PrefixInventory(unittest.TestCase):
    def setUp(self):
        mk = lambda n, d: {**TOOL, "name": n, "domain": d, "path": f"/v1/{d}/{n}"}
        self.tools = [mk("a", "world"), mk("b", "world_development_indicators"), mk("c", "other")]
        self.rows = [{"uuid": "1", "capability": "c2", "domain": "world", "query": "q", "gold_tools": ["a"]}]

    def test_prefix_exposed_tools_are_reachable(self):
        inv = _inv({"c2": {"world": ["a", "b"]}})
        _, pair_tools, _, verified = _build_pair_toolsets(self.tools, self.rows, inv)
        self.assertTrue(verified)
        self.assertEqual([t["name"] for t in pair_tools[("c2", "world")]], ["a", "b"])

    def test_unrelated_tool_in_inventory_is_rejected(self):
        with self.assertRaises(ValueError):
            _build_pair_toolsets(self.tools, self.rows, _inv({"c2": {"world": ["a", "c"]}}))

    def test_unverified_inventory_is_blocked(self):
        with self.assertRaises(ValueError):
            _build_pair_toolsets(self.tools, self.rows, _inv({"c2": {"world": ["a"]}}, verified=False))


class RealRepositoryData(unittest.TestCase):
    """Integration checks on the committed data. These are the 'is everything wired up' tests."""

    @classmethod
    def setUpClass(cls):
        cls.tools = load_tools()
        cls.rows = [r for s in ("train", "dev", "internal_test") for r in load_split_rows(s)]
        cls.inv_path = PROJECT_ROOT / "configs/mcp_inventory.json"

    def test_splits_partition_all_tasks(self):
        uuids = [r["uuid"] for r in self.rows]
        self.assertEqual(len(uuids), len(set(uuids)))
        gold = json.loads((PROJECT_ROOT / "results/gold_tools.json").read_text())
        self.assertEqual(len(uuids), len(gold))

    def test_inventory_verified_and_covers_every_pair_and_gold_tool(self):
        self.assertTrue(self.inv_path.exists(), "run scripts/extract_mcp_inventory.py")
        _, pair_tools, _, verified = _build_pair_toolsets(self.tools, self.rows, self.inv_path)
        self.assertTrue(verified)
        self.assertEqual(len(pair_tools), 68)
        resolve_gold_rows(self.rows, pair_tools, load_gold_aliases())  # raises if any gold unresolved

    def test_lexical_methods_meet_contract(self):
        pool = [t for t in self.tools if t["domain"] == "address"]
        for cls in (Bm25Shortlister, TfidfShortlister):
            self.assertEqual(check_shortlister(cls, pool, ["how many households in a county"]), [])

    def test_contract_catches_out_of_pool_tool(self):
        class Bad:
            def __init__(self, top_k=20): pass
            def fit(self, tools): return self
            def rank(self, query, top_k=20): return ["not_a_real_tool"]
        self.assertTrue(check_shortlister(Bad, [TOOL], ["q"]))


if __name__ == "__main__":
    unittest.main()
