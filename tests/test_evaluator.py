import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.evaluator import run_evaluation


class RecordingShortlister:
    fitted_pairs = []

    def __init__(self, top_k=20):
        self.top_k = top_k
        self.tools = []

    def fit(self, tools):
        self.tools = tools
        self.names = {tool["name"] for tool in tools}
        self.domains = {tool["domain"] for tool in tools}
        if len(self.domains) != 1:
            raise AssertionError(f"Mixed domains in fit: {self.domains}")
        RecordingShortlister.fitted_pairs.append(tuple(sorted(self.names)))
        return self

    def rank(self, query, top_k=20):
        return [tool["name"] for tool in self.tools[:top_k]]


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        RecordingShortlister.fitted_pairs = []
        self.tools = [
            {"name": "tool_a", "domain": "authors"},
            {"name": "tool_b", "domain": "authors"},
            {"name": "other_domain_tool", "domain": "books"},
        ]
        self.rows = [
            {"uuid": "c2_authors", "capability": "capability_2_dashboard_apis", "domain": "authors", "query": "authors query", "gold_tools": ["tool_a"]},
            {"uuid": "c3_authors", "capability": "capability_3_multihop_reasoning", "domain": "authors", "query": "authors query", "gold_tools": ["tool_b"]},
        ]

    def test_models_are_separate_for_same_domain_different_capabilities(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_evaluation(
                shortlister_factory=RecordingShortlister,
                tools=self.tools,
                rows=self.rows,
                method_name="pair_test",
                split_name="test",
                ks=[1, 2],
                output_dir=temp,
            )
        self.assertEqual(report["metadata"]["num_capability_domain_pairs"], 2)
        self.assertEqual(report["metadata"]["tool_scope"], "capability_and_domain")
        self.assertIn("capability_2_dashboard_apis::authors", report["by_capability_domain"])
        self.assertIn("capability_3_multihop_reasoning::authors", report["by_capability_domain"])
        self.assertEqual(len(RecordingShortlister.fitted_pairs), 2)
        # Separate models are fitted even though the provisional domain catalogue is the same.
        self.assertEqual(RecordingShortlister.fitted_pairs[0], RecordingShortlister.fitted_pairs[1])

    def test_inventory_limits_tools_to_exact_pair(self):
        with tempfile.TemporaryDirectory() as temp:
            inventory = Path(temp) / "inventory.json"
            inventory.write_text(json.dumps({
                "schema_version": 1,
                "source": "test_fixture",
                "verified": True,
                "pairs": {
                    "capability_2_dashboard_apis": {"authors": ["tool_a"]},
                    "capability_3_multihop_reasoning": {"authors": ["tool_b"]},
                },
            }), encoding="utf-8")
            report = run_evaluation(
                shortlister_factory=RecordingShortlister,
                tools=self.tools,
                rows=self.rows,
                method_name="inventory_test",
                split_name="test",
                ks=[1],
                output_dir=Path(temp) / "out",
                inventory_path=inventory,
            )
        self.assertTrue(report["metadata"]["inventory_verified"])
        self.assertEqual(report["overall"]["1"]["all_gold"], 1.0)

    def test_rejects_unverified_inventory_by_default(self):
        with tempfile.TemporaryDirectory() as temp:
            inventory = Path(temp) / "inventory.json"
            inventory.write_text(json.dumps({
                "schema_version": 1,
                "source": "candidate_template",
                "verified": False,
                "pairs": {
                    "capability_2_dashboard_apis": {"authors": ["tool_a", "tool_b"]},
                    "capability_3_multihop_reasoning": {"authors": ["tool_a", "tool_b"]},
                },
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "verified=false"):
                run_evaluation(
                    shortlister_factory=RecordingShortlister,
                    tools=self.tools,
                    rows=self.rows,
                    method_name="unverified_test",
                    split_name="test",
                    ks=[1],
                    output_dir=Path(temp) / "out",
                    inventory_path=inventory,
                )

    def test_rejects_gold_tool_missing_from_pair_inventory(self):
        bad_rows = [{**self.rows[0], "gold_tools": ["other_domain_tool"]}]
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "Cannot resolve gold tool"):
                run_evaluation(
                    shortlister_factory=RecordingShortlister,
                    tools=self.tools,
                    rows=bad_rows,
                    method_name="bad_gold_test",
                    split_name="test",
                    ks=[1],
                    output_dir=temp,
                )


if __name__ == "__main__":
    unittest.main()
