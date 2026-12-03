import unittest

from src.evaluation.metrics import (
    clean_ranked_names,
    query_metrics,
)


class TestRetrievalMetrics(unittest.TestCase):

    def setUp(self):
        self.gold = ["tool_a", "tool_b"]
        self.ranking = ["tool_x", "tool_b", "tool_a"]

    def test_all_gold_at_2(self):
        result = query_metrics(self.gold, self.ranking, 2)

        self.assertEqual(result["all_gold"], 0.0)
        self.assertEqual(result["recall"], 0.5)

    def test_all_gold_at_3(self):
        result = query_metrics(self.gold, self.ranking, 3)

        self.assertEqual(result["all_gold"], 1.0)
        self.assertEqual(result["recall"], 1.0)

    def test_precision_at_3(self):
        result = query_metrics(self.gold, self.ranking, 3)

        self.assertAlmostEqual(result["precision"], 2 / 3)

    def test_mrr(self):
        result = query_metrics(self.gold, self.ranking, 3)

        # The first relevant tool is ranked second.
        self.assertEqual(result["mrr"], 0.5)

    def test_no_relevant_tool(self):
        result = query_metrics(
            self.gold,
            ["tool_x", "tool_y"],
            2,
        )

        self.assertEqual(result["all_gold"], 0.0)
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["mrr"], 0.0)

    def test_duplicate_predictions_are_removed(self):
        result = clean_ranked_names([
            "tool_a",
            "tool_b",
            "tool_a",
            "",
            None,
        ])

        self.assertEqual(result, ["tool_a", "tool_b"])


if __name__ == "__main__":
    unittest.main()
