"""Offline unit tests for the LLM selector (V3 tool-caller + V4 verifier).

No Ollama server is contacted: a fake client and fake base are injected, so the
tests run anywhere and are deterministic.
"""
import unittest

from src.evaluation.contract import check_shortlister
from src.shortlisters.llm_select import (
    LlmToolCallerShortlister,
    LlmVerifierShortlister,
    parse_selection,
)

TOOLS = [
    {"name": "get_country_by_car_name", "description": "origin country of a car", "parameters": {}},
    {"name": "get_percentage_produced_in_usa", "description": "percentage produced in usa", "parameters": {}},
    {"name": "get_percentage_produced_in_country", "description": "percentage produced in a country", "parameters": {}},
    {"name": "get_weather_today", "description": "weather for a city", "parameters": {}},
    {"name": "get_weather_today", "description": "duplicate name", "parameters": {}},
]


class FakeBase:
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


class FakeClient:
    """Returns a fixed JSON selection; records the last prompt for assertions."""

    def __init__(self, names):
        self._names = names
        self.last_user = None

    def chat(self, system, user):
        self.last_user = user
        import json
        return "Here you go: " + json.dumps(self._names)


def make(selection, **kw):
    return LlmToolCallerShortlister(base=FakeBase(), client=FakeClient(selection), **kw)


class TestParseSelection(unittest.TestCase):
    def test_json_array(self):
        valid = {"a", "b", "c"}
        self.assertEqual(parse_selection('["b","a","x"]', valid), ["b", "a"])

    def test_line_fallback_and_dedup(self):
        valid = {"get_weather_today", "get_country_by_car_name"}
        text = "1. get_country_by_car_name\n2. get_weather_today\n2. get_weather_today"
        self.assertEqual(parse_selection(text, valid),
                         ["get_country_by_car_name", "get_weather_today"])


class TestLlmSelect(unittest.TestCase):
    def test_contract_checker_passes(self):
        factory = lambda top_k=20: make(["get_weather_today"], top_k=top_k)  # noqa: E731
        problems = check_shortlister(factory, TOOLS, ["weather?", "cars?"], top_k=3)
        self.assertEqual(problems, [], msg=f"violations: {problems}")

    def test_llm_selection_goes_first(self):
        s = make(["get_percentage_produced_in_country"], top_k=3).fit(TOOLS)
        out = s.rank("percentage produced in a country", top_k=3)
        self.assertEqual(out[0], "get_percentage_produced_in_country")
        # remaining slots filled from base order, no dupes, within inventory
        self.assertEqual(len(set(out)), len(out))
        self.assertTrue(set(out) <= {t["name"] for t in TOOLS})

    def test_junk_llm_output_falls_back_to_base(self):
        s = make([], top_k=3).fit(TOOLS)  # empty selection
        out = s.rank("anything", top_k=3)
        self.assertEqual(out, ["get_country_by_car_name",
                               "get_percentage_produced_in_usa",
                               "get_percentage_produced_in_country"])

    def test_few_shot_prompt_contains_examples(self):
        client = FakeClient(["get_weather_today"])
        s = LlmToolCallerShortlister(
            base=FakeBase(), client=client, prompt_mode="few_shot",
            few_shot_examples=[("sample question", ["tool_a"])], top_k=2,
        ).fit(TOOLS)
        s.rank("weather?", top_k=2)
        self.assertIn("Examples:", client.last_user)
        self.assertIn("sample question", client.last_user)

    def test_verifier_uses_verify_prompt(self):
        client = FakeClient(["get_weather_today"])
        v = LlmVerifierShortlister(base=FakeBase(), client=client, top_k=2).fit(TOOLS)
        self.assertEqual(v.prompt_mode, "verify")
        v.rank("weather?", top_k=2)
        self.assertIn("verify", client.last_user.lower())


if __name__ == "__main__":
    unittest.main()
