"""Build the tool list for every (capability, domain) pair in the verified MCP inventory.

Mirrors the selection rule in src/evaluation/evaluator.py so the deployed service ranks
exactly the same candidate pool that was evaluated offline.
"""

from collections import defaultdict
from pathlib import Path

from src.evaluation import load_tools
from src.evaluation.evaluator import load_pair_inventories

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INVENTORY = PROJECT_ROOT / "configs/mcp_inventory.json"


def build_all_pair_tools(inventory_path=DEFAULT_INVENTORY):
    tools = load_tools()
    catalogue_by_domain = defaultdict(dict)
    for tool in tools:
        catalogue_by_domain[tool["domain"]][tool["name"]] = tool

    pair_inventories, _verified, _source = load_pair_inventories(inventory_path)
    pair_tools = {}
    for (capability, domain), names in pair_inventories.items():
        reachable = dict(catalogue_by_domain.get(domain, {}))
        prefix = f"/v1/{domain}"
        for tool in tools:
            if str(tool.get("path", "")).startswith(prefix) and tool["name"] not in reachable:
                reachable[tool["name"]] = tool
        selected = [reachable[n] for n in sorted(names) if n in reachable]
        if selected:
            pair_tools[(capability, domain)] = selected
    return pair_tools
