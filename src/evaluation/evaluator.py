"""Capability-and-domain scoped retrieval evaluation for VAKRA."""

import json
import platform
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from statistics import mean, median

from src.evaluation.metrics import aggregate_metrics, clean_ranked_names

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def percentile(values, percentage):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, ceil((percentage / 100) * len(ordered)) - 1)
    return ordered[index]


def load_gold_aliases(path=None):
    path = Path(path) if path else PROJECT_ROOT / "configs/gold_tool_aliases.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    aliases = {}
    for item in data.get("aliases", []):
        domain = item.get("domain")
        gold_name = item.get("gold_name")
        catalogue_name = item.get("catalogue_name")
        if not domain or not gold_name or not catalogue_name:
            raise ValueError(f"Invalid gold alias record: {item}")
        key = (domain, gold_name)
        if key in aliases:
            raise ValueError(f"Duplicate alias definition: {key}")
        aliases[key] = catalogue_name
    return aliases


def _pair(row):
    capability = row.get("capability")
    domain = row.get("domain")
    if not capability or not domain:
        raise ValueError(
            f"Task {row.get('uuid', '<unknown>')} must contain capability and domain."
        )
    return capability, domain


def load_pair_inventories(path):
    """Load verified or provisional pair inventories from JSON.

    Expected shape:
      {
        "schema_version": 1,
        "source": "MCP session.list_tools",
        "verified": true,
        "pairs": {
          "capability_2_dashboard_apis": {
            "authors": ["tool_a", "tool_b"]
          }
        }
      }
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("pairs"), dict):
        raise ValueError("Unsupported inventory file. Expected schema_version=1 and a pairs object.")
    inventories = {}
    for capability, domains in data["pairs"].items():
        if not isinstance(domains, dict):
            raise ValueError(f"Inventory domains for {capability} must be an object.")
        for domain, names in domains.items():
            if not isinstance(names, list) or not names:
                raise ValueError(f"Inventory for ({capability}, {domain}) must be a non-empty list.")
            if any(not isinstance(n, str) or not n.strip() for n in names):
                raise ValueError(f"Invalid tool name in inventory ({capability}, {domain}).")
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate tool names in inventory ({capability}, {domain}).")
            inventories[(capability, domain)] = set(names)
    return inventories, bool(data.get("verified", False)), data.get("source", "unspecified")


def _build_pair_toolsets(tools, rows, inventory_path=None, allow_unverified_inventory=False):
    """Build tool sets per (capability, domain), validating inventory membership.

    Without an inventory file, domain-filtered catalogue tools are used as a
    clearly-labelled provisional fallback. This does NOT prove MCP availability.
    """
    rows_by_pair = defaultdict(list)
    for row in rows:
        rows_by_pair[_pair(row)].append(row)

    catalogue_by_domain = defaultdict(dict)
    for tool in tools:
        domain, name = tool.get("domain"), tool.get("name")
        if not domain or not name:
            raise ValueError("Every catalogue tool needs a name and domain.")
        key = (domain, name)
        if name in catalogue_by_domain[domain]:
            raise ValueError(f"Duplicate tool name within domain: {key}")
        catalogue_by_domain[domain][name] = tool

    inventory_source = "domain_catalogue_fallback_unverified"
    inventory_verified = False
    pair_inventories = {}
    if inventory_path:
        pair_inventories, inventory_verified, inventory_source = load_pair_inventories(inventory_path)
        if not inventory_verified and not allow_unverified_inventory:
            raise ValueError(
                "The supplied inventory is marked verified=false. "
                "Pass allow_unverified_inventory=True only for provisional experiments."
            )

    pair_tools = {}
    for capability, domain in sorted(rows_by_pair):
        available = catalogue_by_domain.get(domain, {})
        if inventory_path:
            key = (capability, domain)
            if key not in pair_inventories:
                raise ValueError(f"Missing inventory for capability-domain pair {key}.")
            requested_names = pair_inventories[key]
            # IBM's MCP wrapper exposes every endpoint whose path starts with
            # /v1/<domain>, so e.g. domain "world" also exposes the
            # "world_development_indicators" tools. Mirror that rule so the
            # candidate pool equals what the agent really sees at runtime.
            reachable = dict(available)
            prefix = f"/v1/{domain}"
            for tool in tools:
                if str(tool.get("path", "")).startswith(prefix) and tool["name"] not in reachable:
                    reachable[tool["name"]] = tool
            missing = sorted(requested_names - set(reachable))
            if missing:
                raise ValueError(
                    f"Inventory for {key} contains names absent from catalogue: {missing[:10]}"
                )
            selected = [reachable[name] for name in sorted(requested_names)]
        else:
            selected = list(available.values())

        if not selected:
            raise ValueError(f"No tools available for capability-domain pair ({capability}, {domain}).")
        pair_tools[(capability, domain)] = selected

    return rows_by_pair, pair_tools, inventory_source, inventory_verified


def resolve_gold_rows(rows, pair_tools, aliases):
    """Resolve original gold labels against the inventory for each task pair."""
    names_by_pair = {
        pair: {tool["name"] for tool in pair_tool_list}
        for pair, pair_tool_list in pair_tools.items()
    }
    resolved_rows, original_by_uuid = [], {}
    for row in rows:
        pair = _pair(row)
        names = names_by_pair.get(pair, set())
        if not names:
            raise ValueError(f"No inventory found for task pair {pair}.")
        original_gold = row["gold_tools"]
        resolved_gold = []
        for gold_name in original_gold:
            if gold_name in names:
                resolved = gold_name
            else:
                resolved = aliases.get((pair[1], gold_name))
                if resolved is None or resolved not in names:
                    raise ValueError(
                        f"Cannot resolve gold tool '{gold_name}' within capability-domain pair {pair} "
                        f"for task {row['uuid']}."
                    )
            if resolved not in resolved_gold:
                resolved_gold.append(resolved)
        if not resolved_gold:
            raise ValueError(f"Task {row['uuid']} has no resolved gold tools.")
        resolved_rows.append({**row, "gold_tools": resolved_gold})
        original_by_uuid[row["uuid"]] = list(original_gold)
    return resolved_rows, original_by_uuid


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_evaluation(
    shortlister_factory,
    tools,
    rows,
    method_name,
    split_name,
    ks=(10, 20, 50),
    seed=42,
    output_dir="results/experiments",
    method_config=None,
    alias_path=None,
    inventory_path=None,
    allow_unverified_inventory=False,
):
    ks = sorted(set(int(k) for k in ks))
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("All k values must be positive integers.")
    if not rows:
        raise ValueError("Evaluation dataset is empty.")

    rows_by_pair, pair_tools, inventory_source, inventory_verified = _build_pair_toolsets(
        tools, rows, inventory_path, allow_unverified_inventory
    )
    aliases = load_gold_aliases(alias_path)
    metric_rows, original_gold_by_uuid = resolve_gold_rows(rows, pair_tools, aliases)

    models, fit_times, available_names = {}, {}, {}
    max_k = max(ks)
    for pair in sorted(rows_by_pair):
        capability, domain = pair
        scoped_tools = pair_tools[pair]
        model = shortlister_factory(top_k=max_k)
        start = time.perf_counter()
        model.fit(scoped_tools)
        fit_times[f"{capability}::{domain}"] = time.perf_counter() - start
        models[pair] = model
        available_names[pair] = {tool["name"] for tool in scoped_tools}
        print(
            f"Fitted {method_name} for ({capability}, {domain}): {len(scoped_tools)} tools",
            flush=True,
        )

    predictions, prediction_records, error_records, query_times = {}, [], [], []
    for index, row in enumerate(metric_rows, start=1):
        uuid = row["uuid"]
        pair = _pair(row)
        start = time.perf_counter()
        ranked = models[pair].rank(row["query"], top_k=max_k)
        query_times.append(time.perf_counter() - start)
        ranked = clean_ranked_names(ranked)
        unknown = [name for name in ranked if name not in available_names[pair]]
        if unknown:
            raise ValueError(f"{method_name} returned tools outside pair {pair}: {unknown[:5]}")
        ranked = ranked[:max_k]
        predictions[uuid] = ranked

        canonical_gold = row["gold_tools"]
        original_gold = original_gold_by_uuid[uuid]
        missing_by_k, missing_canonical = {}, {}
        for k in ks:
            found = set(ranked[:k])
            missing = sorted(set(canonical_gold) - found)
            if missing:
                missing_canonical[str(k)] = missing
                missing_by_k[str(k)] = [
                    original for original in original_gold
                    if aliases.get((pair[1], original), original) not in found
                ]

        record = {
            "uuid": uuid,
            "capability": pair[0],
            "domain": pair[1],
            "query": row["query"],
            "gold_tools": original_gold,
            "resolved_gold_tools": canonical_gold,
            "ranked_tools": ranked,
        }
        prediction_records.append(record)
        if missing_by_k:
            error_records.append({
                **record,
                "missing_gold_by_k": missing_by_k,
                "missing_catalogue_names_by_k": missing_canonical,
            })
        if index % 100 == 0 or index == len(metric_rows):
            print(f"{method_name}: {index}/{len(metric_rows)} queries evaluated", flush=True)

    overall = aggregate_metrics(metric_rows, predictions, ks)
    capability_groups, domain_groups, pair_groups = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in metric_rows:
        capability_groups[row["capability"]].append(row)
        domain_groups[row["domain"]].append(row)
        pair_groups[_pair(row)].append(row)

    by_capability = {key: aggregate_metrics(group, predictions, ks) for key, group in sorted(capability_groups.items())}
    by_domain = {key: aggregate_metrics(group, predictions, ks) for key, group in sorted(domain_groups.items())}
    by_capability_domain = {
        f"{capability}::{domain}": aggregate_metrics(group, predictions, ks)
        for (capability, domain), group in sorted(pair_groups.items())
    }

    fit_total = sum(fit_times.values())
    metadata = {
        "method": method_name,
        "split": split_name,
        "seed": seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "num_catalogue_records": len(tools),
        "num_tasks": len(metric_rows),
        "num_domains": len(domain_groups),
        "num_capability_domain_pairs": len(rows_by_pair),
        "tool_scope": "capability_and_domain",
        "inventory_source": inventory_source,
        "inventory_verified": inventory_verified,
        "tools_per_capability_domain": {
            f"{cap}::{dom}": len(available_names[(cap, dom)])
            for cap, dom in sorted(available_names)
        },
        "top_k_values": ks,
        "fit_seconds_total": fit_total,
        "fit_seconds_by_capability_domain": fit_times,
        "query_latency_ms": {
            "mean": mean(query_times) * 1000,
            "median": median(query_times) * 1000,
            "p95": percentile(query_times, 95) * 1000,
        },
        "gold_aliases_applied": len(aliases),
        "method_config": method_config or {},
        "metric_definitions": {
            "all_gold": "1 when every resolved gold tool is in top-k.",
            "precision": "Relevant tools in top-k divided by k.",
            "recall": "Relevant tools in top-k divided by number of resolved gold tools.",
            "mrr": "Reciprocal rank of the first relevant tool in top-k.",
            "aggregation": "Macro-average across tasks.",
        },
        "warning": None if inventory_verified else (
            "Inventory is NOT verified against MCP. Domain-filtered catalogue tools "
            "were used independently for each capability-domain pair; results are provisional."
        ),
    }
    report = {
        "metadata": metadata,
        "overall": overall,
        "by_capability": by_capability,
        "by_domain": by_domain,
        "by_capability_domain": by_capability_domain,
        "error_count_at_max_k": sum(1 for error in error_records if str(max_k) in error["missing_gold_by_k"]),
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "metrics.json", report)
    write_jsonl(output_dir / "predictions.jsonl", prediction_records)
    write_jsonl(output_dir / "errors.jsonl", error_records)

    print(f"\nMethod: {method_name}\nSplit: {split_name}")
    print(f"Retrieval scope: capability + domain ({len(models)} pair-specific models)")
    print(f"Inventory verified against MCP: {inventory_verified}")
    print(f"Total fit time: {fit_total:.3f} seconds")
    print(
        "Query latency: "
        f"mean={metadata['query_latency_ms']['mean']:.3f} ms, "
        f"median={metadata['query_latency_ms']['median']:.3f} ms, "
        f"p95={metadata['query_latency_ms']['p95']:.3f} ms"
    )
    print("\nOverall results:")
    for k, values in overall.items():
        print(
            f"@{k}: all-gold={values['all_gold'] * 100:.2f}% "
            f"({values['all_gold_hits']}/{values['num_tasks']}), "
            f"precision={values['precision'] * 100:.2f}%, "
            f"recall={values['recall'] * 100:.2f}%, MRR={values['mrr']:.4f}"
        )
    print(f"\nSaved results to: {output_dir}")
    if not inventory_verified:
        warnings.warn(metadata["warning"], RuntimeWarning)
    return report
