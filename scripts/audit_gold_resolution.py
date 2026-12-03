import json
from collections import Counter, defaultdict
from pathlib import Path


CATALOG_PATH = Path("configs/tools_catalog.json")
GOLD_PATH = Path("results/gold_tools.json")

# Provisional aliases: original gold label -> catalogue label.
ALIASES = {
    "get_percentage_non_essential_genes_negative_expression_correlation":
        "get_pct_non_essential_genes_negative_expression_correlation",

    "get_percentage_positive_expression_correlation_by_phenotype_motif":
        "get_pct_positive_expression_correlation_by_phenotype_motif",

    "get_countries_with_cities_in_population_range_and_low_life_expectancy":
        "get_countries_with_cities_in_population_range_and_low_life",
}


def main():
    catalogue = json.loads(
        CATALOG_PATH.read_text(encoding="utf-8")
    )
    rows = json.loads(
        GOLD_PATH.read_text(encoding="utf-8")
    )

    by_name = defaultdict(list)
    by_domain_name = defaultdict(list)

    for tool in catalogue:
        name = tool["name"]
        domain = tool.get("domain", "unknown")

        by_name[name].append(tool)
        by_domain_name[(domain, name)].append(tool)

    exact_resolved = 0
    alias_resolved = 0
    other_domain_only = 0
    ambiguous_same_domain = 0
    unresolved = 0

    duplicated_name_references = 0
    total_references = 0

    issue_examples = []
    alias_examples = []

    for row in rows:
        task_domain = row.get("domain", "unknown")
        uuid = row.get("uuid")

        for gold_name in row.get("gold_tools", []):
            total_references += 1

            global_matches = by_name.get(gold_name, [])
            local_matches = by_domain_name.get(
                (task_domain, gold_name), []
            )

            if len(global_matches) > 1:
                duplicated_name_references += 1

            if len(local_matches) == 1:
                exact_resolved += 1
                continue

            if len(local_matches) > 1:
                ambiguous_same_domain += 1
                issue_examples.append({
                    "type": "ambiguous_same_domain",
                    "uuid": uuid,
                    "domain": task_domain,
                    "gold_name": gold_name,
                    "matching_schemas": local_matches,
                })
                continue

            # Check a documented candidate alias in the same domain.
            alias_name = ALIASES.get(gold_name)

            if alias_name:
                alias_matches = by_domain_name.get(
                    (task_domain, alias_name), []
                )

                if len(alias_matches) == 1:
                    alias_resolved += 1
                    alias_examples.append({
                        "uuid": uuid,
                        "domain": task_domain,
                        "gold_name": gold_name,
                        "catalogue_name": alias_name,
                        "path": alias_matches[0].get("path"),
                        "description": alias_matches[0].get("description"),
                    })
                    continue

                if len(alias_matches) > 1:
                    ambiguous_same_domain += 1
                    issue_examples.append({
                        "type": "ambiguous_alias",
                        "uuid": uuid,
                        "domain": task_domain,
                        "gold_name": gold_name,
                        "alias": alias_name,
                        "matching_schemas": alias_matches,
                    })
                    continue

            if global_matches:
                other_domain_only += 1
                issue_examples.append({
                    "type": "other_domain_only",
                    "uuid": uuid,
                    "domain": task_domain,
                    "gold_name": gold_name,
                    "catalogue_domains": sorted({
                        tool.get("domain", "unknown")
                        for tool in global_matches
                    }),
                })
            else:
                unresolved += 1
                issue_examples.append({
                    "type": "unresolved",
                    "uuid": uuid,
                    "domain": task_domain,
                    "gold_name": gold_name,
                })

    # Inspect repeated (domain, name) combinations separately.
    repeated_domain_names = {
        f"{domain}::{name}": tools
        for (domain, name), tools in by_domain_name.items()
        if len(tools) > 1
    }

    print("\n========== DOMAIN RESOLUTION SUMMARY ==========")
    print(f"Gold tool references: {total_references}")
    print(f"Exact unique matches in task domain: {exact_resolved}")
    print(f"Verified-candidate alias matches: {alias_resolved}")
    print(f"Matches only in another domain: {other_domain_only}")
    print(f"Ambiguous matches within task domain: {ambiguous_same_domain}")
    print(f"Completely unresolved: {unresolved}")
    print(f"References with globally duplicated names: {duplicated_name_references}")

    print("\nAlias candidates resolved:")
    for item in alias_examples:
        print(
            f"  {item['gold_name']}\n"
            f"    -> {item['catalogue_name']}\n"
            f"    Domain: {item['domain']}\n"
            f"    Path: {item['path']}"
        )

    print("\nProblem examples:")
    for item in issue_examples[:30]:
        print(json.dumps(item, indent=2, ensure_ascii=False))

    print("\n========== DOMAIN DUPLICATES ==========")
    print(
        "Repeated name+domain combinations:",
        len(repeated_domain_names)
    )

    if repeated_domain_names:
        for key, tools in list(repeated_domain_names.items())[:20]:
            print(f"\n{key}")

            for tool in tools:
                print(
                    f"  {tool.get('method')} "
                    f"{tool.get('path')}"
                )

    report = {
        "catalogue_records": len(catalogue),
        "gold_tasks": len(rows),
        "gold_references": total_references,
        "resolution": {
            "exact_unique_same_domain": exact_resolved,
            "alias_candidate_same_domain": alias_resolved,
            "other_domain_only": other_domain_only,
            "ambiguous_same_domain": ambiguous_same_domain,
            "unresolved": unresolved,
        },
        "globally_duplicated_name_references": duplicated_name_references,
        "alias_candidates": alias_examples,
        "issues": issue_examples,
        "repeated_domain_name_combinations": repeated_domain_names,
    }

    Path("results/gold_resolution_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nFull report saved to:")
    print("results/gold_resolution_audit.json")

    if (
        exact_resolved + alias_resolved == total_references
        and not other_domain_only
        and not ambiguous_same_domain
        and not unresolved
        and not repeated_domain_names
    ):
        print("\nPASS: All gold references resolve uniquely within their task domains.")
    else:
        print("\nREVIEW REQUIRED: Some references still need investigation.")


if __name__ == "__main__":
    main()
