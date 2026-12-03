import json
from collections import Counter, defaultdict
from difflib import get_close_matches
from pathlib import Path


CATALOG_PATH = Path("configs/tools_catalog.json")
GOLD_PATH = Path("results/gold_tools.json")


def main():
    tools = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    rows = json.loads(GOLD_PATH.read_text(encoding="utf-8"))

    catalogue_names = [tool["name"] for tool in tools]
    catalogue_set = set(catalogue_names)

    name_frequency = Counter()
    missing_references = Counter()
    missing_by_capability = Counter()
    missing_by_domain = Counter()

    affected_tasks = []
    examples = defaultdict(list)

    total_gold_references = 0

    for row in rows:
        gold = row.get("gold_tools", [])
        total_gold_references += len(gold)

        missing = sorted(set(gold) - catalogue_set)

        if not missing:
            continue

        affected_tasks.append(row)

        capability = row.get("capability", "unknown")
        domain = row.get("domain", "unknown")

        missing_by_capability[capability] += 1
        missing_by_domain[(capability, domain)] += 1

        for name in missing:
            missing_references[name] += 1

            if len(examples[name]) < 3:
                examples[name].append({
                    "uuid": row.get("uuid"),
                    "capability": capability,
                    "domain": domain,
                })

    total_missing = sum(missing_references.values())

    print("\n========== CATALOGUE AUDIT ==========")
    print(f"Catalogue records: {len(tools)}")
    print(f"Unique catalogue names: {len(catalogue_set)}")
    print(f"Gold task records: {len(rows)}")
    print(f"Gold tool references: {total_gold_references}")
    print(f"Tasks with missing tools: {len(affected_tasks)}")
    print(f"Unique missing tool names: {len(missing_references)}")
    print(f"Missing gold references: {total_missing}")

    print("\nMissing tasks by capability:")

    for capability, count in sorted(missing_by_capability.items()):
        print(f"  {capability}: {count}")

    print("\nAffected domains:")

    for (capability, domain), count in sorted(missing_by_domain.items()):
        print(f"  {capability} / {domain}: {count} tasks")

    print("\nMost frequent missing tools:")

    for name, count in missing_references.most_common(30):
        suggestions = get_close_matches(
            name,
            catalogue_names,
            n=3,
            cutoff=0.75,
        )

        print(f"\n{name}")
        print(f"  Missing references: {count}")
        print(f"  Similar catalogue names: {suggestions}")
        print(f"  Examples: {examples[name]}")

    report = {
        "catalogue_records": len(tools),
        "unique_catalogue_names": len(catalogue_set),
        "gold_tasks": len(rows),
        "gold_tool_references": total_gold_references,
        "tasks_with_missing_tools": len(affected_tasks),
        "unique_missing_tools": len(missing_references),
        "missing_references": total_missing,
        "missing_by_capability": dict(missing_by_capability),
        "missing_tools": [
            {
                "name": name,
                "reference_count": count,
                "examples": examples[name],
            }
            for name, count in missing_references.most_common()
        ],
    }

    output = Path("results/catalogue_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nFull audit saved to: {output}")


if __name__ == "__main__":
    main()
