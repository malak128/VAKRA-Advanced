import json
from collections import defaultdict
from difflib import get_close_matches
from pathlib import Path


catalogue = json.loads(
    Path("configs/tools_catalog.json").read_text(encoding="utf-8")
)
gold_rows = json.loads(
    Path("results/gold_tools.json").read_text(encoding="utf-8")
)

by_name = defaultdict(list)

for tool in catalogue:
    by_name[tool["name"]].append(tool)

catalogue_names = list(by_name)

# 1. Inspect the missing gold tools and their closest catalogue candidates.
catalogue_set = set(catalogue_names)
missing_names = sorted({
    name
    for row in gold_rows
    for name in row.get("gold_tools", [])
    if name not in catalogue_set
})

print("\n========== MISSING GOLD TOOL INSPECTION ==========")

for missing_name in missing_names:
    print(f"\nGOLD NAME: {missing_name}")

    for row in gold_rows:
        if missing_name in row.get("gold_tools", []):
            print(
                f"Task: {row.get('uuid')} | "
                f"Capability: {row.get('capability')} | "
                f"Domain: {row.get('domain')}"
            )

    candidates = get_close_matches(
        missing_name,
        catalogue_names,
        n=5,
        cutoff=0.65,
    )

    print("Catalogue candidates:")

    for candidate in candidates:
        for tool in by_name[candidate]:
            print(json.dumps({
                "name": tool.get("name"),
                "domain": tool.get("domain"),
                "method": tool.get("method"),
                "path": tool.get("path"),
                "description": tool.get("description"),
                "parameters": tool.get("parameters"),
            }, indent=2, ensure_ascii=False))

# 2. Inspect duplicate catalogue names.
duplicates = {
    name: entries
    for name, entries in by_name.items()
    if len(entries) > 1
}

identical_duplicates = 0
conflicting_duplicates = 0

for name, entries in duplicates.items():
    signatures = {
        (
            tool.get("domain"),
            tool.get("method"),
            tool.get("path"),
            json.dumps(tool.get("parameters", {}), sort_keys=True),
        )
        for tool in entries
    }

    if len(signatures) == 1:
        identical_duplicates += 1
    else:
        conflicting_duplicates += 1

print("\n========== DUPLICATE NAME AUDIT ==========")
print(f"Catalogue records: {len(catalogue)}")
print(f"Unique names: {len(by_name)}")
print(f"Names occurring more than once: {len(duplicates)}")
print(f"Extra duplicate records: {len(catalogue) - len(by_name)}")
print(f"Identical-schema duplicate names: {identical_duplicates}")
print(f"Conflicting-schema duplicate names: {conflicting_duplicates}")

print("\nFirst 30 duplicate names:")

for name, entries in list(sorted(duplicates.items()))[:30]:
    print(f"\n{name} ({len(entries)} records)")

    for tool in entries:
        print(
            f"  Domain={tool.get('domain')} | "
            f"Method={tool.get('method')} | "
            f"Path={tool.get('path')}"
        )

# 3. Save a detailed report.
report = {
    "missing_gold_tools": [
        {
            "name": name,
            "tasks": [
                {
                    "uuid": row.get("uuid"),
                    "capability": row.get("capability"),
                    "domain": row.get("domain"),
                }
                for row in gold_rows
                if name in row.get("gold_tools", [])
            ],
            "candidates": [
                tool
                for candidate in get_close_matches(
                    name, catalogue_names, n=5, cutoff=0.65
                )
                for tool in by_name[candidate]
            ],
        }
        for name in missing_names
    ],
    "duplicate_summary": {
        "catalogue_records": len(catalogue),
        "unique_names": len(by_name),
        "duplicate_names": len(duplicates),
        "extra_duplicate_records": len(catalogue) - len(by_name),
        "identical_schema_names": identical_duplicates,
        "conflicting_schema_names": conflicting_duplicates,
    },
    "duplicates": {
        name: entries for name, entries in duplicates.items()
    },
}

Path("results/catalogue_name_inspection.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\nFull inspection saved to:")
print("results/catalogue_name_inspection.json")
