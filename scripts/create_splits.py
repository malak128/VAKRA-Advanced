import hashlib
import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split


SOURCE_PATH = Path("results/gold_tools.json")
OUTPUT_PATH = Path("configs/internal_splits.json")

SEED = 42
TEST_SIZE = 0.15
DEV_SIZE = 0.15


def load_valid_records():
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(
            f"Gold data not found: {SOURCE_PATH}"
        )

    raw_bytes = SOURCE_PATH.read_bytes()
    records = json.loads(raw_bytes.decode("utf-8"))

    if not isinstance(records, list):
        raise ValueError("gold_tools.json must contain a JSON list.")

    eligible = []

    for row in records:
        if not isinstance(row, dict):
            continue

        uuid = row.get("uuid")
        query = row.get("query")
        gold_tools = row.get("gold_tools")

        if (
            isinstance(uuid, str)
            and uuid.strip()
            and isinstance(query, str)
            and query.strip()
            and isinstance(gold_tools, list)
            and any(
                isinstance(tool, str) and tool.strip()
                for tool in gold_tools
            )
        ):
            eligible.append(row)

    uuids = [row["uuid"] for row in eligible]

    if len(uuids) != len(set(uuids)):
        raise ValueError(
            "Duplicate UUIDs found in eligible gold records. "
            "Resolve duplicates before creating splits."
        )

    return eligible, len(records), hashlib.sha256(raw_bytes).hexdigest()


def capability_counts(rows):
    return dict(sorted(Counter(
        row.get("capability", "unknown") for row in rows
    ).items()))


def main():
    rows, source_count, source_hash = load_valid_records()

    if len(rows) < 10:
        raise ValueError("Not enough eligible records to create splits.")

    capabilities = [row["capability"] for row in rows]

    # First reserve 15% for the internal test set.
    train_dev, internal_test = train_test_split(
        rows,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=capabilities,
    )

    # Then reserve 15% of the original data for development.
    relative_dev_size = DEV_SIZE / (1.0 - TEST_SIZE)

    train_capabilities = [
        row["capability"] for row in train_dev
    ]

    train, dev = train_test_split(
        train_dev,
        test_size=relative_dev_size,
        random_state=SEED + 1,
        stratify=train_capabilities,
    )

    splits = {
        "train": train,
        "dev": dev,
        "internal_test": internal_test,
    }

    # Verify no UUID appears in more than one split.
    split_uuids = {
        name: [row["uuid"] for row in split_rows]
        for name, split_rows in splits.items()
    }

    all_uuids = [
        uuid
        for uuid_list in split_uuids.values()
        for uuid in uuid_list
    ]

    if len(all_uuids) != len(set(all_uuids)):
        raise RuntimeError("UUID overlap detected between splits.")

    manifest = {
        "description": (
            "Internal random split of records extracted from the "
            "VAKRA training data. internal_test is NOT the official "
            "VAKRA test set."
        ),
        "source_file": str(SOURCE_PATH),
        "source_sha256": source_hash,
        "seed": SEED,
        "split_ratios": {
            "train": 0.70,
            "dev": 0.15,
            "internal_test": 0.15,
        },
        "stratified_by": ["capability"],
        "source_records": source_count,
        "eligible_records": len(rows),
        "excluded_records": source_count - len(rows),
        "splits": {
            name: uuids
            for name, uuids in split_uuids.items()
        },
        "counts": {
            name: {
                "total": len(split_rows),
                "by_capability": capability_counts(split_rows),
            }
            for name, split_rows in splits.items()
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("Internal splits created successfully.")
    print(f"Source records: {source_count}")
    print(f"Eligible records: {len(rows)}")
    print(f"Excluded records: {source_count - len(rows)}")
    print(f"Seed: {SEED}")
    print()

    for name, info in manifest["counts"].items():
        print(
            f"{name}: {info['total']} records | "
            f"{info['by_capability']}"
        )

    print()
    print(f"Saved manifest: {OUTPUT_PATH}")
    print("Official VAKRA test data was not used.")


if __name__ == "__main__":
    main()
