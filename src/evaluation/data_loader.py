import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_json(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_tools(path=None):
    if path is None:
        path = PROJECT_ROOT / "configs/tools_catalog.json"

    tools = load_json(path)

    if not isinstance(tools, list) or not tools:
        raise ValueError("Tool catalogue must be a non-empty JSON list.")

    for index, tool in enumerate(tools):
        if not isinstance(tool, dict) or not tool.get("name"):
            raise ValueError(
                f"Invalid tool record at catalogue position {index}."
            )

    return tools


def load_split_rows(
    split="dev",
    gold_path=None,
    manifest_path=None,
):
    if split not in {"train", "dev", "internal_test"}:
        raise ValueError(
            "split must be train, dev, or internal_test."
        )

    if gold_path is None:
        gold_path = PROJECT_ROOT / "results/gold_tools.json"

    if manifest_path is None:
        manifest_path = PROJECT_ROOT / "configs/internal_splits.json"

    gold_path = Path(gold_path)
    manifest_path = Path(manifest_path)

    raw_bytes = gold_path.read_bytes()
    actual_hash = hashlib.sha256(raw_bytes).hexdigest()

    manifest = load_json(manifest_path)

    expected_hash = manifest.get("source_sha256")

    if actual_hash != expected_hash:
        raise ValueError(
            "gold_tools.json does not match the source file used "
            "to create internal_splits.json. Do not change the "
            "shared gold data without regenerating and reviewing "
            "the split manifest."
        )

    gold_rows = json.loads(raw_bytes.decode("utf-8"))

    if not isinstance(gold_rows, list):
        raise ValueError("gold_tools.json must contain a JSON list.")

    by_uuid = {}

    for row in gold_rows:
        if not isinstance(row, dict):
            continue

        uuid = row.get("uuid")

        if uuid:
            if uuid in by_uuid:
                raise ValueError(f"Duplicate UUID in gold data: {uuid}")

            by_uuid[uuid] = row

    selected_uuids = manifest.get("splits", {}).get(split)

    if not isinstance(selected_uuids, list):
        raise ValueError(f"Missing split '{split}' in manifest.")

    missing = [
        uuid for uuid in selected_uuids
        if uuid not in by_uuid
    ]

    if missing:
        raise ValueError(
            f"{len(missing)} UUIDs from the split are missing "
            "from gold_tools.json."
        )

    rows = [by_uuid[uuid] for uuid in selected_uuids]

    for row in rows:
        if not row.get("query"):
            raise ValueError(f"Empty query in record {row['uuid']}.")

        gold = row.get("gold_tools")

        if not isinstance(gold, list) or not gold:
            raise ValueError(
                f"Missing gold tools in record {row['uuid']}."
            )

        if not all(isinstance(name, str) and name.strip() for name in gold):
            raise ValueError(
                f"Invalid gold tool name in record {row['uuid']}."
            )

    print(
        f"Loaded split '{split}': {len(rows)} tasks "
        f"from {len(gold_rows)} source records."
    )

    return rows
