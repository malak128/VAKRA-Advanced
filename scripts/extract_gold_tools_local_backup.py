import json
from pathlib import Path


def extract_gold_for_capability(train_dir: Path, capability: str) -> list[dict]:
    in_dir = train_dir / capability / "input"
    out_dir = train_dir / capability / "output"
    records = []

    if not in_dir.exists() or not out_dir.exists():
        return records

    for in_file in sorted(in_dir.glob("*.json")):
        out_file = out_dir / in_file.name
        if not out_file.exists():
            continue

        inputs = json.loads(in_file.read_text(encoding="utf-8"))
        outputs = json.loads(out_file.read_text(encoding="utf-8"))
        out_by_uuid = {row.get("uuid"): row for row in outputs if isinstance(row, dict)}

        for item in inputs:
            if not isinstance(item, dict):
                continue
            uuid = item.get("uuid")
            domain = item.get("domain", in_file.stem)
            turns = item.get("dialogue", {}).get("turns", [])
            queries = [t.get("query", "") for t in turns if isinstance(t, dict) and t.get("query")]
            query_text = " | ".join(queries)

            gold_tools = []
            out_row = out_by_uuid.get(uuid, {})
            for step in out_row.get("output", []):
                seq = step.get("sequence", {}) if isinstance(step, dict) else {}
                for call in seq.get("tool_call", []):
                    name = call.get("name") if isinstance(call, dict) else None
                    if name and name not in gold_tools:
                        gold_tools.append(name)

            records.append({
                "uuid": uuid,
                "capability": capability,
                "domain": domain,
                "query": query_text,
                "gold_tools": gold_tools,
            })

    return records


def main() -> None:
    train_dir = Path.home() / "projects/vakra/data/train"
    all_records = []
    for cap in ["capability_2_dashboard_apis", "capability_3_multihop_reasoning"]:
        recs = extract_gold_for_capability(train_dir, cap)
        print(f"{cap}: extracted {len(recs)} task records")
        all_records.extend(recs)

    out_path = Path("results/gold_tools.json")
    out_path.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_records)} records to {out_path}")


if __name__ == "__main__":
    main()
