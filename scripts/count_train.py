import json
from pathlib import Path


def main() -> None:
    train_dir = Path.home() / "projects/vakra/data/train"
    capabilities = ["capability_2_dashboard_apis", "capability_3_multihop_reasoning"]
    total = 0

    for cap in capabilities:
        input_dir = train_dir / cap / "input"
        if not input_dir.exists():
            continue
        files = sorted(input_dir.glob("*.json"))
        cap_count = 0
        for f in files:
            items = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(items, list):
                cap_count += len(items)
        total += cap_count
        print(f"{cap}: {len(files)} domains, {cap_count} tasks")

    print(f"Total tasks: {total}")


if __name__ == "__main__":
    main()
