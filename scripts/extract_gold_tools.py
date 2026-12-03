import json
import re
import sqlite3
import time
from pathlib import Path

import ijson
import requests
from requests.exceptions import RequestException

REPO_ID = "ibm-research/VAKRA"
BASE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"

CONFIG_PATH = Path("configs/dev_subset.json")
CACHE_DIR = Path("results/extraction_cache")
CHECKPOINT_DIR = CACHE_DIR / "checkpoints"
WORK_DIR = CACHE_DIR / "work"
OUTPUT_PATH = Path("results/gold_tools.json")

CAPABILITIES = [
    "capability_2_dashboard_apis",
    "capability_3_multihop_reasoning",
]

CHUNK_SIZE = 1024 * 1024
MAX_RETRIES = 8


def safe_name(value):
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", value)


def download_file(session, url, destination):
    """Download to disk, resuming an interrupted download when possible."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, MAX_RETRIES + 1):
        existing = destination.stat().st_size if destination.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing else {}

        try:
            with session.get(
                url, headers=headers, stream=True, timeout=(30, 180)
            ) as response:
                if response.status_code == 416:
                    destination.unlink(missing_ok=True)
                    continue

                response.raise_for_status()

                if response.status_code == 206:
                    content_range = response.headers.get("Content-Range", "")
                    match = re.search(r"bytes \d+-\d+/(\d+)", content_range)
                    expected = int(match.group(1)) if match else None
                    mode = "ab"
                else:
                    length = response.headers.get("Content-Length")
                    expected = int(length) if length else None
                    mode = "wb"

                with destination.open(mode) as output:
                    for chunk in response.iter_content(CHUNK_SIZE):
                        if chunk:
                            output.write(chunk)

            actual = destination.stat().st_size
            if expected is None or actual == expected:
                print(f"    Download ready: {destination.name}", flush=True)
                return

            print(
                f"    Download incomplete: {actual:,}/{expected:,} bytes",
                flush=True,
            )

            if actual > expected:
                destination.unlink(missing_ok=True)

        except RequestException as error:
            print(f"    Download attempt {attempt} failed: {error}", flush=True)

        if attempt < MAX_RETRIES:
            time.sleep(min(attempt * 3, 20))

    raise RuntimeError(f"Download failed: {url}")


def get_domain_file(session, capability, folder, domain):
    path = CACHE_DIR / capability / folder / f"{domain}.json"

    if path.exists() and path.stat().st_size > 0:
        print(f"    Using cached {folder}: {domain}.json", flush=True)
        return path

    url = f"{BASE_URL}/train/{capability}/{folder}/{domain}.json"
    download_file(session, url, path)
    return path


def get_query(item):
    turns = (item.get("dialogue") or {}).get("turns") or []
    queries = [
        turn.get("query", "")
        for turn in turns
        if isinstance(turn, dict) and turn.get("query")
    ]
    return " | ".join(queries)


def get_gold_tools(row):
    tools = []

    for step in row.get("output") or []:
        if not isinstance(step, dict):
            continue

        sequence = step.get("sequence") or {}
        for call in sequence.get("tool_call") or []:
            if not isinstance(call, dict):
                continue

            name = call.get("name")
            if name and name not in tools:
                tools.append(name)

    return tools


def extract_domain(session, capability, domain):
    checkpoint = (
        CHECKPOINT_DIR / capability / f"{domain}.jsonl"
    )

    if checkpoint.exists():
        with checkpoint.open("r", encoding="utf-8") as file:
            count = sum(1 for _ in file)
        print(f"  {domain}: checkpoint found ({count} records)", flush=True)
        return count

    print(f"\n  Starting domain: {domain}", flush=True)

    input_path = get_domain_file(session, capability, "input", domain)
    output_path = get_domain_file(session, capability, "output", domain)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    db_path = WORK_DIR / f"{safe_name(capability)}_{safe_name(domain)}.sqlite"
    db_path.unlink(missing_ok=True)

    connection = sqlite3.connect(db_path)

    try:
        connection.execute("""
            CREATE TABLE tasks (
                uuid TEXT PRIMARY KEY,
                domain TEXT,
                query TEXT,
                gold_tools TEXT DEFAULT '[]'
            )
        """)

        print("    Reading input records...", flush=True)
        input_count = 0

        with input_path.open("rb") as file:
            for item in ijson.items(file, "item"):
                if not isinstance(item, dict):
                    continue

                uuid = item.get("uuid")
                if not uuid:
                    continue

                connection.execute(
                    """INSERT OR REPLACE INTO tasks
                    (uuid, domain, query, gold_tools)
                    VALUES (?, ?, ?, '[]')""",
                    (uuid, item.get("domain", domain), get_query(item)),
                )
                input_count += 1

                if input_count % 5000 == 0:
                    connection.commit()
                    print(f"      Inputs read: {input_count:,}", flush=True)

        connection.commit()
        print(f"    Input records complete: {input_count:,}", flush=True)

        print("    Streaming output records...", flush=True)
        output_count = 0
        matched_count = 0

        with output_path.open("rb") as file:
            for row in ijson.items(file, "item"):
                if not isinstance(row, dict):
                    continue

                output_count += 1
                uuid = row.get("uuid")

                if uuid:
                    cursor = connection.execute(
                        """UPDATE tasks SET gold_tools = ?
                        WHERE uuid = ?""",
                        (json.dumps(get_gold_tools(row)), uuid),
                    )
                    if cursor.rowcount > 0:
                        matched_count += 1

                if output_count % 1000 == 0:
                    connection.commit()
                    print(
                        f"      Outputs read: {output_count:,} "
                        f"| matched: {matched_count:,}",
                        flush=True,
                    )

        connection.commit()

        # Write this domain's checkpoint one task at a time.
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_suffix(".tmp")
        record_count = 0

        with temporary.open("w", encoding="utf-8") as out:
            cursor = connection.execute("""
                SELECT uuid, domain, query, gold_tools
                FROM tasks ORDER BY uuid
            """)

            for uuid, domain_name, query, tools_json in cursor:
                record = {
                    "uuid": uuid,
                    "capability": capability,
                    "domain": domain_name,
                    "query": query,
                    "gold_tools": json.loads(tools_json),
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                record_count += 1

        temporary.replace(checkpoint)

        print(
            f"  {domain}: {record_count:,} tasks | "
            f"{matched_count:,} matched output records",
            flush=True,
        )
        return record_count

    finally:
        connection.close()
        db_path.unlink(missing_ok=True)


def main():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(CONFIG_PATH)

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    total = 0

    with requests.Session() as session:
        session.headers.update({
            "User-Agent": "VAKRA-Advanced-Gold-Tool-Extractor/1.0"
        })

        for capability in CAPABILITIES:
            domains = config.get(capability, {})
            print(f"\nProcessing {capability}", flush=True)
            print(f"Domains: {len(domains)}", flush=True)

            capability_total = 0

            for domain in sorted(domains):
                capability_total += extract_domain(
                    session, capability, domain
                )

            print(
                f"{capability}: {capability_total:,} tasks",
                flush=True,
            )
            total += capability_total

    # Assemble the final JSON array from the small per-domain JSONL files.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = OUTPUT_PATH.with_suffix(".tmp")

    with temporary_output.open("w", encoding="utf-8") as out:
        out.write("[\n")
        first = True

        for capability in CAPABILITIES:
            for domain in sorted(config.get(capability, {})):
                checkpoint = (
                    CHECKPOINT_DIR / capability / f"{domain}.jsonl"
                )

                if not checkpoint.exists():
                    raise RuntimeError(f"Missing checkpoint: {checkpoint}")

                with checkpoint.open("r", encoding="utf-8") as source:
                    for line in source:
                        if not first:
                            out.write(",\n")
                        out.write(line.rstrip("\n"))
                        first = False

        out.write("\n]\n")

    temporary_output.replace(OUTPUT_PATH)

    print("\n================================", flush=True)
    print("Extraction completed!", flush=True)
    print(f"Total records: {total:,}", flush=True)
    print(f"Output: {OUTPUT_PATH}", flush=True)
    print("================================", flush=True)


if __name__ == "__main__":
    main()
