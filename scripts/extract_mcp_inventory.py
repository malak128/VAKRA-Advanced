"""Build a capability-domain tool inventory using real MCP session.list_tools() calls.

Starts IBM's own REST server and MCP wrapper from a local checkout of IBM/vakra.
No Docker and no database files are needed: the REST modules tolerate missing
databases, and listing tools only reads endpoint declarations. Tool *execution*
would still need the databases.

Usage (repo root, with requirements-mcp.txt installed in its own venv):
    python -m scripts.extract_mcp_inventory --runtime-root ~/projects/vakra
"""
import argparse
import asyncio
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_rest(runtime_root, port):
    rest_dir = runtime_root / "environment/m3/rest"
    env = dict(os.environ, PYTHONPATH=f"{runtime_root}:{rest_dir}")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--port", str(port), "--log-level", "warning"],
        cwd=rest_dir, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/openapi.json", timeout=2)
            return proc
        except Exception:
            if proc.poll() is not None:
                raise RuntimeError("REST server exited during start-up.")
            time.sleep(1)
    proc.kill()
    raise RuntimeError("REST server did not become ready in 120 s.")


async def list_tools(runtime_root, port, domain):
    env = dict(os.environ, FASTAPI_BASE_URL=f"http://127.0.0.1:{port}",
               MCP_DOMAIN=domain, PYTHONPATH=str(runtime_root))
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(runtime_root / "environment/m3/rest/mcp_server.py")],
        env=env, cwd=str(runtime_root),
    )
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            result = await session.list_tools()
            return [t.name for t in result.tools]


async def main_async(args):
    runtime_root = Path(args.runtime_root).expanduser().resolve()
    gold = json.loads((ROOT / "results/gold_tools.json").read_text(encoding="utf-8"))
    pairs = sorted({(r["capability"], r["domain"]) for r in gold})
    port = free_port()
    proc = start_rest(runtime_root, port)
    inventory, cache = {}, {}
    try:
        for i, (cap, dom) in enumerate(pairs, 1):
            # Capabilities 2 and 3 both reach the same M3 REST wrapper keyed by MCP_DOMAIN,
            # but each pair is still listed through its own MCP session.
            names = await list_tools(runtime_root, port, dom)
            if not names:
                raise RuntimeError(f"Empty tool list for ({cap}, {dom}).")
            if len(set(names)) != len(names):
                raise RuntimeError(f"Duplicate tool names for ({cap}, {dom}).")
            inventory.setdefault(cap, {})[dom] = sorted(names)
            print(f"[{i}/{len(pairs)}] {cap}::{dom}: {len(names)} tools", flush=True)
    finally:
        proc.terminate()
    commit = subprocess.run(["git", "-C", str(runtime_root), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = {
        "schema_version": 1,
        "source": "MCP session.list_tools() via IBM/vakra environment/m3/rest/mcp_server.py",
        "verified": True,
        "runtime_commit": commit,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pairs": inventory,
    }
    Path(args.output).write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    print(f"Saved {len(pairs)} pair inventories to {args.output}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runtime-root", required=True, help="Path to a local IBM/vakra checkout")
    p.add_argument("--output", default=str(ROOT / "configs/mcp_inventory.json"))
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
