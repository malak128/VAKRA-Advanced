"""Shared tool-to-text conversion so every lexical method sees identical text.

basic    : name, domain, description, parameter names (original representation)
expanded : basic + HTTP method, API path tokens, parameter types and descriptions
"""
from typing import Any

SCHEMA_MODES = ("basic", "expanded")


def format_tool(tool: dict[str, Any], mode: str = "basic") -> str:
    if mode not in SCHEMA_MODES:
        raise ValueError(f"schema_mode must be one of {SCHEMA_MODES}, got {mode!r}")
    params = tool.get("parameters") or {}
    base = f"{tool.get('name', '')} {tool.get('domain', '')} {tool.get('description', '')} {' '.join(params.keys())}"
    if mode == "basic":
        return base
    path = str(tool.get("path", "")).replace("/", " ")
    parts = [base, str(tool.get("method", "")), path]
    for pname, spec in params.items():
        if isinstance(spec, dict):
            parts.append(f"{pname} {spec.get('type', '')} {spec.get('description', '')}")
    return " ".join(p for p in parts if p)
