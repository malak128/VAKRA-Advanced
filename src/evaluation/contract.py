"""Interface contract every team shortlister must satisfy.

    fit(tools) -> self-like, tools = exact inventory (list of schema dicts) of ONE pair
    rank(query, top_k) -> ordered list[str] of tool names, no duplicates,
                          all drawn from the supplied inventory, len <= top_k
"""
import inspect


def check_shortlister(factory, tools, queries, top_k=20):
    """Return a list of human-readable contract violations (empty list = pass)."""
    problems = []
    names = {t["name"] for t in tools}
    try:
        model = factory(top_k=top_k)
    except TypeError as exc:
        return [f"constructor must accept top_k=: {exc}"]
    for attr in ("fit", "rank"):
        if not callable(getattr(model, attr, None)):
            problems.append(f"missing method {attr}()")
    if problems:
        return problems
    if "top_k" not in inspect.signature(model.rank).parameters:
        problems.append("rank() must accept a top_k argument")
    model.fit(tools)
    for q in queries:
        out = model.rank(q, top_k=top_k)
        if not isinstance(out, list) or not all(isinstance(n, str) for n in out):
            problems.append(f"rank() must return list[str] (query={q[:40]!r})")
            continue
        if len(out) > top_k:
            problems.append(f"rank() returned {len(out)} > top_k={top_k}")
        if len(set(out)) != len(out):
            problems.append("rank() returned duplicate tool names")
        outside = [n for n in out if n not in names]
        if outside:
            problems.append(f"rank() returned tools outside the inventory: {outside[:3]}")
        if q == queries[0] and model.rank(q, top_k=top_k) != out:
            problems.append("rank() is not deterministic for identical input")
    return problems
