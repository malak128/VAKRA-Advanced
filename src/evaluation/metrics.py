from statistics import mean


def clean_ranked_names(names):
    """Remove invalid and duplicate names while preserving ranking order."""
    if not isinstance(names, (list, tuple)):
        raise TypeError("A shortlister must return a list of tool names.")

    cleaned = []
    seen = set()

    for name in names:
        if not isinstance(name, str) or not name.strip():
            continue

        name = name.strip()

        if name not in seen:
            cleaned.append(name)
            seen.add(name)

    return cleaned


def query_metrics(gold_tools, ranked_tools, k):
    """
    Metrics for one query.

    Precision@k uses k as the denominator. Missing predictions
    count as non-relevant slots.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    gold = set(gold_tools)

    if not gold:
        raise ValueError("Gold tools cannot be empty.")

    top_k = ranked_tools[:k]
    retrieved = set(top_k)
    relevant = gold.intersection(retrieved)

    precision = len(relevant) / k
    recall = len(relevant) / len(gold)
    all_gold = 1.0 if gold.issubset(retrieved) else 0.0

    reciprocal_rank = 0.0

    for rank, tool_name in enumerate(top_k, start=1):
        if tool_name in gold:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "all_gold": all_gold,
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
    }


def aggregate_metrics(rows, predictions, ks):
    """
    Macro-average metrics across queries.

    predictions maps each task UUID to its ranked tool-name list.
    """
    if not rows:
        raise ValueError("Cannot evaluate an empty dataset.")

    results = {}

    for k in ks:
        query_results = []

        for row in rows:
            uuid = row["uuid"]
            gold = row["gold_tools"]
            ranked = predictions[uuid]

            query_results.append(
                query_metrics(gold, ranked, k)
            )

        results[str(k)] = {
            "num_tasks": len(query_results),
            "all_gold": mean(x["all_gold"] for x in query_results),
            "all_gold_hits": int(
                sum(x["all_gold"] for x in query_results)
            ),
            "precision": mean(x["precision"] for x in query_results),
            "recall": mean(x["recall"] for x in query_results),
            "mrr": mean(x["mrr"] for x in query_results),
        }

    return results
