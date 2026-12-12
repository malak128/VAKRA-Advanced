"""Turn Locust CSV history into graphs + a per-step capacity table.

  python deploy/loadtest/plot_results.py RESULTS_DIR [--slo-ms 1000] [--failure]

Writes into RESULTS_DIR: capacity.png, steps.csv, summary.md (and sources.png for --failure).
Max concurrent users = highest step whose p95 <= SLO and error rate < 1%.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    # Use the real endpoint row: "Aggregated" also includes the zero-time SOURCE markers.
    agg = [r for r in rows if r["Name"] == "/v1/shortlist" and r["Type"] == "POST"]
    src = [r for r in rows if r["Type"] == "SOURCE"]
    return agg, src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--slo-ms", type=float, default=1000)
    ap.add_argument("--failure", action="store_true")
    ap.add_argument("--step-seconds", type=float, default=float(__import__("os").environ.get("STEP_SECONDS", 60)))
    a = ap.parse_args()
    d = Path(a.results_dir)
    agg, src = load(d / "locust_stats_history.csv")
    if not agg:
        raise SystemExit("No /v1/shortlist rows in history.")

    t0 = num(agg[0]["Timestamp"])
    t = [num(r["Timestamp"]) - t0 for r in agg]
    users = [num(r["User Count"]) for r in agg]
    rps = [num(r["Requests/s"]) for r in agg]
    fps = [num(r["Failures/s"]) for r in agg]
    p95 = [num(r["95%"]) for r in agg]
    total = [num(r["Total Request Count"]) for r in agg]
    fails = [num(r["Total Failure Count"]) for r in agg]

    # ---- per-step table (skip the first 15 s of each step while users ramp)
    steps = defaultdict(list)
    for i in range(len(t)):
        steps[int(t[i] // a.step_seconds)].append(i)
    table = []
    for k in sorted(steps):
        idx = steps[k]
        u = max(users[i] for i in idx)
        start, end = idx[0], idx[-1]
        settled = [i for i in idx if t[i] - t[start] >= 15] or idx
        req = total[end] - total[start]
        err = fails[end] - fails[start]
        p95s = sorted(p for p in (p95[i] for i in settled) if p == p)
        step_p95 = p95s[len(p95s) // 2] if p95s else float("nan")
        step_rps = sum(rps[i] for i in settled) / len(settled)
        err_rate = err / req * 100 if req else 0.0
        ok = step_p95 <= a.slo_ms and err_rate < 1.0
        table.append((int(u), round(step_rps, 1), (round(step_p95) if step_p95 == step_p95 else -1), round(err_rate, 2), ok))

    with open(d / "steps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["users", "rps", "p95_ms", "error_pct", f"meets_slo_p95<={int(a.slo_ms)}ms_err<1%"])
        w.writerows(table)
    passing = [r for r in table if r[4]]
    best = max(passing, key=lambda r: r[0]) if passing else None

    # ---- graphs
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    ax[0].plot(t, users, color="#1f77b4"); ax[0].set_ylabel("concurrent users")
    ax[1].plot(t, p95, color="#d62728"); ax[1].axhline(a.slo_ms, ls="--", color="gray", label="SLO")
    ax[1].set_ylabel("p95 latency (ms)"); ax[1].legend()
    err_pct = [f / r * 100 if r > 0 else 0 for f, r in zip(fps, rps)]
    ax[2].plot(t, rps, label="requests/s"); ax[2].plot(t, err_pct, label="errors %", color="#ff7f0e")
    ax[2].set_ylabel("rate"); ax[2].set_xlabel("seconds"); ax[2].legend()
    title = "ToolScout load test" + (f": max {best[0]} users at p95 {best[2]} ms" if best else "")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(d / "capacity.png", dpi=130)

    if a.failure or src:
        series = defaultdict(lambda: ([], []))
        for r in src:
            series[r["Name"]][0].append(num(r["Timestamp"]) - t0)
            series[r["Name"]][1].append(num(r["Requests/s"]))
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        for name, (xs, ys) in sorted(series.items()):
            ax2.plot(xs, ys, label=name)
        for x, lbl in ((60, "model OFF"), (120, "model ON")):
            ax2.axvline(x, ls="--", color="gray"); ax2.text(x + 1, ax2.get_ylim()[1] * 0.9, lbl)
        ax2.set_xlabel("seconds"); ax2.set_ylabel("answers/s by source"); ax2.legend()
        ax2.set_title("Who answered: model vs fallback vs cache")
        fig2.tight_layout(); fig2.savefig(d / "sources.png", dpi=130)

    lines = ["| users | req/s | p95 (ms) | errors % | meets SLO |", "|---:|---:|---:|---:|:---:|"]
    lines += [f"| {u} | {r} | {p} | {e} | {'yes' if ok else 'no'} |" for u, r, p, e, ok in table]
    verdict = (f"**Max concurrent users: {best[0]}** (p95 {best[2]} ms <= {int(a.slo_ms)} ms, "
               f"errors {best[3]}% < 1%, {best[1]} req/s)") if best else "No step met the SLO."
    (d / "summary.md").write_text(verdict + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(verdict); print("\n".join(lines))


if __name__ == "__main__":
    main()
