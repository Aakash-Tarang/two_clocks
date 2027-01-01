"""Metrics, guard checks and practice-equivalent points from all_experiments.json."""
import json
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent


def p95(values):
    values = sorted(values)
    return values[math.ceil(0.95 * len(values)) - 1]


def metrics(trial, oracle, steady):
    commits, scheduled = trial["commit_ms"], trial["scheduled_arrival_ms"]
    row = {
        "ttft": p95([commits[r][0] - scheduled[r] for r in commits]),
        "makespan": max(c[-1] for c in commits.values()) - min(scheduled.values()),
        "exact": sum(trial["token_ids"][r] == oracle[r] for r in oracle) / len(oracle),
        "mib": trial["peak_allocated_mib"],
    }
    if steady:
        row["gap"] = p95([max(b - a for a, b in zip(commits[r], commits[r][1:])) for r in steady])
    return row


def summarize(data):
    rows = []
    for idea, exp in data["experiments"].items():
        for name, slot in exp.items():
            steady = data["steady_request_ids"] if name == "pressure" else []
            med, low = {}, {}
            for variant, content in slot.items():
                per = [metrics(t, data["oracle"][name], steady) for t in content["trials"]]
                med[variant] = {k: statistics.median(m[k] for m in per) for k in per[0]}
                low[variant] = min(m["exact"] for m in per)
            base = med["baseline"]
            for variant, m in med.items():
                key = "gap" if steady else "ttft"
                eligible = low[variant] == 1 and m["makespan"] <= 1.25 * base["makespan"]
                if steady:
                    eligible = eligible and m["ttft"] <= 1.25 * base["ttft"]
                counters = slot[variant]["counters"][0]
                rows.append({
                    "idea": idea, "workload": name, "variant": variant,
                    "p95_ttft_ms": round(m["ttft"]), "p95_gap_ms": round(m.get("gap", float("nan")), 1),
                    "makespan_ms": round(m["makespan"]), "exact_min": low[variant],
                    "speedup": round(base[key] / m[key], 2), "eligible": eligible,
                    "points_of_20": round(20 * min(1, base[key] / (2 * m[key])), 2) if eligible else 0.0,
                    "peak_MiB": round(m["mib"]),
                    "batch_forwards": counters.get("batch_decode_forwards", 0),
                    "fallbacks": counters.get("margin_fallbacks", 0),
                })
    return pd.DataFrame(rows)


def main():
    data = json.loads((ROOT / "results" / "all_experiments.json").read_text())
    table = summarize(data)
    table.to_csv(ROOT / "results" / "summary.csv", index=False)
    print(table.to_string(index=False))
    for name, column, title in [("burst", "p95_ttft_ms", "Burst p95 TTFT (ms)"),
                                ("pressure", "p95_gap_ms", "Pressure p95 worst gap (ms)")]:
        pivot = table[table.workload == name].pivot(index="idea", columns="variant", values=column)
        ax = pivot.plot.bar(figsize=(10, 4.5), title=title, rot=20)
        ax.figure.tight_layout()
        ax.figure.savefig(ROOT / "results" / f"{name}.png", dpi=150)
        plt.close(ax.figure)


if __name__ == "__main__":
    main()
