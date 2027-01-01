"""Practice judging on traces drawn from the full official envelope (natural-text prompts).

    python benchmark/hidden_suite.py --ideas idea_13_nofallback_k1,idea_20_exact      # score /70
    python benchmark/hidden_suite.py --ideas ... --exact-requests 300                 # flip rate only
"""
import argparse
import gc
import json
import math
import traceback

import torch

from common import (ROOT, check_environment, load_context, natural_corpus, run_untimed, solo_oracle)
from ideas import IDEAS, build, config_for
from judge import metrics, replay, score_trace, subtotal
from traces import edge_traces, make_trace

WARM = [{"request_id": f"w{i}", "arrival_ms": 0, "prompt_ids": [t] * n, "output_tokens": 3}
        for i, (t, n) in enumerate([(17, 32), (21, 160)])]


def run(context, config, requests):
    replay(build(context, config), WARM)
    gc.collect()
    torch.cuda.synchronize()
    return replay(build(context, config), requests, vocab=151936)


def wilson(k, n, z=1.96):
    mid, half = (k + z * z / 2) / (n + z * z), z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return max(0.0, mid - half), mid + half


def exact_sweep(context, ideas, corpus, target):
    """Distinct requests per idea with at least one wrong token."""
    traces = [(f"edge/{k}", v) for k, v in edge_traces().items() if k != "worst_case"]
    seed = 9000
    while sum(len(t) for _, t in traces) < target:
        family = ("burst", "pressure")[seed % 2]
        traces.append((f"{family}/{seed}", make_trace(family, seed, corpus=corpus)))
        seed += 1
    wrong = {i: [] for i in ideas}
    total = 0
    for name, requests in traces:
        oracle = solo_oracle(context, requests)
        total += len(requests)
        for idea in ideas:
            out = run_untimed(build(context, IDEAS[idea]), requests, per_step=3)
            for rid, want in oracle.items():
                if out[rid] != want:
                    pos = next((i for i, (a, b) in enumerate(zip(out[rid], want)) if a != b), -1)
                    wrong[idea].append([name, rid, pos])
        print(name, f"{total} requests", {i: len(w) for i, w in wrong.items()}, flush=True)
    result = {}
    for idea, w in wrong.items():
        low, high = wilson(len(w), total)
        result[idea] = {"wrong": len(w), "requests": total, "rate_95ci": [round(low, 4), round(high, 4)],
                        "chance_a_14_request_trace_is_spoiled": round(1 - (1 - len(w) / total) ** 14, 3),
                        "details": w}
        print(idea, json.dumps({k: v for k, v in result[idea].items() if k != "details"}))
    return result


def judge_suite(context, ideas, corpus, suite, runs):
    table, points = [], {i: {"burst": [], "pressure": []} for i in ideas}
    for family in ("burst", "pressure"):
        for k in range(4):
            requests = make_trace(family, f"suite{suite}-{k}", corpus=corpus)
            oracle = solo_oracle(context, requests)
            got = {name: [] for name in ["baseline", *ideas]}
            for _ in range(runs):  # interleaved, so drift hits every variant
                for name in got:
                    config = config_for(name, "baseline" if name == "baseline" else "optimized")
                    try:
                        got[name].append(metrics(run(context, config, requests), requests, oracle))
                    except Exception:
                        traceback.print_exc()
                        got[name].append(None)
            if any(m is None or m["exact"] < 1 for m in got["baseline"]):
                raise SystemExit("the baseline is not exact or crashed; fix that first")
            for idea in ideas:
                s = score_trace(got["baseline"], got[idea])
                points[idea][family].append(s)
                table.append({"trace": f"{family}{k}", "requests": len(requests), "idea": idea,
                              **s, "runs": got[idea], "baseline_runs": got["baseline"]})
                print(f"{family}{k} n={len(requests):2} {idea:24} {s['speedup']:.2f}x "
                      f"exact={s['exact']:.3f} latency={s['latency']:.1f} {s['why']}", flush=True)
    totals = {i: round(subtotal(p["burst"], p["pressure"]), 2) for i, p in points.items()}
    print("practice subtotal /70:", totals)
    return {"totals": totals, "table": table}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ideas", default="idea_13_nofallback_k1,idea_20_exact")
    p.add_argument("--suite", type=int, default=1, help="different numbers give different traces")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--exact-requests", type=int, default=0)
    a = p.parse_args()
    env = check_environment()
    context = load_context()
    corpus, ideas = natural_corpus(context.tokenizer), a.ideas.split(",")
    if a.exact_requests:
        name, data = "exact_sweep.json", exact_sweep(context, ideas, corpus, a.exact_requests)
    else:
        name, data = f"suite_{a.suite}.json", judge_suite(context, ideas, corpus, a.suite, a.runs)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / name).write_text(json.dumps({"environment": env, "result": data}, indent=1))


if __name__ == "__main__":
    main()
