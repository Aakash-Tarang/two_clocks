"""For each guard value: how many requests are wrong, and how did each wrong token arise?"""
import argparse
import json
from dataclasses import replace

from common import (ROOT, EngineCore, check_environment, load_context, load_workloads,
                    run_untimed, stress_requests)
from engine_core import BASELINE_CONFIG
from ideas import IDEAS


def traced(context, config, requests, per_step=None):
    engine = EngineCore(context, config)
    engine.trace = []
    out = run_untimed(engine, requests, per_step)
    return engine, out, {(r, pos): (path, margin) for r, pos, path, margin in engine.trace}


def sweep(context, sets, idea, guards, arrival_patterns=(None, 1, 3)):
    oracle = {}
    for name, requests in sets.items():
        out, notes = {}, {}
        for r in requests:
            _, o, n = traced(context, BASELINE_CONFIG, [r])
            out.update(o)
            notes.update(n)
        oracle[name] = (out, notes)
    report = []
    for guard in guards:
        row = {"guard": guard, "requests": 0, "wrong": 0, "fallbacks": 0, "batched_rows": 0, "details": []}
        for name, requests in sets.items():
            for per_step in arrival_patterns:
                engine, out, notes = traced(context, replace(IDEAS[idea], margin_guard=guard), requests, per_step)
                row["requests"] += len(requests)
                row["fallbacks"] += engine.stats["margin_fallbacks"]
                row["batched_rows"] += engine.stats["batch_decode_rows"]
                expected, expected_notes = oracle[name]
                for rid, want in expected.items():
                    if out[rid] == want:
                        continue
                    pos = next(i for i, (a, b) in enumerate(zip(out[rid], want)) if a != b)
                    path, margin = notes[(rid, pos)]
                    row["wrong"] += 1
                    row["details"].append({"set": name, "per_step": per_step, "request": rid,
                                           "position": pos, "our_path": path, "our_margin": margin,
                                           "oracle_margin": expected_notes[(rid, pos)][1]})
        report.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "details"}))
        for d in row["details"]:
            print("   ", json.dumps(d))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--idea", default="idea_13_nofallback_k1")
    p.add_argument("--seeds", default="7,11")
    p.add_argument("--guards", default="-1")
    p.add_argument("--input", default="/content/public-inputs.json")
    p.add_argument("--kit", default="/content/drafts-on-two-clocks")
    args = p.parse_args()
    check_environment()
    workloads = load_workloads(args.input, args.kit)
    sets = {"burst": workloads["burst"], "pressure": workloads["pressure"],
            **{f"stress_{s}": stress_requests(seed=int(s)) for s in args.seeds.split(",")}}
    report = sweep(load_context(), sets, args.idea, [float(g) for g in args.guards.split(",")])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "diagnose.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
