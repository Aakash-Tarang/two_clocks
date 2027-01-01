"""Timed replays. Baseline, ablation and optimized are interleaved to cancel drift."""
from __future__ import annotations

import argparse
import json

import torch

from common import ROOT, check_environment, load_context, load_workloads, solo_oracle
from ideas import IDEAS, build, config_for
from judge import replay
from submission import DEFAULT_EXPERIMENT

VARIANTS = ("baseline", "ablation", "optimized")


def timed_replay(context, config, requests):
    """One timed replay. Returns (trial record in the brief's shape, engine counters)."""
    warm = [{"request_id": f"w{i}", "arrival_ms": 0.0, "prompt_ids": [t] * n, "output_tokens": 3}
            for i, (t, n) in enumerate([(17, 32), (21, 160)])]
    replay(build(context, config), warm)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    engine = build(context, config)
    trial = replay(engine, requests, vocab=151936)
    torch.cuda.synchronize()
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, **trial}, dict(engine.stats)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ideas", default=DEFAULT_EXPERIMENT, help="comma-separated idea IDs")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--input", default="/content/public-inputs.json")
    p.add_argument("--kit", default="/content/drafts-on-two-clocks")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    ideas = args.ideas.split(",")
    unknown = [i for i in ideas if i not in IDEAS]
    if unknown or args.trials < 1:
        raise SystemExit(f"bad arguments; unknown ideas: {unknown}")

    env = check_environment()
    workloads = load_workloads(args.input, args.kit)
    context = load_context()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    path = out / "all_experiments.json"
    data = {"environment": env, "steady_request_ids":
            [r["request_id"] for r in workloads["pressure"] if r.get("steady")],
            "oracle": {}, "experiments": {}}
    if args.resume and path.is_file():
        previous = json.loads(path.read_text())
        if previous["environment"] != env:
            raise SystemExit("environment changed; start without --resume")
        data = previous
    for name in ("burst", "pressure"):
        if name not in data["oracle"]:
            data["oracle"][name] = solo_oracle(context, workloads[name])
            save(path, data)

    for idea in ideas:
        exp = data["experiments"].setdefault(idea, {})
        for name in ("burst", "pressure"):
            slot = exp.setdefault(name, {v: {"trials": [], "counters": []} for v in VARIANTS})
            for t in range(args.trials):
                for variant in VARIANTS:
                    if len(slot[variant]["trials"]) > t:
                        continue
                    print(f"{idea} {name} trial {t + 1} {variant}", flush=True)
                    trial, counters = timed_replay(context, config_for(idea, variant), workloads[name])
                    slot[variant]["trials"].append(trial)
                    slot[variant]["counters"].append(counters)
                    save(path, data)

    if DEFAULT_EXPERIMENT in data["experiments"]:
        exp = data["experiments"][DEFAULT_EXPERIMENT]
        practice = {"environment": env, "workloads": {
            name: {v: {"trials": exp[name][v]["trials"]} for v in VARIANTS} for name in exp}}
        (out / "practice.json").write_text(json.dumps(practice, indent=2))
        print("wrote results/practice.json for", DEFAULT_EXPERIMENT)


if __name__ == "__main__":
    main()
