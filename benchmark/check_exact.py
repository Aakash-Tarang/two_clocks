"""Run this BEFORE timing. Compares every idea with the solo oracle, full output length."""
import argparse
import json

from common import (ROOT, EngineCore, check_environment, load_context, load_workloads,
                    run_untimed, solo_oracle, stress_requests)
from exact_engine import ExactConfig
from ideas import IDEAS, build


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ideas", default="idea_06_batched_decode")
    p.add_argument("--input", default="/content/public-inputs.json")
    p.add_argument("--kit", default="/content/drafts-on-two-clocks")
    args = p.parse_args()
    check_environment()
    workloads = load_workloads(args.input, args.kit)
    context = load_context()
    sets = {"burst": workloads["burst"], "pressure": workloads["pressure"], "stress": stress_requests()}
    oracle = {name: solo_oracle(context, reqs) for name, reqs in sets.items()}
    report = {}
    for idea in args.ideas.split(","):
        for name, reqs in sets.items():
            for audit in ([False] if isinstance(IDEAS[idea], ExactConfig) or not IDEAS[idea].batch_decode else [False, True]):
                engine = EngineCore(context, IDEAS[idea], audit=True) if audit else build(context, IDEAS[idea])
                out = run_untimed(engine, reqs, per_step=3)
                wrong = {}
                for rid, expected in oracle[name].items():
                    if out[rid] != expected:
                        wrong[rid] = next((i for i, (a, b) in enumerate(zip(out[rid], expected)) if a != b),
                                          min(len(out[rid]), len(expected)))
                key = f"{idea}/{name}/{'audit' if audit else 'normal'}"
                report[key] = {"exact": len(reqs) - len(wrong), "total": len(reqs),
                               "first_wrong_position": wrong, "stats": dict(engine.stats)}
                if audit:
                    report[key]["max_logit_diff_batched_vs_solo"] = engine.audit_max_diff
                print(key, json.dumps(report[key]))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "exactness.json").write_text(json.dumps(report, indent=2))
    bad = [k for k, v in report.items() if v["exact"] != v["total"]]
    print("\nALL EXACT" if not bad else f"\nMISMATCHES in: {bad}")


if __name__ == "__main__":
    main()
