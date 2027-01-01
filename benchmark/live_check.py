"""Rehearse the live check: 4 short burst requests, then 4 steady streams and 2 long prompts."""
import argparse
import json

from common import ROOT, check_environment, load_context, load_workloads, solo_oracle
from hidden_suite import WARM
from judge import metrics, replay
from submission import make_engine


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="/content/public-inputs.json")
    p.add_argument("--kit", default="/content/drafts-on-two-clocks")
    a = p.parse_args()
    check_environment()
    w = load_workloads(a.input, a.kit)
    context = load_context()
    burst = [r for r in w["burst"] if len(r["prompt_ids"]) <= 128][:4]
    pressure = [r for r in w["pressure"] if r["steady"]] + [r for r in w["pressure"] if not r["steady"]][:2]
    record = {}
    for name, reqs in (("mini-burst", burst), ("mini-pressure", pressure)):
        replay(make_engine(context, "optimized"), WARM)
        engine = make_engine(context, "optimized")
        trial = replay(engine, reqs)
        m = metrics(trial, reqs, solo_oracle(context, reqs))
        print(f"\n{name}: exact={m['exact']:.3f} p95 TTFT={m['ttft']:.0f} ms makespan={m['makespan']:.0f} ms"
              + (f" p95 worst gap={m['gap']:.0f} ms" if "gap" in m else ""))
        print("counters:", dict(engine.stats))
        for r in reqs:
            c = trial["commit_ms"][r["request_id"]]
            print(f"  {r['request_id']:4} arrived {trial['scheduled_arrival_ms'][r['request_id']]:7.1f}  "
                  f"first {c[0]:7.1f}  last {c[-1]:7.1f}  "
                  f"worst gap {max((b - a for a, b in zip(c, c[1:])), default=0):6.1f} ms")
        record[name] = {"metrics": m, "counters": dict(engine.stats), **trial}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "live_check.json").write_text(json.dumps(record))


if __name__ == "__main__":
    main()
