"""Compare the baseline and both submitted variants with the organizers' T4 canary.

    python benchmark/check_canary.py
"""
import json
from pathlib import Path

from common import TARGET_REVISION, EngineCore, check_environment, load_context
from engine_core import BASELINE_CONFIG
from judge import replay
from submission import make_engine


def main():
    canary = json.loads(Path(__file__).with_name("public-oracle.json").read_text())
    env = check_environment()
    for key, ours in (("revision", TARGET_REVISION), ("torch", env["torch"]),
                      ("transformers", env["transformers"])):
        assert canary[key] == ours, f"{key}: canary {canary[key]}, ours {ours}"
    context = load_context()
    request, want = canary["request"], canary["expected_token_ids"]
    engines = {"baseline": EngineCore(context, BASELINE_CONFIG), "optimized": make_engine(context, "optimized"),
               "ablation": make_engine(context, "ablation")}
    ok = True
    for name, engine in engines.items():
        got = replay(engine, [request])["token_ids"][request["request_id"]]
        ok &= got == want
        print(f"{name:10} {'PASS' if got == want else 'FAIL'}  got {got}  expected {want}")
    raise SystemExit(0 if ok else "CANARY MISMATCH")


if __name__ == "__main__":
    main()
