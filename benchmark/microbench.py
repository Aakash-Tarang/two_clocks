"""How expensive is one forward? This decides whether batching pays off."""
import json
import statistics
import time

import torch

from common import ROOT, check_environment, load_context
from engine_core import BASELINE_CONFIG, EngineCore, RequestState


def timed(fn, repeats=15):
    values = []
    for i in range(repeats + 3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= 3:
            values.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(values), 2)


def main():
    check_environment()
    context = load_context()
    engine = EngineCore(context, BASELINE_CONFIG)
    base = RequestState("m", [100] * 384, 64, 1)
    _, base.cache = engine._solo(base, base.prompt_ids, 0)
    result = {"prefill_ms": {}, "decode_ms": {}}
    for size in (32, 64, 128, 256):
        result["prefill_ms"][size] = timed(lambda: engine._solo(RequestState("p", [], 1, 1), [100] * size, 0))
    result["decode_ms"]["1 solo"] = timed(lambda: engine._solo(base, [100], 384))
    for batch in (2, 4, 8):
        def one():
            layers, lengths, longest = engine._assemble([base] * batch)
            ids = torch.full((batch, 1), 100, device="cuda")
            pos = torch.full((batch, 1), longest, device="cuda")
            mask = torch.ones((batch, longest + 1), dtype=torch.long, device="cuda")
            engine._forward(ids, pos, layers, mask)
        result["decode_ms"][f"{batch} batched (incl. KV assembly)"] = timed(one)
    print(json.dumps(result, indent=2))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "microbench.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
