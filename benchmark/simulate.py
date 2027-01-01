"""Virtual-time replays over hundreds of envelope traces. No GPU needed.

Runs the real scheduler code of either engine with forwards replaced by a cost model, so it
answers scheduling questions and shows how the score generalises beyond the public pair.
It cannot say anything about exactness. `--check` compares it with measured T4 numbers.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import torch

from engine_core import EngineCore
from exact_engine import ExactConfig, ExactEngine
from ideas import IDEAS, config_for
from judge import metrics, replay, score_trace
from traces import make_trace

HF = {"decode": 40.5, "chunk": 38.0, "batch": 44.0}   # ms, fitted to the 29 Dec T4 session
LEAN = {"decode": 18.0, "chunk": 26.0, "extra_row": 2.0, "launch": 4.0}  # GUESS until probe.py runs


class VirtualClock:
    def __init__(self):
        self.t = 0.0       # host time
        self.gpu = 0.0     # when the GPU queue drains

    def now(self):
        return self.t

    def sleep_until(self, ms):
        self.t = max(self.t, ms)

    def launch(self, gpu_ms, host_ms):
        self.t += host_ms
        self.gpu = max(self.gpu, self.t - host_ms) + gpu_ms
        return self.gpu


class SimCore(EngineCore):
    """The Transformers-based engine; every forward ends with a host read."""
    def __init__(self, config, clock, cost):
        ctx = SimpleNamespace(target=None, device="cpu", max_active=8)
        super().__init__(ctx, config)
        self.clock, self.cost = clock, cost
        self.logits = torch.tensor([[0.0, 1.0]])

    def _solo(self, req, tokens, start):
        self.clock.t += self.cost["decode" if req.generated else "chunk"]
        n = start + len(tokens)
        return self.logits, [(SimpleNamespace(shape=(1, 1, n, 1)),) * 2]

    def _decode_batch(self, reqs, emit):
        self.clock.t += self.cost["batch"]
        for r in reqs:
            r.cache = [(SimpleNamespace(shape=(1, 1, r.cache_len + 1, 1)),) * 2]
            self._commit(r, 1, emit)


class SimRunner:
    n_layers, cuda, device = 28, False, "cpu"

    def __init__(self, clock, cost):
        self.clock, self.cost = clock, cost

    def new_kv(self, length):
        return torch.empty(1, 1, 1, 1, length, 1), None

    def advance(self, f, layers=None):
        stop = 28 if layers is None or f.n == 1 else min(28, f.layer + layers)
        c = self.cost
        full = c["decode"] + (c["chunk"] - c["decode"]) * f.n / 128
        part = (stop - f.layer) / 28
        self.clock.launch(full * part, c["launch"] * part)
        f.layer = stop
        if stop == 28:
            f.done = True
            f.token = torch.ones(1, dtype=torch.long) if f.want_token else None

    def decode_rows(self, kvs, ids, starts):
        c = self.cost
        self.clock.launch(c["decode"] + c["extra_row"] * (len(kvs) - 1), c["launch"] * (1 + len(kvs) / 4))
        return torch.ones(len(kvs), dtype=torch.long)


class SimExact(ExactEngine):
    def __init__(self, config, clock, cost):
        super().__init__(SimpleNamespace(max_active=8), config, SimRunner(clock, cost))
        self.clock = clock
        self.fence_times = []

    def _read(self, rows, token):
        ready = self.clock.gpu
        event = SimpleNamespace(query=lambda: self.clock.t >= ready,
                                synchronize=lambda: self.clock.sleep_until(ready))
        self.reads.append((rows, token, event))

    def _fence(self):
        self.fence_times.append(self.clock.gpu)
        if len(self.fence_times) > 2:
            self.clock.sleep_until(self.fence_times.pop(0))


def simulate(config, requests, lean=LEAN, hf=HF):
    clock = VirtualClock()
    exact = isinstance(config, ExactConfig)
    engine = (SimExact if exact else SimCore)(config, clock, lean if exact else hf)
    return metrics(replay(engine, requests, clock), requests)


def _job(args):
    family, seed, configs, lean = args
    trace = make_trace(family, seed)
    base = simulate(config_for("", "baseline"), trace)
    return family, len(trace), {name: score_trace([base], [simulate(c, trace, lean)])
                                for name, c in configs.items()}


def evaluate(configs, lean=LEAN, traces=150, workers=4):
    """Mean points per family, plus how often each config stays below the 2x cap."""
    jobs = [(f, s, configs, lean) for f in ("burst", "pressure") for s in range(traces)]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_job, jobs, chunksize=8))


def expected(rows, name, wrong_rate=0.0):
    """Expected (burst, pressure, total/70). wrong_rate = chance that a request is inexact."""
    pts = {"burst": [], "pressure": []}
    for family, n, scores in rows:
        pts[family].append(scores[name]["latency"] * (1 - wrong_rate) ** n)
    b, p = (statistics.mean(pts[f]) for f in ("burst", "pressure"))
    return b, p, b + p + 30 * (1 - wrong_rate)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ideas", default="idea_13_nofallback_k1,idea_14_nofallback_k2,idea_20_exact,"
                                       "idea_21_exact_slice14,idea_22_exact_slice20,idea_23_exact_slice56,idea_24_rowbatch")
    ap.add_argument("--decode-ms", type=float, default=LEAN["decode"])
    ap.add_argument("--chunk-ms", type=float, default=LEAN["chunk"])
    ap.add_argument("--traces", type=int, default=150)
    ap.add_argument("--wrong-rate", type=float, default=3 / 168,
                    help="per-request flip rate assumed for padded batching")
    ap.add_argument("--check", help="public-inputs.json: print simulated public metrics instead")
    a = ap.parse_args()
    lean = dict(LEAN, decode=a.decode_ms, chunk=a.chunk_ms)
    if a.check:
        for name, trace in json.loads(Path(a.check).read_text()).items():
            for idea, variant in (("", "baseline"), ("idea_13_nofallback_k1", "optimized"),
                                  ("idea_14_nofallback_k2", "optimized")):
                m = simulate(config_for(idea, variant), trace)
                print(name, idea or variant, {k: round(v) for k, v in m.items() if k != "exact"})
        return
    configs = {i: IDEAS[i] for i in a.ideas.split(",")}
    rows = evaluate(configs, lean, a.traces)
    print(f"lean decode {a.decode_ms} ms, chunk {a.chunk_ms} ms, {a.traces} traces per family")
    print(f"{'idea':24}{'burst/20':>9}{'press/20':>9}{'if exact':>9}{'with flips':>11}{'traces <2x':>11}")
    for name, c in configs.items():
        b, p, t = expected(rows, name)
        flips = 0.0 if isinstance(c, ExactConfig) else a.wrong_rate
        below = sum(r[2][name]["speedup"] < 2 for r in rows) / len(rows)
        print(f"{name:24}{b:9.2f}{p:9.2f}{t:9.2f}{expected(rows, name, flips)[2]:11.2f}{below:11.0%}")


if __name__ == "__main__":
    main()
