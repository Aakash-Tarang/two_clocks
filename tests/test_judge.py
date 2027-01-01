"""The testbench must catch bad engines: each fake engine below breaks one rule."""
import json
from pathlib import Path

import pytest

from judge import ContractError, metrics, p95, replay, score_trace, subtotal
from traces import edge_traces, make_trace


class Echo:
    """Correct toy engine: emits token 7 for every request, one per step."""
    def __init__(self):
        self.live = {}

    def step(self, arrivals, emit):
        for a in arrivals:
            assert "steady" not in a
            self.live[a["request_id"]] = a["output_tokens"]
        for rid in list(self.live):
            self.send(rid, emit)
            self.live[rid] -= 1
            if not self.live[rid]:
                del self.live[rid]

    def send(self, rid, emit):
        emit(rid, 7)


class NineAtOnce(Echo):
    def send(self, rid, emit):
        for _ in range(9):
            emit(rid, 7)


class WrongType(Echo):
    def send(self, rid, emit):
        emit(rid, 7.0)


class UnknownId(Echo):
    def send(self, rid, emit):
        emit(rid + "x", 7)


class TooMany(Echo):
    def step(self, arrivals, emit):
        for a in arrivals:
            for _ in range(a["output_tokens"] + 1):
                emit(a["request_id"], 7)


class Clock:
    t = 0.0

    def now(self):
        self.t += 0.01
        return self.t

    def sleep_until(self, ms):
        self.t = max(self.t, ms)


class Stuck(Echo):
    def __init__(self, clock):
        super().__init__()
        self.clock = clock

    def step(self, arrivals, emit):
        self.clock.t += 1000


REQ = [{"request_id": "a", "arrival_ms": 0, "prompt_ids": [1], "output_tokens": 4}]


def test_good_engine_passes_every_generated_trace():
    for family in ("burst", "pressure"):
        for seed in range(200):
            t = make_trace(family, seed)
            assert (1 if family == "burst" else 5) <= len(t) <= 24
            assert all(1 <= len(r["prompt_ids"]) <= 768 and 1 <= r["output_tokens"] <= 64
                       and 0 <= r["arrival_ms"] <= 5000 for r in t)
            assert len({r["request_id"] for r in t}) == len(t)
            if family == "pressure":
                s = [r for r in t if r["steady"]]
                assert len(s) == 4 and all(r["output_tokens"] >= 12 and not r["arrival_ms"] for r in s)
                assert min(r["arrival_ms"] for r in t if not r["steady"]) == 0
            out = replay(Echo(), t, Clock())
            assert all(len(out["token_ids"][r["request_id"]]) == r["output_tokens"] for r in t)
    for t in edge_traces().values():
        replay(Echo(), t, Clock())


@pytest.mark.parametrize("engine", [NineAtOnce, WrongType, UnknownId, TooMany])
def test_bad_engines_are_rejected(engine):
    with pytest.raises(ContractError):
        replay(engine(), [dict(REQ[0], output_tokens=20 if engine is NineAtOnce else 4)], Clock())


def test_deadline():
    clock = Clock()
    with pytest.raises(ContractError, match="90-second"):
        replay(Stuck(clock), REQ, clock)


def test_steady_trigger_releases_relative_to_the_fourth_token():
    t = [dict(REQ[0], request_id=f"s{i}", output_tokens=12, steady=True) for i in range(4)]
    t.append(dict(REQ[0], request_id="late", arrival_ms=40, steady=False))
    out = replay(Echo(), t, Clock())
    trigger = min(out["commit_ms"][f"s{i}"][3] for i in range(4))
    assert out["scheduled_arrival_ms"]["late"] == pytest.approx(trigger + 40)
    assert out["commit_ms"]["late"][0] >= trigger + 40


def test_scoring_matches_the_published_examples():
    assert p95(range(1, 13)) == 12 and p95(range(1, 5)) == 4 and p95(range(1, 25)) == 23
    run = lambda ttft, exact=1.0, span=100: {"ttft": ttft, "makespan": span, "exact": exact}
    b = [{"exact": 1.0, "latency": x} for x in (20, 16, 10, 14)]
    p = [{"exact": 1.0, "latency": x} for x in (15, 20, 10, 15)]
    assert subtotal(b, p) == 60
    assert score_trace([run(100)] * 3, [run(100)] * 3)["latency"] == 10     # parity
    assert score_trace([run(100)] * 3, [run(20)] * 3)["latency"] == 20      # capped at 2x
    assert score_trace([run(100)] * 3, [run(20), run(20), run(20, 0.9)])["latency"] == 0
    assert score_trace([run(100)] * 3, [run(20, span=126)] * 3)["why"] == "makespan guard"
    assert score_trace([run(100)] * 3, [run(20), None, run(20)])["exact"] == 0
    gap = lambda g, t: dict(run(t), gap=g)
    assert score_trace([gap(100, 100)] * 3, [gap(20, 126)] * 3)["why"] == "TTFT guard"


def test_published_canary_semantics():
    """Lowest ID on ties, EOS (0) is an ordinary token."""
    import torch
    rows = [[0, 0, 0, 0, 0, 3, 0, 0], [0, 0, 4, 0, 0, 0, 4, 0], [5, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 6]]
    assert torch.tensor(rows, dtype=torch.float16).argmax(-1).tolist() == [5, 2, 0, 7]
