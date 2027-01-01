"""A strict stand-in for the organizer's driver: replay, contract checks, scoring.

Everything here follows problem-statement.md and evaluation.md. The clock is
injectable, so the same driver runs real T4 replays and virtual-time simulations.
"""
from __future__ import annotations

import math
import statistics
import time

DEADLINE_MS = 90_000


class ContractError(Exception):
    """The engine broke a rule of the step/emit contract."""


class RealClock:
    def __init__(self):
        self.t0 = time.monotonic()

    def now(self):
        return (time.monotonic() - self.t0) * 1000

    def sleep_until(self, ms):
        time.sleep(max(0.0, (ms - self.now()) / 1000))


def p95(values):
    values = sorted(values)
    return values[math.ceil(0.95 * len(values)) - 1]


def replay(engine, requests, clock=None, vocab=None):
    """One replay. Returns token_ids, scheduled_arrival_ms and commit_ms by request ID."""
    clock = clock or RealClock()
    steady = {r["request_id"] for r in requests if r.get("steady")}
    budget = {r["request_id"]: r["output_tokens"] for r in requests}
    tokens = {rid: [] for rid in budget}
    commits = {rid: [] for rid in budget}
    scheduled, pending, held = {}, [], []
    for i, r in enumerate(requests):
        if steady and r["request_id"] not in steady:
            held.append((i, r))
        else:
            scheduled[r["request_id"]] = float(r["arrival_ms"])
            pending.append((float(r["arrival_ms"]), i, r))
    pending.sort(key=lambda x: x[:2])
    delivered, in_step, left = set(), {}, sum(budget.values())
    inside = False

    def emit(rid, token):
        nonlocal left
        now = clock.now()
        if not inside:
            raise ContractError("emit called outside step")
        if type(rid) is not str or rid not in delivered:
            raise ContractError(f"emit for unknown or undelivered request {rid!r}")
        if type(token) is not int or token < 0 or (vocab is not None and token >= vocab):
            raise ContractError(f"{rid}: token must be a valid Python int, got {token!r}")
        in_step[rid] = in_step.get(rid, 0) + 1
        if in_step[rid] > 8:
            raise ContractError(f"{rid}: more than 8 commits in one step")
        if len(tokens[rid]) >= budget[rid]:
            raise ContractError(f"{rid}: more tokens than output_tokens")
        tokens[rid].append(token)
        commits[rid].append(now)
        left -= 1
        if held and rid in steady and len(commits[rid]) == 4:
            for i, r in held:
                scheduled[r["request_id"]] = now + float(r["arrival_ms"])
                pending.append((scheduled[r["request_id"]], i, r))
            held.clear()
            pending.sort(key=lambda x: x[:2])

    while left > 0:
        now = clock.now()
        if now > DEADLINE_MS:
            raise ContractError("90-second replay deadline reached")
        due = []
        while pending and pending[0][0] <= now:
            release, _, r = pending.pop(0)
            delivered.add(r["request_id"])
            due.append({"request_id": r["request_id"], "arrival_ms": release,
                        "prompt_ids": list(r["prompt_ids"]), "output_tokens": r["output_tokens"]})
        in_step.clear()
        inside = True
        engine.step(due, emit)
        inside = False
        if left > 0 and all(len(tokens[rid]) == budget[rid] for rid in delivered):
            if not pending:
                raise ContractError("no work left but tokens are missing")
            clock.sleep_until(pending[0][0])
    if clock.now() > DEADLINE_MS:
        raise ContractError("90-second replay deadline reached")
    return {"token_ids": tokens, "scheduled_arrival_ms": scheduled, "commit_ms": commits}


def metrics(trial, requests, oracle=None):
    commits, sched = trial["commit_ms"], trial["scheduled_arrival_ms"]
    steady = [r["request_id"] for r in requests if r.get("steady")]
    out = {"ttft": p95([commits[r][0] - sched[r] for r in commits]),
           "makespan": max(c[-1] for c in commits.values()) - min(sched.values()),
           "exact": 1.0}
    if oracle is not None:
        out["exact"] = sum(trial["token_ids"][r] == oracle[r] for r in oracle) / len(oracle)
    if steady:
        out["gap"] = p95([max(b - a for a, b in zip(commits[r], commits[r][1:])) for r in steady])
    return out


def score_trace(baseline, optimized):
    """baseline, optimized: lists of per-run metrics (None = crash). 0-20 latency, 0-1 exactness."""
    if any(m is None for m in optimized):
        return {"exact": 0.0, "latency": 0.0, "speedup": 0.0, "why": "crash or contract violation"}
    med = lambda runs, k: statistics.median(m[k] for m in runs)
    key = "gap" if "gap" in baseline[0] else "ttft"
    exact = min(m["exact"] for m in optimized)
    speedup = med(baseline, key) / max(0.001, med(optimized, key))
    why = ""
    if exact < 1:
        why = "inexact"
    elif med(optimized, "makespan") > 1.25 * med(baseline, "makespan"):
        why = "makespan guard"
    elif key == "gap" and med(optimized, "ttft") > 1.25 * med(baseline, "ttft"):
        why = "TTFT guard"
    return {"exact": exact, "speedup": speedup, "why": why,
            "latency": 0.0 if why else 20 * min(1.0, speedup / 2)}


def subtotal(burst, pressure):
    """Points out of 70 from per-trace results of the two families."""
    mean = lambda xs: sum(xs) / len(xs)
    return (30 * mean([t["exact"] for t in burst + pressure])
            + mean([t["latency"] for t in burst]) + mean([t["latency"] for t in pressure]))
