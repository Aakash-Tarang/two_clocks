"""T4 facts that decide the design. Run first.

1. Is the lean forward (eager and graphs) bit-identical to Transformers? KV and tokens.
2. Which ops give the same bits for a row alone and inside a batch?
3. What do forwards cost? Host launch time is shown apart from total time.
4. What score does the simulator predict with these measured costs?
"""
import json
import statistics
import time
from collections import Counter

import torch

from common import ROOT, EngineCore, check_environment, load_context, natural_corpus, solo_oracle
from engine_core import BASELINE_CONFIG, RequestState
from ideas import IDEAS
from lean_forward import CHUNK, OPS, Forward, LeanRunner


class Compare(LeanRunner):
    """Runs every multi-row op both ways and counts differing elements."""
    counts, cells = Counter(), Counter()

    def _row(self, op, fn, x):
        alone = torch.cat([fn(x[i:i + 1]) for i in range(x.shape[0])])
        if x.shape[0] > 1:
            key = (op, x.shape[0])
            self.counts[key] += int((fn(x) != alone).sum())
            self.cells[key] += alone.numel()
        return alone


def lean_prefill(runner, prompt, extra=8):
    block, kv = runner.new_kv(len(prompt) + extra)
    ids = torch.tensor([prompt], device=runner.device)
    for s in range(0, len(prompt), CHUNK):
        f = Forward(kv, ids[:, s:s + CHUNK], s, s + CHUNK >= len(prompt))
        runner.advance(f)
    return block, kv, f.token


def check_bits(context, runner, prompts, new_tokens=8):
    """Compare all KV values and tokens with the Transformers reference path."""
    bad = Counter()
    for prompt in prompts:
        core = EngineCore(context, BASELINE_CONFIG)
        req = RequestState("r", prompt, new_tokens, 1)
        for s in range(0, len(prompt), CHUNK):
            logits, req.cache = core._solo(req, prompt[s:s + CHUNK], s)
        block, kv, token = lean_prefill(runner, prompt, new_tokens)
        for step in range(new_tokens):
            want = torch.argmax(logits, dim=-1)
            bad["tokens"] += int(want[0] != token[0])
            pos = len(prompt) + step
            for i, (k, v) in enumerate(req.cache):
                bad["kv_values"] += int((k != kv[i][0][:, :, :pos]).sum() + (v != kv[i][1][:, :, :pos]).sum())
            if step < new_tokens - 1:
                logits, req.cache = core._solo(req, [int(want[0])], pos)
                f = Forward(kv, want.view(1, 1), pos, True)
                runner.advance(f)
                token = f.token
    return {"tokens": bad["tokens"], "kv_values": bad["kv_values"]}


def timed(fn, repeats=25):
    total, host = [], []
    for i in range(repeats + 5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        h = time.perf_counter()
        torch.cuda.synchronize()
        if i >= 5:
            total.append((time.perf_counter() - t) * 1000)
            host.append((h - t) * 1000)
    return {"total_ms": round(statistics.median(total), 2), "host_ms": round(statistics.median(host), 2)}


@torch.inference_mode()
def main():
    report = {"environment": check_environment()}
    context = load_context()
    corpus = natural_corpus(context.tokenizer)
    prompts = [corpus[i % len(corpus)][i * 50:i * 50 + n] for i, n in
               enumerate([1, 5, 127, 128, 129, 200, 256, 257, 400, 513, 640, 768])]
    prompts = [p for p in prompts if p]
    eager, graph = LeanRunner(context.target, graphs=False), LeanRunner(context.target, graphs=True)
    report["graph_error"] = graph.graph_error
    report["bits_eager_vs_transformers"] = check_bits(context, eager, prompts)
    report["bits_graph_vs_transformers"] = check_bits(context, graph, prompts)

    cmp = Compare(context.target, graphs=False)
    for b in (2, 3, 4, 5, 6, 7, 8):
        rows = [lean_prefill(eager, p) for p in (prompts * 2)[2:2 + b]]
        starts = [len(p) for p in (prompts * 2)[2:2 + b]]
        cmp.decode_rows([r[1] for r in rows], torch.stack([r[2] for r in rows]), starts)
    report["row_mismatch"] = {f"{op} x{b}": f"{cmp.counts[op, b]}/{cmp.cells[op, b]}"
                              for op in OPS for b in range(2, 9)}
    report["row_invariant_ops"] = [op for op in OPS if not any(cmp.counts[op, b] for b in range(2, 9))]

    core = EngineCore(context, BASELINE_CONFIG)
    base = RequestState("m", [100] * 384, 64, 1)
    _, base.cache = core._solo(base, base.prompt_ids, 0)
    chunk = [100] * CHUNK
    t = {"transformers decode": timed(lambda: core._solo(base, [100], 384)),
         "transformers chunk 128": timed(lambda: core._solo(RequestState("p", [], 1, 1), chunk, 0))}
    for name, r in (("lean eager", eager), ("lean graph", graph)):
        kv = lean_prefill(r, [100] * 384)[1]
        one, ids = torch.full((1, 1), 100, device=r.device), torch.full((1, CHUNK), 100, device=r.device)
        t[name + " decode"] = timed(lambda: r.advance(Forward(kv, one, 384, True)))
        t[name + " chunk 128"] = timed(lambda: r.advance(Forward(kv, ids, 256, False)))
        kvs = [lean_prefill(r, [100] * 384)[1] for _ in range(8)]
        t[name + " 8 rows, nothing batched"] = timed(
            lambda: r.decode_rows(kvs, one.expand(8, 1), [384] * 8), 8)
    batched = LeanRunner(context.target, graphs=True, batch_ops=OPS)
    report["rowbatch_graph_error"] = batched.graph_error
    kvs = [lean_prefill(batched, [100] * 384)[1] for _ in range(8)]
    t["lean graph 8 rows batched"] = timed(lambda: batched.decode_rows(kvs, one.expand(8, 1), [384] * 8))
    report["timing"] = t

    from simulate import LEAN, evaluate, expected
    d, c = t["lean graph decode"]["total_ms"], t["lean graph chunk 128"]["total_ms"]
    lean = dict(LEAN, decode=d, chunk=c, launch=t["lean graph decode"]["host_ms"],
                extra_row=max(0.0, (t["lean graph 8 rows batched"]["total_ms"] - d) / 7))
    names = ["idea_13_nofallback_k1"] + [k for k in IDEAS if k >= "idea_20"]
    rows = evaluate({k: IDEAS[k] for k in names}, lean, traces=80, workers=2)
    report["predicted_points_of_70_if_exact"] = {k: round(expected(rows, k)[2], 1) for k in names}
    report["simulator_costs"] = lean

    print(json.dumps(report, indent=2))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "probe.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
