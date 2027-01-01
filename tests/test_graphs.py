"""The CUDA-graph path, checked on CPU with a recorder that replays ops into fixed buffers.

It reproduces the property that matters: a replay reads and writes the captured addresses.
"""
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from common import run_untimed, solo_oracle, stress_requests
from exact_engine import ExactConfig, ExactEngine
from lean_forward import CHUNK, OPS, LeanRunner
from test_exact import make_context


class FakeGraph:
    def __init__(self):
        self.ops, self.replays = [], 0

    def replay(self):
        self.replays += 1
        for func, args, kwargs, out in self.ops:
            new = func(*args, **kwargs)
            for old, fresh in zip(tree_flatten(out)[0], tree_flatten(new)[0]):
                if isinstance(old, torch.Tensor) and old.untyped_storage()._cdata != fresh.untyped_storage()._cdata:
                    old.copy_(fresh)


class Capture(TorchDispatchMode):
    def __init__(self, graph, pool=None):
        super().__init__()
        self.graph = graph

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.graph.ops.append((func, args, kwargs or {}, out))
        return out


@pytest.mark.parametrize("batch_ops", [(), OPS])
@pytest.mark.parametrize("slice_layers", [1, 2, 6])
def test_graph_path_matches_the_oracle(monkeypatch, batch_ops, slice_layers):
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", Capture)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    ctx = make_context()
    runner = LeanRunner(ctx.target, graphs=False, batch_ops=batch_ops)
    runner._capture([(1, 1), (1, CHUNK)] + [(b, 1) for b in range(2, 9) if batch_ops])
    assert runner.graph_error is None and len(runner.pieces) == (9 if batch_ops else 2)
    reqs = stress_requests(n=13, vocab=97)
    engine = ExactEngine(ctx, ExactConfig("g", slice_layers=slice_layers, batch_ops=batch_ops), runner)
    assert run_untimed(engine, reqs, per_step=2) == solo_oracle(ctx, reqs)
    assert runner.pieces[(1, CHUNK)].graphs[0].replays > 2


def test_a_wrong_graph_is_rejected(monkeypatch):
    class Lossy(FakeGraph):
        def replay(self):
            pass
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Lossy)
    monkeypatch.setattr(torch.cuda, "graph", Capture)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    runner = LeanRunner(make_context().target, graphs=False)
    real = runner._trial
    calls = []

    def trial(rows, n, ids=None):  # different tokens for the graph run, so stale buffers show
        calls.append(1)
        out = real(rows, n, ids)
        return out if len(calls) == 1 else (out[0], out[1], out[2] + 1)
    monkeypatch.setattr(runner, "_trial", trial)
    runner._capture([(1, 1)])
    assert not runner.pieces and "differs" in runner.graph_error
