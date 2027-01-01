"""CPU tests on a tiny random Qwen2, so real padding, masks and KV code run."""
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from common import run_untimed, solo_oracle, stress_requests
from engine_core import BASELINE_CONFIG, EngineConfig, EngineCore
from ideas import IDEAS as ALL_IDEAS, config_for

IDEAS = {k: v for k, v in ALL_IDEAS.items() if isinstance(v, EngineConfig)}


def make_context(max_active=8):
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      initializer_range=0.2, attn_implementation="sdpa")
    return SimpleNamespace(target=Qwen2ForCausalLM(cfg).eval(), device="cpu", eos_id=2, max_active=max_active)


@pytest.fixture(scope="module")
def setup():
    context = make_context()
    requests = stress_requests(n=14, vocab=97)
    return context, requests, solo_oracle(context, requests)


@pytest.mark.parametrize("idea", list(IDEAS))
@pytest.mark.parametrize("guard", [-1.0, 0.125])
def test_every_idea_matches_solo_oracle(setup, idea, guard):
    context, requests, oracle = setup
    engine = EngineCore(context, replace(IDEAS[idea], margin_guard=guard))
    assert run_untimed(engine, requests, per_step=2) == oracle
    if IDEAS[idea].batch_decode:
        assert engine.stats["batch_decode_forwards"] > 0


def test_exact_ties_pick_lowest_id_and_fall_back_to_solo():
    context = make_context()
    with torch.no_grad():
        context.target.lm_head.weight.zero_()
    engine = EngineCore(context, IDEAS["idea_06_batched_decode"])
    requests = [{"request_id": f"t{i}", "arrival_ms": 0.0, "prompt_ids": [3] * (i + 1), "output_tokens": 4}
                for i in range(3)]
    assert run_untimed(engine, requests) == {f"t{i}": [0] * 4 for i in range(3)}
    assert engine.stats["margin_fallbacks"] > 0


def test_commit_cap_and_active_limit(setup):
    _, requests, _ = setup
    engine = EngineCore(make_context(max_active=2), IDEAS["idea_08_batched_k4"])
    queue, steps = [dict(r) for r in requests], 0
    while queue or engine.has_work():
        count = {}
        engine.step(queue, lambda rid, tok: count.__setitem__(rid, count.get(rid, 0) + 1))
        queue = []
        assert len(engine.active) <= 2 and all(v <= 8 for v in count.values())
        steps += 1
        assert steps < 5000


def test_ablation_of_batched_idea_changes_only_batching():
    for idea, config in IDEAS.items():
        if config.batch_decode:
            a, b = asdict(config), asdict(config_for(idea, "ablation"))
            assert {k for k in a if a[k] != b[k]} == {"batch_decode"}
        else:
            assert config_for(idea, "ablation") == BASELINE_CONFIG


def test_diagnose_sweep_runs_and_yield_never_happens_twice_in_a_row():
    from diagnose import sweep
    context = make_context()
    report = sweep(context, {"s": stress_requests(n=6, vocab=97)}, "idea_10_yield_k1", [0.125])
    assert report[0]["wrong"] == 0
    context.target.lm_head.weight.data.zero_()  # every batched row is now unsure
    engine = EngineCore(context, IDEAS["idea_10_yield_k1"])
    out = run_untimed(engine, stress_requests(n=6, vocab=97), per_step=1)
    assert all(set(v) == {0} for v in out.values()) and engine.stats["yielded_steps"] > 0
