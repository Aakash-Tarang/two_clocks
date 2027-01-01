"""Bit-level checks of the lean path against Transformers, on CPU in FP32 and FP16."""
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

from common import run_untimed, solo_oracle, stress_requests
from exact_engine import ExactConfig, ExactEngine
from ideas import IDEAS, build, config_for
from judge import replay
from lean_forward import OPS, Forward, LeanRunner
from traces import edge_traces, make_trace

LAYERS = 3


def make_context(dtype=torch.float32, max_active=8):
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=48, intermediate_size=96, num_hidden_layers=LAYERS,
                      num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=1024,
                      initializer_range=0.2, attn_implementation="sdpa")
    model = Qwen2ForCausalLM(cfg).to(dtype).eval()
    return SimpleNamespace(target=model, device="cpu", eos_id=2, max_active=max_active)


@pytest.fixture(scope="module")
def ctx():
    return make_context()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("length", [1, 127, 128, 129, 300])
def test_lean_forward_is_bit_identical_to_transformers(dtype, length):
    model = make_context(dtype).target
    runner = LeanRunner(model, graphs=False)
    rng = random.Random(length)
    prompt = torch.tensor([[rng.randrange(97) for _ in range(length)]])
    cache = DynamicCache()
    block, kv = runner.new_kv(length + 4)
    pos, token = 0, None
    with torch.inference_mode():
        feeds = [prompt[:, i:i + 128] for i in range(0, length, 128)] + [None] * 4
        for ids in feeds:
            ids = token.view(1, 1) if ids is None else ids
            n = ids.shape[1]
            out = model(input_ids=ids, position_ids=torch.arange(pos, pos + n)[None],
                        past_key_values=cache, use_cache=True)
            f = Forward(kv, ids, pos, True)
            while not f.done:
                runner.advance(f, 1)  # one layer at a time: slicing must not matter
            pos += n
            token = torch.argmax(out.logits[:, -1, :], dim=-1)
            assert torch.equal(token, f.token)
            for i, layer in enumerate(cache.layers):
                assert torch.equal(layer.keys, kv[i][0][:, :, :pos])
                assert torch.equal(layer.values, kv[i][1][:, :, :pos])


CONFIGS = {
    "full": ExactConfig("a", slice_layers=LAYERS),
    "slice1": ExactConfig("b", slice_layers=1),
    "two_chunks": ExactConfig("c", slice_layers=2 * LAYERS),
    "no_prefix": ExactConfig("d", slice_layers=2, prefix_cache=False),
    "rowbatch": ExactConfig("e", slice_layers=2, batch_ops=OPS),
    "rowbatch_none_batched": ExactConfig("f", slice_layers=2, batch_ops=("nothing",)),
    "one_donor": ExactConfig("g", slice_layers=2, max_donors=1),
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_every_config_matches_the_oracle(ctx, name):
    requests = stress_requests(n=16, vocab=97)
    oracle = solo_oracle(ctx, requests)
    for per_step in (None, 2):
        assert run_untimed(ExactEngine(ctx, CONFIGS[name]), requests, per_step) == oracle


@pytest.mark.parametrize("name", list(edge_traces(97)))
def test_edge_traces_through_the_strict_driver(ctx, name):
    requests = edge_traces(97)[name]
    if name == "worst_case":
        requests = requests[:10]
    for cfg in (CONFIGS["slice1"], CONFIGS["rowbatch"]):
        out = replay(ExactEngine(ctx, cfg), requests, vocab=97)
        assert out["token_ids"] == solo_oracle(ctx, requests)


@pytest.mark.parametrize("family", ["burst", "pressure"])
def test_random_envelope_traces(ctx, family):
    for seed in range(4):
        requests = [dict(r, arrival_ms=r["arrival_ms"] // 10) for r in make_trace(family, seed, vocab=97)]
        out = replay(ExactEngine(ctx, CONFIGS["slice1"]), requests, vocab=97)
        assert out["token_ids"] == solo_oracle(ctx, requests)


def test_prefix_reuse_skips_work_and_state_does_not_leak(ctx):
    prompt = [i % 97 for i in range(300)]
    reqs = [{"request_id": f"p{i}", "arrival_ms": 0, "prompt_ids": prompt[:n], "output_tokens": 5}
            for i, n in enumerate([300, 300, 256, 280])]
    first = ExactEngine(ctx, CONFIGS["full"])
    assert run_untimed(first, reqs) == solo_oracle(ctx, reqs)
    # 3 chunks, then 0 (whole hit), then 1 (final chunk recomputed), then 1 (tail)
    assert first.stats["prefill_chunks"] == 5 and first.stats["whole_prompt_hits"] == 1
    second = ExactEngine(ctx, CONFIGS["full"])
    assert not second.chunks and not second.prompts and not second.active


def test_exact_ties_pick_the_lowest_id():
    context = make_context()
    context.target.lm_head.weight.data.zero_()
    out = run_untimed(ExactEngine(context, CONFIGS["slice1"]), stress_requests(n=4, vocab=97))
    assert all(set(v) == {0} for v in out.values())


def test_eos_does_not_stop_generation(ctx):
    reqs = stress_requests(n=8, vocab=97)
    want = solo_oracle(ctx, reqs)
    ctx2 = SimpleNamespace(**{**vars(ctx), "eos_id": next(iter(want.values()))[0]})
    assert run_untimed(ExactEngine(ctx2, CONFIGS["full"]), reqs) == want


def test_active_limit_and_ablation_changes_one_flag(ctx):
    small = SimpleNamespace(**{**vars(ctx), "max_active": 2})
    engine = ExactEngine(small, CONFIGS["slice1"])
    queue = stress_requests(n=6, vocab=97)
    while queue or engine.has_work():
        engine.step(queue, lambda *_: None)
        queue = []
        assert len(engine.active) <= 2
    for idea, cfg in IDEAS.items():
        if isinstance(cfg, ExactConfig):
            a, b = vars(cfg), vars(config_for(idea, "ablation"))
            assert len([k for k in a if a[k] != b[k]]) == 1
            build(ctx, cfg)
