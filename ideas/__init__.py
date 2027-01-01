from dataclasses import replace

from engine_core import BASELINE_CONFIG, EngineConfig

_batched = dict(batch_decode=True, step_order="prefill_first")

IDEAS = {
    "idea_03_adaptive": EngineConfig("adaptive_unbatched", chunk_mode="adaptive"),
    "idea_05_prefill_first": EngineConfig("prefill_first_unbatched", step_order="prefill_first"),
    "idea_06_batched_decode": EngineConfig("batched_decode", batch_decode=True),
    "idea_07_batched_k2": EngineConfig("batched_decode_2_chunks", chunks_per_step=2, **_batched),
    "idea_08_batched_k4": EngineConfig("batched_decode_4_chunks", chunks_per_step=4, **_batched),
    "idea_09_batched_adaptive": EngineConfig("batched_decode_adaptive", chunk_mode="adaptive", batch_decode=True),
    "idea_10_yield_k1": EngineConfig("yield_k1", batch_decode=True, yield_on_fallback=True),
    "idea_11_yield_k1_g025": EngineConfig("yield_k1_guard025", batch_decode=True,
                                          yield_on_fallback=True, margin_guard=0.25),
    "idea_12_yield_k2_g025": EngineConfig("yield_k2_guard025", batch_decode=True, chunks_per_step=2,
                                          yield_on_fallback=True, margin_guard=0.25),
    "idea_13_nofallback_k1": EngineConfig("nofallback_k1", batch_decode=True, margin_guard=-1.0),
    "idea_14_nofallback_k2": EngineConfig("nofallback_k2", chunks_per_step=2, margin_guard=-1.0, **_batched),
}


def config_for(idea_id: str, variant: str) -> EngineConfig:
    if variant == "baseline":
        return BASELINE_CONFIG
    config = IDEAS[idea_id]
    if variant == "optimized":
        return config
    if variant == "ablation":
        # Batched ideas: switch off ONLY batching. Others: return to the reference.
        return replace(config, batch_decode=False) if config.batch_decode else BASELINE_CONFIG
    raise ValueError("variant must be 'baseline', 'optimized' or 'ablation'")


# ---------- exact engine (exact_engine.py) ----------
from exact_engine import ExactConfig, ExactEngine  # noqa: E402
from lean_forward import OPS  # noqa: E402

IDEAS.update({
    "idea_20_exact": ExactConfig("exact_full_chunk"),
    "idea_21_exact_slice14": ExactConfig("exact_half_chunk", slice_layers=14),
    "idea_22_exact_slice20": ExactConfig("exact_20_layers", slice_layers=20),
    "idea_23_exact_slice56": ExactConfig("exact_two_chunks", slice_layers=56),
    # Valid ONLY if benchmark/probe.py reports every op row-invariant on the T4.
    "idea_24_rowbatch": ExactConfig("row_batched_solo_attention", batch_ops=OPS),
})
# Paste "row_invariant_ops" from results/probe.json here to enable idea_25.
PROVEN_OPS = ()
if PROVEN_OPS:
    IDEAS["idea_25_rowbatch_proven"] = ExactConfig("row_batched_proven_ops", batch_ops=tuple(PROVEN_OPS))
_config_for_core = config_for


def config_for(idea_id, variant):  # noqa: F811
    config = IDEAS.get(idea_id)
    if variant == "baseline" or not isinstance(config, ExactConfig):
        return _config_for_core(idea_id, variant)
    if variant == "optimized":
        return config
    if variant == "ablation":  # one mechanism off, everything else unchanged
        return replace(config, batch_ops=()) if config.batch_ops else replace(config, graphs=False)
    raise ValueError("variant must be 'baseline', 'optimized' or 'ablation'")


def build(context, config):
    """Any config, old or new, to a fresh engine."""
    from engine_core import EngineCore
    return (ExactEngine if isinstance(config, ExactConfig) else EngineCore)(context, config)
