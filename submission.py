"""Judge adapter."""
from ideas import build, config_for

# Chosen from the T4 exactness sweep and practice suite in results/. The judge uses this value.
DEFAULT_EXPERIMENT = "idea_20_exact"


def make_engine(context, variant):
    if variant not in ("optimized", "ablation"):
        raise ValueError("variant must be 'optimized' or 'ablation'")
    return build(context, config_for(DEFAULT_EXPERIMENT, variant))
