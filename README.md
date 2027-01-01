# Drafts on Two Clocks

A local inference engine for Qwen2.5-1.5B (FP16, one T4). The submitted design is `idea_20_exact`.

- **Exact lean engine** (`exact_engine.py`, `lean_forward.py`), submitted: the reference's own
  operations and shapes, one request per forward, without its Python and launch overhead.
  Its ablation turns off CUDA graphs and changes nothing else.
- **Padded batched decode** (`engine_core.py`, `idea_13`), rejected: faster, but not bit-identical
  to the solo reference, so near-tied tokens flip. Evidence: `results/exact_sweep.json`.

## Install
On a Colab T4, with the participant kit unpacked at /content/drafts-on-two-clocks:

    python /content/drafts-on-two-clocks/benchmark/setup_t4.py

No other packages are needed for judging.

## Reproduce results/practice.json
From the repository root:

    python benchmark/run_experiments.py --kit /content/drafts-on-two-clocks

It runs baseline, ablation and optimized three times each on both public workloads.

## Design entry points
- `submission.py`: judge adapter and the submitted configuration
- `exact_engine.py`: `step`, FIFO admission, layer-sliced prefill, exact prefix reuse
- `lean_forward.py`: the forward pass, CUDA graph capture (`Pieces`) and its self-check
- `engine_core.py`: baseline scheduler and padded batched decode
- `ideas/`: configurations and ablation rules (each ablation changes one flag)

## Testbench
- `benchmark/probe.py`: bit-equality, row-invariance per op, forward costs, predicted score
- `benchmark/hidden_suite.py`: practice judging over the official envelope; `--exact-requests N`
  measures the rate of inexact requests with a 95% interval
- `benchmark/simulate.py`: virtual-time runs of the real scheduler code (no GPU)
- `benchmark/judge.py`: strict driver and scoring rules; `benchmark/traces.py`: trace generator
- `benchmark/live_check.py`: rehearsal of the live mini-trace
- `benchmark/check_canary.py`: the organizers' four-token T4 reference
- `tests/`: CPU tests, `python -m pytest -q` (needs pytest)

## Evidence in results/
- `practice.json`: raw public trials; `summary.csv`: the metrics computed from them
- `probe.json`, `exact_sweep.json`, `suite_1.json`: bit-equality, error rate and practice suite
- `live_check.json`: live-check rehearsal

## AI assistance
Parts of the code, tests and this README were written with AI assistance. See `report.pdf`.
