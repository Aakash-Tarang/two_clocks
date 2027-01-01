"""Model loading, untimed runs and the solo oracle."""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine_core import BASELINE_CONFIG, EngineCore

TARGET_NAME = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def check_environment():
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("A T4 GPU is required")
    if torch.__version__ != "2.12.0+cu126" or transformers.__version__ != "5.15.1":
        raise RuntimeError(f"Pinned versions required, found {torch.__version__}, {transformers.__version__}")
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "transformers": transformers.__version__, "target_revision": TARGET_REVISION}


def load_context():
    model = AutoModelForCausalLM.from_pretrained(
        TARGET_NAME, revision=TARGET_REVISION, dtype=torch.float16,
        device_map="cuda", attn_implementation="sdpa").eval()
    tokenizer = AutoTokenizer.from_pretrained(TARGET_NAME, revision=TARGET_REVISION)
    return SimpleNamespace(target=model, device="cuda", eos_id=int(tokenizer.eos_token_id), max_active=8,
                           tokenizer=tokenizer)


def natural_corpus(tokenizer, docs=60):
    """Token IDs of varied real text that ships with Python: documentation and source."""
    lib = Path(json.__file__).resolve().parents[1]
    texts = [f.read_text(encoding="utf-8", errors="ignore")[:30000] for f in sorted(lib.glob("*.py"))]
    texts = [t for t in texts if len(t) > 8000][:docs]
    prose = [str(m.__doc__) for m in map(__import__, ("argparse", "datetime", "decimal", "difflib",
             "doctest", "pickle", "random", "statistics", "threading", "typing")) if m.__doc__]
    texts.append("\n\n".join(prose))
    ids = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
    return [i for i in ids if len(i) >= 1600]


def load_workloads(input_path: str, kit: str):
    path = Path(input_path)
    if not path.is_file():
        subprocess.run([sys.executable, str(Path(kit) / "benchmark" / "prepare_inputs.py"),
                        "--out", str(path)], check=True)
    return json.loads(path.read_text())


def clean(r, arrival_ms=None):
    return {"request_id": r["request_id"],
            "arrival_ms": float(r["arrival_ms"] if arrival_ms is None else arrival_ms),
            "prompt_ids": list(r["prompt_ids"]), "output_tokens": int(r["output_tokens"])}


def run_untimed(engine, requests, per_step=None):
    """Feed all requests at once, or `per_step` of them every third step."""
    out = {r["request_id"]: [] for r in requests}
    queue = [clean(r) for r in requests]
    steps = 0
    while queue or engine.has_work():
        take = len(queue) if per_step is None else (per_step if steps % 3 == 0 else 0)
        arrivals, queue = queue[:take], queue[take:]
        engine.step(arrivals, lambda rid, tok: out[rid].append(int(tok)))
        steps += 1
        assert steps < 20000, "engine is not making progress"
    return out


def solo_oracle(context, requests):
    out = {}
    for r in requests:
        out.update(run_untimed(EngineCore(context, BASELINE_CONFIG), [r]))
    return out


def stress_requests(n=24, vocab=151000, seed=7):
    """Short, long, non-aligned, shared-prefix, near-match and repeated prompts."""
    rng = random.Random(seed)
    shared = [rng.randrange(vocab) for _ in range(300)]
    lengths = [1, 2, 3, 127, 128, 129, 255, 257, 511, 513, 767, 768]
    requests = []
    for i in range(n):
        size = lengths[i] if i < len(lengths) else rng.randint(1, 768)
        prompt = [rng.randrange(vocab) for _ in range(size)]
        if i % 4 == 1:
            prompt[:min(size, 300)] = shared[:min(size, 300)]
        if i % 6 == 5:
            prompt = list(requests[-1]["prompt_ids"])
            if i % 12 == 11:
                prompt[-1] = (prompt[-1] + 1) % vocab
        requests.append({"request_id": f"x{i}", "arrival_ms": 0.0, "prompt_ids": prompt,
                         "output_tokens": rng.choice([1, 2, 12, 24, 48, 64])})
    return requests
