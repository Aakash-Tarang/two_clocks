"""Random traces across the whole official envelope, plus fixed edge cases.

Prompt content mixes repeats, shared prefixes, near matches and diverse text, as the
brief says hidden traces may. `corpus` is a list of token-ID lists (natural text on the
T4); without it, prompts are random IDs, which is harsher for near-ties.
"""
from __future__ import annotations

import random


def _length(rng):
    kind = rng.random()
    if kind < 0.25:
        return rng.choice([1, 2, 127, 128, 129, 255, 256, 257, 384, 512, 640, 767, 768])
    if kind < 0.55:
        return rng.randint(1, 160)
    return rng.randint(1, 768)


def _fresh(rng, n, vocab, corpus):
    if corpus and rng.random() < 0.9:
        text = rng.choice(corpus)
        start = rng.randrange(max(1, len(text) - n))
        ids = text[start:start + n]
        return (ids * (n // len(ids) + 1))[:n]
    return [rng.randrange(vocab) for _ in range(n)]


def _prompt(rng, n, seen, vocab, corpus):
    kind = rng.random()
    if seen and kind < 0.10:
        return list(rng.choice(seen))                       # exact repeat
    if seen and kind < 0.25:                                # shared prefix
        base = rng.choice(seen)
        keep = min(len(base), rng.randint(1, n))
        return base[:keep] + _fresh(rng, n, vocab, corpus)[keep:]
    if seen and kind < 0.32:                                # near match
        p = list(rng.choice(seen))
        p[rng.randrange(len(p))] = rng.randrange(vocab)
        return p
    return _fresh(rng, n, vocab, corpus)


def _offsets(rng, n):
    kind = rng.choice(["simultaneous", "tight", "waves", "spread", "sparse"])
    if kind == "simultaneous":
        return [0] * n
    if kind == "tight":
        return sorted(rng.randint(0, 400) for _ in range(n))
    if kind == "waves":
        starts = [0] + [rng.randint(100, 5000) for _ in range(rng.randint(1, 3))]
        return sorted(min(5000, rng.choice(starts) + rng.randint(0, 40)) for _ in range(n))
    top = 2000 if kind == "spread" else 5000
    return sorted(rng.randint(0, top) for _ in range(n))


def make_trace(family, seed, vocab=151643, corpus=None):
    rng = random.Random(f"{family}-{seed}")
    out, seen = [], []

    def add(offset, budget, steady=False, n=None):
        p = _prompt(rng, n or _length(rng), seen, vocab, corpus)[:768]
        seen.append(p)
        out.append({"request_id": f"r{rng.getrandbits(40):010x}", "arrival_ms": offset,
                    "prompt_ids": p, "output_tokens": budget, "steady": steady})

    if family == "burst":
        n = rng.randint(1, 24)
        same = rng.choice([None, rng.randint(1, 64)])
        for off in _offsets(rng, n):
            add(off, same or rng.randint(1, 64))
    else:
        for _ in range(4):
            add(0, rng.randint(12, 64), True, rng.choice([None, rng.randint(1, 256)]))
        offs = _offsets(rng, rng.randint(1, 20))
        offs = [o - min(offs) for o in offs]                # at least one at offset zero
        long = rng.random() < 0.5
        for off in offs:
            add(off, rng.randint(1, 64), n=rng.randint(384, 768) if long else None)
    return out


def edge_traces(vocab=151643):
    """Deterministic corner cases every engine must survive."""
    rng = random.Random(5)
    ids = lambda n: [rng.randrange(vocab) for _ in range(n)]
    req = lambda i, t, p, o, s=False: {"request_id": f"e{i}", "arrival_ms": t, "prompt_ids": p,
                                       "output_tokens": o, "steady": s}
    same = ids(300)
    return {
        "single_token": [req(0, 0, ids(1), 1)],
        "chunk_edges": [req(i, 0, ids(n), 5) for i, n in enumerate([1, 127, 128, 129, 256, 257, 767, 768])],
        "worst_case": [req(i, 0, ids(768), 64) for i in range(24)],
        "all_identical": [req(i, 0, list(same), 9) for i in range(12)],
        "prefix_of_other": [req(i, 0, same[:n], 6) for i, n in enumerate([300, 256, 128, 129, 1, 255])],
        "idle_gap": [req(0, 0, ids(40), 3), req(1, 5000, ids(40), 3)],
        "one_token_outputs": [req(i, 0, ids(100 + i), 1) for i in range(20)],
        "pressure_min": [req(i, 0, ids(64), 12, True) for i in range(4)] + [req(4, 0, ids(768), 1)],
    }
