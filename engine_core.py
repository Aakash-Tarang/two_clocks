"""Scheduler and KV ownership. Prefill is always one request per forward.
Decode is either one request per forward, or one batched forward (batch_decode)."""
from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch
from transformers import DynamicCache


@dataclass(frozen=True)
class EngineConfig:
    name: str
    chunk_mode: Literal["fixed", "adaptive"] = "fixed"
    chunk_size: int = 128
    prefill_policy: Literal["fifo", "shortest_remaining"] = "fifo"
    step_order: Literal["decode_first", "prefill_first"] = "decode_first"
    chunks_per_step: int = 1
    batch_decode: bool = False
    # A batched row whose top-1 minus top-2 logit is <= this is recomputed alone.
    # A negative value turns it off. T4 sweeps found more wrong tokens with it on.
    margin_guard: float = 0.125
    # After a solo fallback, give up this step's prefill (decode_first only).
    yield_on_fallback: bool = False


BASELINE_CONFIG = EngineConfig(name="reference_fifo_128_decode_first")


@dataclass
class RequestState:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    sequence_number: int
    prompt_cursor: int = 0
    # One (keys, values) pair per layer, each [1, heads, length, head_dim].
    cache: list | None = None
    generated: int = 0
    last_token: int | None = None
    finished: bool = False

    @property
    def decoding(self) -> bool:
        return self.generated > 0 and not self.finished

    @property
    def cache_len(self) -> int:
        return 0 if self.cache is None else self.cache[0][0].shape[-2]


class EngineCore:
    def __init__(self, context: Any, config: EngineConfig, audit: bool = False):
        self.model = context.target
        self.device = torch.device(context.device)
        self.max_active = min(8, int(context.max_active))
        if self.max_active < 1 or config.chunk_size < 1 or config.chunks_per_step < 1:
            raise ValueError("max_active, chunk_size and chunks_per_step must be >= 1")
        self.config = config
        self.audit = audit  # diagnostic only: compare every batched row with a solo forward
        self.waiting: deque[RequestState] = deque()
        self.active: list[RequestState] = []
        self.seen_ids: set[str] = set()
        self.stats: Counter = Counter()
        self.audit_max_diff = 0.0
        self.trace: list | None = None  # diagnostic: (id, position, path, margin)
        self._yielded = False

    def has_work(self) -> bool:
        return bool(self.waiting or self.active)

    def _new_request(self, request: dict[str, Any]) -> RequestState:
        rid = request.get("request_id")
        prompt = request.get("prompt_ids")
        budget = request.get("output_tokens")
        if not isinstance(rid, str) or not rid or rid in self.seen_ids:
            raise ValueError(f"missing or duplicate request_id: {rid!r}")
        if not isinstance(prompt, list) or not 1 <= len(prompt) <= 768:
            raise ValueError(f"{rid}: prompt_ids must be a list of 1 to 768 tokens")
        if not isinstance(budget, int) or not 1 <= budget <= 64:
            raise ValueError(f"{rid}: output_tokens must be in [1, 64]")
        self.seen_ids.add(rid)
        return RequestState(rid, list(prompt), budget, len(self.seen_ids))

    # ---------- forwards ----------
    def _forward(self, input_ids, position_ids, layers, attention_mask=None):
        """layers: list of (k, v) or None. Returns (last logits [B, V], new layers)."""
        cache = DynamicCache()
        if layers is not None:
            for i, (k, v) in enumerate(layers):
                cache.update(k, v, i)
        kwargs = dict(input_ids=input_ids, position_ids=position_ids,
                      past_key_values=cache, use_cache=True)
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        with torch.inference_mode():
            out = self.model(**kwargs)
        new_layers = [(layer.keys, layer.values) for layer in out.past_key_values.layers]
        return out.logits[:, -1, :], new_layers

    def _solo(self, req: RequestState, tokens: list[int], start: int):
        ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
        pos = torch.arange(start, start + len(tokens), device=self.device).unsqueeze(0)
        return self._forward(ids, pos, req.cache)

    def _commit(self, req, token: int, emit) -> None:
        req.last_token = token
        req.generated += 1
        req.finished = req.generated >= req.output_tokens
        emit(req.request_id, token)

    # ---------- prefill ----------
    def _chunk_size(self) -> int:
        if self.config.chunk_mode == "fixed":
            return self.config.chunk_size
        n = sum(r.decoding for r in self.active)
        return 32 if n >= 4 else 64 if n >= 2 else 128 if n == 1 else 256

    def _prefill_one(self, emit) -> None:
        pending = [r for r in self.active if r.generated == 0]
        if not pending:
            return
        if self.config.prefill_policy == "shortest_remaining":
            req = min(pending, key=lambda r: (len(r.prompt_ids) - r.prompt_cursor, r.sequence_number))
        else:
            req = min(pending, key=lambda r: r.sequence_number)
        start = req.prompt_cursor
        end = min(start + self._chunk_size(), len(req.prompt_ids))
        logits, req.cache = self._solo(req, req.prompt_ids[start:end], start)
        req.prompt_cursor = end
        self.stats["prefill_forwards"] += 1
        if end == len(req.prompt_ids):
            self._note(req, "prefill", logits)
            self._commit(req, int(torch.argmax(logits, dim=-1)[0]), emit)

    # ---------- decode ----------
    def _decode_solo(self, req, emit) -> None:
        logits, req.cache = self._solo(req, [req.last_token], req.cache_len)
        self.stats["solo_decode_forwards"] += 1
        self._note(req, "solo", logits)
        self._commit(req, int(torch.argmax(logits, dim=-1)[0]), emit)

    def _note(self, req, path, logits) -> None:
        if self.trace is not None:
            top = torch.topk(logits[0].float(), 2).values
            self.trace.append((req.request_id, req.generated, path, float(top[0] - top[1])))

    def _assemble(self, reqs):
        """Left-pad every row's KV to the longest row and stack on the batch axis."""
        lengths = [r.cache_len for r in reqs]
        longest = max(lengths)
        layers = []
        for i in range(len(reqs[0].cache)):
            pair = []
            for j in (0, 1):
                first = reqs[0].cache[i][j]
                padded = first.new_zeros((len(reqs), first.shape[1], longest, first.shape[3]))
                for row, r in enumerate(reqs):
                    padded[row, :, longest - lengths[row]:, :] = r.cache[i][j][0]
                pair.append(padded)
            layers.append(tuple(pair))
        return layers, lengths, longest

    def _decode_batch(self, reqs, emit) -> None:
        t0 = time.perf_counter()
        layers, lengths, longest = self._assemble(reqs)
        ids = torch.tensor([[r.last_token] for r in reqs], dtype=torch.long, device=self.device)
        pos = torch.tensor([[n] for n in lengths], dtype=torch.long, device=self.device)
        mask = torch.ones((len(reqs), longest + 1), dtype=torch.long, device=self.device)
        for row, n in enumerate(lengths):
            mask[row, : longest - n] = 0
        self.stats["assemble_us"] += int((time.perf_counter() - t0) * 1e6)

        logits, new_layers = self._forward(ids, pos, layers, mask)
        top = torch.topk(logits.float(), 2, dim=-1).values
        margins = (top[:, 0] - top[:, 1]).tolist()
        tokens = torch.argmax(logits, dim=-1).tolist()  # lowest ID wins an exact tie
        self.stats["batch_decode_forwards"] += 1
        self.stats["batch_decode_rows"] += len(reqs)

        if self.audit:
            for row, r in enumerate(reqs):
                alone, _ = self._solo(r, [r.last_token], lengths[row])
                best = torch.topk(alone[0].float(), 5).indices
                diff = (alone[0, best].float() - logits[row, best].float()).abs().max()
                self.audit_max_diff = max(self.audit_max_diff, float(diff))
                self.stats["audit_rows"] += 1
                self.stats["audit_argmax_flips"] += int(int(torch.argmax(alone[0])) != tokens[row])

        unsure = []
        for row, r in enumerate(reqs):
            if margins[row] <= self.config.margin_guard:
                unsure.append(r)  # keeps its old cache for the solo recompute
                continue
            start = longest - lengths[row]
            r.cache = [(k[row:row + 1, :, start:, :], v[row:row + 1, :, start:, :])
                       for k, v in new_layers]
            if self.trace is not None:
                self.trace.append((r.request_id, r.generated, "batched", margins[row]))
            self._commit(r, tokens[row], emit)
        # Confident rows are already emitted, so ready output is never held back.
        for r in unsure:
            self.stats["margin_fallbacks"] += 1
            self._decode_solo(r, emit)

    def _decode(self, reqs, emit) -> None:
        if self.config.batch_decode and len(reqs) > 1:
            self._decode_batch(reqs, emit)
        else:
            for r in reqs:
                self._decode_solo(r, emit)

    # ---------- one scheduler step ----------
    def step(self, arrivals, emit: Callable[[str, int], None]) -> None:
        for request in arrivals:
            self.waiting.append(self._new_request(request))
        while self.waiting and len(self.active) < self.max_active:
            self.active.append(self.waiting.popleft())

        decoders = [r for r in self.active if r.decoding]  # snapshot before prefill
        chunks = self.config.chunks_per_step
        if self.config.step_order == "decode_first":
            before = self.stats["margin_fallbacks"]
            self._decode(decoders, emit)
            # Never twice in a row, so prefill cannot starve.
            self._yielded = (self.config.yield_on_fallback and not self._yielded
                             and self.stats["margin_fallbacks"] > before)
            if self._yielded:
                chunks = 0
                self.stats["yielded_steps"] += 1
        for _ in range(chunks):
            self._prefill_one(emit)
        if self.config.step_order == "prefill_first":
            self._decode(decoders, emit)
        self.active = [r for r in self.active if not r.finished]
