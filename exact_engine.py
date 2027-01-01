"""Scheduler over LeanRunner: solo-shaped forwards, layer-sliced prefill, exact prefix reuse.

One step: (1) admit arrivals FIFO, (2) launch one decode per running stream, (3) launch a
bounded number of prefill layers, (4) emit each token as soon as the host has it.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass

import torch

from lean_forward import CHUNK, MAX_LEN, Forward, LeanRunner


@dataclass(frozen=True)
class ExactConfig:
    name: str
    graphs: bool = True
    # Prefill layers per step while any stream is decoding. A 128-token chunk is n_layers (28).
    slice_layers: int = 28
    prefix_cache: bool = True
    # Ops that may run as one multi-row kernel. Empty means every forward is solo-shaped.
    batch_ops: tuple = ()
    max_donors: int = 32


class Request:
    def __init__(self, rid, prompt, budget, order):
        self.rid, self.prompt, self.budget, self.order = rid, prompt, budget, order
        self.cursor = 0        # prompt tokens whose KV is in our cache
        self.generated = 0     # committed tokens
        self.kv = self.block = self.ids = self.token = self.job = None

    @property
    def decoding(self):
        return 0 < self.generated < self.budget


class ExactEngine:
    def __init__(self, context, config: ExactConfig, runner=None):
        self.config = config
        self.runner = runner or shared_runner(context.target, config.graphs, config.batch_ops)
        self.max_active = min(8, int(context.max_active))
        self.waiting, self.active, self.seen = deque(), [], set()
        self.stats = Counter()
        self.chunks = OrderedDict()   # prompt[:m] (m a multiple of 128) -> KV block holding it
        self.prompts = {}             # whole prompt -> (KV block, first token on device, as int)
        self.donors = deque()
        self.reads = deque()          # launched tokens the host has not read yet
        self.fences = deque()

    def has_work(self):
        return bool(self.waiting or self.active)

    # ---------- admission ----------
    def _accept(self, r):
        rid, prompt, budget = r["request_id"], r["prompt_ids"], r["output_tokens"]
        if not isinstance(rid, str) or not rid or rid in self.seen:
            raise ValueError(f"missing or duplicate request_id: {rid!r}")
        if not 1 <= len(prompt) <= 768 or not 1 <= budget <= 64:
            raise ValueError(f"{rid}: outside the published bounds")
        self.seen.add(rid)
        self.waiting.append(Request(rid, tuple(prompt), budget, len(self.seen)))

    def _admit(self):
        while self.waiting and len(self.active) < self.max_active:
            r = self.waiting.popleft()
            r.block, r.kv = self.runner.new_kv(min(MAX_LEN, len(r.prompt) + r.budget))
            r.ids = self._upload(r.prompt)
            self.active.append(r)

    def _upload(self, prompt):
        ids = torch.tensor([prompt], dtype=torch.long)
        if self.runner.cuda:  # pinned and asynchronous, so queued GPU work is not waited for
            return ids.pin_memory().to(self.runner.device, non_blocking=True)
        return ids.to(self.runner.device)

    # ---------- prefix reuse ----------
    def _reuse(self, r):
        """Copy the longest cached run of whole 128-token chunks. The reference would compute
        these same chunks from the same tokens, so the KV is identical, not merely close.
        The final chunk is always computed unless the entire prompt has been seen."""
        whole = self.prompts.get(r.prompt)
        if whole:
            m = len(r.prompt)
            block = whole[0]
        else:
            m = (len(r.prompt) - 1) // CHUNK * CHUNK
            while m > r.cursor and r.prompt[:m] not in self.chunks:
                m -= CHUNK
            if m <= r.cursor:
                return None
            block = self.chunks[r.prompt[:m]]
        r.block[..., r.cursor:m, :].copy_(block[..., r.cursor:m, :])
        self.stats["prefix_tokens_reused"] += m - r.cursor
        r.cursor = m
        return whole

    def _remember(self, r):
        """Register finished whole chunks of r. Oldest donors are dropped beyond the cap."""
        if self.config.prefix_cache and r.cursor % CHUNK == 0:
            key = r.prompt[:r.cursor]
            if key not in self.chunks:
                self.chunks[key] = r.block
                self._donate(self.chunks, key)

    def _donate(self, table, key):
        self.donors.append((table, key))
        while len(self.donors) > self.config.max_donors * 7:
            old, k = self.donors.popleft()
            old.pop(k, None)

    # ---------- launching ----------
    def _decode(self, rows, emit):
        self.stats["decode_rows"] += len(rows)
        if self.config.batch_ops and len(rows) > 1:
            starts = [len(r.prompt) + r.generated - 1 for r in rows]
            ids = torch.cat([r.token for r in rows]).unsqueeze(1)
            tokens = self.runner.decode_rows([r.kv for r in rows], ids, starts)
            self.stats["decode_forwards"] += 1
            for i, r in enumerate(rows):
                r.token = tokens[i:i + 1]
            self._read(rows, tokens)
            return
        for r in rows:
            f = Forward(r.kv, r.token.view(1, 1), len(r.prompt) + r.generated - 1, True)
            self.runner.advance(f)
            r.token = f.token
            self.stats["decode_forwards"] += 1
            self._read([r], f.token)
            self._drain(emit, block=False)

    def _prefill(self, layers, emit):
        while layers > 0:
            pending = [r for r in self.active if r.generated == 0 and r.token is None]
            if not pending:
                return
            r = min(pending, key=lambda r: (r.job is None, r.order))  # finish a started chunk first
            if r.job is None:
                if self.config.prefix_cache:
                    whole = self._reuse(r)
                    if whole:
                        r.token = whole[1]
                        self.stats["whole_prompt_hits"] += 1
                        self._commit(r, whole[2], emit)
                        continue
                end = min(r.cursor + CHUNK, len(r.prompt))
                r.job = Forward(r.kv, r.ids[:, r.cursor:end], r.cursor, end == len(r.prompt))
                self.stats["prefill_chunks"] += 1
            before = r.job.layer
            self.runner.advance(r.job, layers)
            layers -= max(1, r.job.layer - before)
            self.stats["prefill_slices"] += 1
            if r.job.done:
                r.cursor += r.job.n
                r.token = r.job.token
                r.job = None
                self._remember(r)
                if r.token is not None:
                    self._read([r], r.token)
        self._fence()

    # ---------- host side ----------
    def _read(self, rows, token):
        if not self.runner.cuda:
            self.reads.append((rows, token, None))
            return
        host = torch.empty(token.shape, dtype=token.dtype, pin_memory=True)
        host.copy_(token, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self.reads.append((rows, host, event))

    def _drain(self, emit, block=True):
        """Emit in launch order; with block=False only what has already arrived."""
        while self.reads:
            rows, host, event = self.reads[0]
            if event is not None:
                if not block and not event.query():
                    return
                event.synchronize()
            self.reads.popleft()
            for r, token in zip(rows, host.tolist()):
                self._commit(r, token, emit)

    def _fence(self):
        """Keep at most one prefill slice queued behind the running one, so arrivals are seen soon."""
        if self.runner.cuda:
            event = torch.cuda.Event()
            event.record()
            self.fences.append(event)
            while len(self.fences) > 2:
                self.fences.popleft().synchronize()

    def _commit(self, r, token, emit):
        r.generated += 1
        emit(r.rid, token)
        if r.generated == 1 and self.config.prefix_cache and r.prompt not in self.prompts:
            self.prompts[r.prompt] = (r.block, r.token, token)
            self._donate(self.prompts, r.prompt)

    @torch.inference_mode()
    def step(self, arrivals, emit):
        for a in arrivals:
            self._accept(a)
        self._admit()
        rows = [r for r in self.active if r.decoding]
        if rows:
            self._decode(rows, emit)
        self._prefill(self.config.slice_layers if rows else self.runner.n_layers, emit)
        self._drain(emit)
        self.active = [r for r in self.active if r.generated < r.budget]


_runners = {}


def shared_runner(model, graphs, batch_ops):
    """Weights views and compiled graphs only; no request state survives between engines."""
    key = (id(model), graphs, tuple(batch_ops))
    if key not in _runners:
        _runners[key] = LeanRunner(model, graphs, batch_ops)
    return _runners[key]
