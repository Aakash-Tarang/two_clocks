"""Qwen2 forward passes that run the reference's tensor operations without its overhead.

Exactness argument: a GPU kernel gives the same bits for the same inputs and the same
shapes. So every matmul and attention call here has the operand shapes that the reference
(one request per forward, 128-token prefill chunks, Transformers SDPA) would use. What is
removed is Python module dispatch, cache concatenation, mask building and, with CUDA
graphs, the launch cost of each small kernel. Attention stays outside the graphs because
its key length changes every step.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

CHUNK = 128
MAX_LEN = 768 + 64
OPS = ("norm", "q", "k", "v", "o", "gate", "up", "down", "head")


class Pieces:
    """CUDA graphs for one (rows, tokens) shape: piece i runs from attention i-1 to attention i."""

    def __init__(self, runner, rows, n):
        r = runner
        dev, dt = r.device, r.dtype
        self.ids = torch.zeros((rows, n), dtype=torch.long, device=dev)
        self.cos = torch.zeros((rows, 1, n, r.head_dim), dtype=dt, device=dev)
        self.sin = torch.zeros_like(self.cos)
        self.attn = torch.zeros((rows, n, r.heads * r.head_dim), dtype=dt, device=dev)
        self.graphs, self.qkv, self._keep = [], [], []
        pool = torch.cuda.graph_pool_handle()  # private: another shape's replay cannot clobber it
        h = None
        for i in range(r.n_layers + 1):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):  # capture needs PyTorch's side stream; replay does not
                h = r.embed(self.ids) if i == 0 else r.post(i - 1, h, self.attn)
                if i < r.n_layers:
                    self.qkv.append(r.pre(i, h, self.cos, self.sin))
                else:
                    self.token = r.head(h)
            self.graphs.append(g)
            self._keep.append(h)  # a live reference stops the pool from reusing h


class Forward:
    """One request's forward, resumable between layers."""
    __slots__ = ("kv", "ids", "start", "n", "want_token", "layer", "h", "attn", "token", "done")

    def __init__(self, kv, ids, start, want_token):
        self.kv, self.ids, self.start, self.want_token = kv, ids, start, want_token
        self.n = ids.shape[1]
        self.layer, self.h, self.attn, self.token, self.done = 0, None, None, None, False


class LeanRunner:
    def __init__(self, model, graphs=True, batch_ops=()):
        cfg = model.config
        if cfg.model_type != "qwen2" or cfg._attn_implementation != "sdpa":
            raise ValueError("LeanRunner reproduces the Qwen2 SDPA path only")
        self.model = model
        self.n_layers, self.heads = cfg.num_hidden_layers, cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.groups, self.eps = self.heads // self.kv_heads, cfg.rms_norm_eps
        body = model.model
        self.emb = body.embed_tokens.weight
        self.device, self.dtype = self.emb.device, self.emb.dtype
        self.cuda = self.device.type == "cuda"
        self.w = [(l.input_layernorm.weight,
                   l.self_attn.q_proj.weight, l.self_attn.q_proj.bias,
                   l.self_attn.k_proj.weight, l.self_attn.k_proj.bias,
                   l.self_attn.v_proj.weight, l.self_attn.v_proj.bias,
                   l.self_attn.o_proj.weight, l.post_attention_layernorm.weight,
                   l.mlp.gate_proj.weight, l.mlp.up_proj.weight, l.mlp.down_proj.weight)
                  for l in body.layers]
        self.norm_w, self.head_w = body.norm.weight, model.lm_head.weight
        self.batch_ops = frozenset(batch_ops)  # ops proven row-invariant on this GPU
        with torch.inference_mode():
            pos = torch.arange(MAX_LEN, device=self.device).unsqueeze(0)
            cos, sin = body.rotary_emb(self.emb[:1], pos)
            self.cos, self.sin = cos.unsqueeze(1), sin.unsqueeze(1)  # [1, 1, MAX_LEN, head_dim]
            self.causal = torch.ones((MAX_LEN, MAX_LEN), dtype=torch.bool, device=self.device).tril()
        self.pieces = {}
        self.graph_error = None
        if graphs and self.cuda:
            self._capture([(1, 1), (1, CHUNK)] + [(b, 1) for b in range(2, 9) if self.batch_ops])

    # ---------- the reference's operations ----------
    def _row(self, op, fn, x):
        """Run a multi-row op as one kernel only if it is known to be row-invariant."""
        if x.shape[0] == 1 or op in self.batch_ops:
            return fn(x)
        return torch.cat([fn(x[i:i + 1]) for i in range(x.shape[0])])

    def _norm(self, x, w):
        def fn(x):
            y = x.to(torch.float32)
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
            return w * y.to(x.dtype)
        return self._row("norm", fn, x)

    def _lin(self, op, x, w, b=None):
        return self._row(op, lambda t: F.linear(t, w, b), x)

    @staticmethod
    def _rotate(x, cos, sin):
        half = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin

    def embed(self, ids):
        return F.embedding(ids, self.emb)

    def pre(self, i, h, cos, sin):
        w = self.w[i]
        b, n, _ = h.shape
        x = self._norm(h, w[0])
        q = self._lin("q", x, w[1], w[2]).view(b, n, -1, self.head_dim).transpose(1, 2)
        k = self._lin("k", x, w[3], w[4]).view(b, n, -1, self.head_dim).transpose(1, 2)
        v = self._lin("v", x, w[5], w[6]).view(b, n, -1, self.head_dim).transpose(1, 2)
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin), v

    def sdpa(self, q, k, v, start, n):
        """One row. Same mask, is_causal and GQA choices as Transformers 5.15.1."""
        if n == 1 or start == 0:
            gqa = {"enable_gqa": True} if self.groups > 1 else {}
            out = F.scaled_dot_product_attention(q, k, v, is_causal=n > 1, scale=self.head_dim ** -0.5, **gqa)
        else:
            mask = self.causal[start:start + n, :start + n][None, None]
            if self.groups > 1:
                k, v = (t[:, :, None].expand(-1, -1, self.groups, -1, -1).flatten(1, 2) for t in (k, v))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.head_dim ** -0.5)
        return out.transpose(1, 2).reshape(1, n, -1)

    def post(self, i, h, attn):
        w = self.w[i]
        h = h + self._lin("o", attn, w[7])
        x = self._norm(h, w[8])
        x = F.silu(self._lin("gate", x, w[9])) * self._lin("up", x, w[10])
        return h + self._lin("down", x, w[11])

    def logits(self, h):
        return self._lin("head", self._norm(h, self.norm_w), self.head_w)[:, -1, :]

    def head(self, h):
        return torch.argmax(self.logits(h), dim=-1)  # the first (lowest) ID wins a tie

    # ---------- execution ----------
    def new_kv(self, length):
        """[layer, key/value, 1, kv_heads, length, head_dim] in one block, plus per-layer views."""
        block = torch.empty((self.n_layers, 2, 1, self.kv_heads, length, self.head_dim),
                            dtype=self.dtype, device=self.device)
        return block, [tuple(layer.unbind(0)) for layer in block.unbind(0)]

    def advance(self, f: Forward, layers=None):
        """Run up to `layers` more layers of `f`. Sets f.done, and f.token if a token is wanted."""
        last = self.n_layers
        stop = last if layers is None or f.n == 1 else min(last, f.layer + layers)
        s, n, e = f.start, f.n, f.start + f.n
        p = self.pieces.get((1, n))
        if f.layer == 0:
            if p:
                p.ids.copy_(f.ids)
                p.cos.copy_(self.cos[:, :, s:e])
                p.sin.copy_(self.sin[:, :, s:e])
            else:
                f.h = self.embed(f.ids)
        while f.layer < stop:
            i = f.layer
            if p:
                p.graphs[i].replay()
                q, k, v = p.qkv[i]
            else:
                if i:
                    f.h = self.post(i - 1, f.h, f.attn)
                q, k, v = self.pre(i, f.h, self.cos[:, :, s:e], self.sin[:, :, s:e])
            keys, values = f.kv[i]
            keys[:, :, s:e].copy_(k)
            values[:, :, s:e].copy_(v)
            f.layer += 1
            if f.layer == last and not f.want_token:
                f.done = True  # the KV is complete and nobody reads this chunk's logits
                return
            attn = self.sdpa(q, keys[:, :, :e], values[:, :, :e], s, n)
            if p:
                p.attn.copy_(attn)
            else:
                f.attn = attn
        if f.layer == last:
            if p:
                p.graphs[last].replay()
                f.token = p.token.clone()
            else:
                f.token = self.head(self.post(last - 1, f.h, f.attn))
            f.done = True

    def decode_rows(self, kvs, ids, starts):
        """One decode step for several rows. Attention is one kernel per row, with no padding."""
        b = len(kvs)
        p = self.pieces.get((b, 1))
        cos = torch.cat([self.cos[:, :, s:s + 1] for s in starts])
        sin = torch.cat([self.sin[:, :, s:s + 1] for s in starts])
        if p:
            p.ids.copy_(ids), p.cos.copy_(cos), p.sin.copy_(sin)
        else:
            h = self.embed(ids)
        for i in range(self.n_layers):
            if p:
                p.graphs[i].replay()
                q, k, v = p.qkv[i]
            else:
                if i:
                    h = self.post(i - 1, h, attn)
                q, k, v = self.pre(i, h, cos, sin)
            rows = []
            for j, s in enumerate(starts):
                keys, values = kvs[j][i]
                keys[:, :, s:s + 1].copy_(k[j:j + 1])
                values[:, :, s:s + 1].copy_(v[j:j + 1])
                rows.append(self.sdpa(q[j:j + 1], keys[:, :, :s + 1], values[:, :, :s + 1], s, 1))
            attn = torch.cat(rows)
            if p:
                p.attn.copy_(attn)
        if p:
            p.graphs[-1].replay()
            return p.token.clone()
        return self.head(self.post(self.n_layers - 1, h, attn))

    # ---------- graph capture ----------
    @torch.inference_mode()
    def _capture(self, shapes):
        """Capture, then prove each graph equal to the eager path. Any problem means no graphs."""
        try:
            for rows, n in shapes:
                kv, ids, eager = self._trial(rows, n)  # also creates cuBLAS workspaces before capture
                piece = Pieces(self, rows, n)
                self.pieces[(rows, n)] = piece
                kv2, _, graphed = self._trial(rows, n, ids)
                if not (torch.equal(eager, graphed) and all(torch.equal(a, b) for a, b in zip(kv, kv2))):
                    raise RuntimeError(f"graph {rows}x{n} differs from the eager path")
        except Exception as exc:  # correctness first: fall back to the eager path, and say so
            self.pieces.clear()
            self.graph_error = f"{type(exc).__name__}: {exc}"

    def _trial(self, rows, n, ids=None):
        if ids is None:
            gen = torch.Generator().manual_seed(rows * 1000 + n)
            ids = torch.randint(0, self.emb.shape[0], (rows, n), generator=gen).to(self.device)
        made = [self.new_kv(n) for _ in range(rows)]
        for block, _ in made:
            block.zero_()
        if rows == 1:
            f = Forward(made[0][1], ids, 0, True)
            self.advance(f)
            token = f.token
        else:
            token = self.decode_rows([m[1] for m in made], ids, [0] * rows)
        return [m[0] for m in made], ids, token
