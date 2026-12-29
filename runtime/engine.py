"""Layer-major extraction of final-position states and logit-margin gradients."""

import resource
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .model import Model
else:
    from model import Model


class Stream(Model):
    device = torch.device("cpu")

    def layer(self, i):
        # Read only this block from the safetensors shard. The remaining
        # checkpoint and all replay caches stay off the accelerator.
        if self.device.type == "cpu":
            self.ws[i] = self.block(i, cast=True)
        else:
            self.ws[i] = {
                name: tensor.to(device=self.device, dtype=torch.float32)
                for name, tensor in self.block(i, cast=False).items()
            }

    def emit(self, rows, last):
        emb = self.read("model.embed_tokens.weight" if self.tied else "lm_head.weight")
        ix = torch.tensor([r["choice"] for r in rows])
        features = self.norm(
            last, self.read("model.norm.weight").float().to(last.device)
        )
        delta = emb[ix[:, 0]].float() - emb[ix[:, 1]].float()
        return (features * delta.to(last.device)).sum(-1)


def advance(m, i, x, pos, past=None, mask=None):
    """Reuse a shared prompt cache and replay only the final token in reverse."""
    w = m.ws[i]
    b, t = x.shape[:2]
    norm = m.norm
    h = norm(x, w["input_layernorm"])

    def proj(s, n):
        z = F.linear(h, w[s + "_proj"], w.get(s + "_proj.bias")).view(b, t, n, m.d)
        return norm(z, w[s + "_norm"]) if s + "_norm" in w else z

    q = proj("q", m.H)
    k = proj("k", m.K)
    v = proj("v", m.K)
    c, s = (m.c, m.s)
    c = c[0][pos]
    s = s[0][pos]

    def rot(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * c - b * s, a * s + b * c), -1)

    q = rot(q)
    k = rot(k)
    savekv = (k, v)
    # A list denotes reverse replay. Reuse all earlier keys without gradient tracking.
    if isinstance(past, list):
        kv = past + [savekv]
        q_ = q.view(b, m.K, m.H // m.K, m.d)

        def product(k):
            if k.shape[0] == 1:
                return torch.einsum("bkgd,tkd->bkgt", q_, k[0])
            return q_ @ k.transpose(1, 2).transpose(-1, -2)

        logits = torch.cat([product(ks) for ks, _ in kv], dim=-1) * m.scale
        attw = logits.masked_fill(~mask, -torch.inf).softmax(-1)
        chunks = attw.split([ks.shape[1] for ks, _ in kv], dim=-1)

        def values(a, v):
            if v.shape[0] == 1:
                return torch.einsum("bkgt,tkd->bkgd", a, v[0])
            return a @ v.transpose(1, 2)

        att = sum(
            (values(a, vs) for a, (_, vs) in zip(chunks, kv, strict=False))
        ).reshape(b, m.H, 1, m.d)
    else:
        if past is not None:
            k = torch.cat((past[0].expand(b, -1, -1, -1), k), 1)
            v = torch.cat((past[1].expand(b, -1, -1, -1), v), 1)

        def heads(z):
            return z.repeat_interleave(m.H // m.K, 2).transpose(1, 2)

        att = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            heads(k),
            heads(v),
            attn_mask=mask,
            is_causal=past is None,
            scale=m.scale,
        )
    a = F.linear(att.transpose(1, 2).reshape(b, t, -1), w["o_proj"])
    x = x + a
    h = norm(x, w["post_attention_layernorm"])
    z = F.linear(h, w["mlp.gate_proj"])
    z = F.silu(z)
    u = F.linear(z * F.linear(h, w["mlp.up_proj"]), w["mlp.down_proj"])
    return (x + u, savekv)


def peak():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


class Batch:
    def __init__(self, ii, rows, pre, src):
        self.ii = torch.tensor(ii)
        self.pre = pre
        vs = [rows[i]["suffix"] for i in ii]
        n = max(map(len, vs))
        a = pre.numel()
        self.z = src[torch.tensor([v + [0] * (n - len(v)) for v in vs])].float()
        self.pos = torch.arange(a, a + n)[None]
        self.mask = torch.arange(a + n)[None, :] <= self.pos.T
        self.ix = torch.arange(len(ii))
        self.ends = torch.tensor(list(map(len, vs))) - 1
        self.lastpos = (a + self.ends)[:, None]
        self.keep = torch.cat(
            [
                torch.arange(a + n)[None, :] < self.lastpos,
                torch.ones(len(ii), 1, dtype=torch.bool),
            ],
            1,
        )[:, None, None, :]
        self.kvs = []

    def last(self):
        return self.z[self.ix, self.ends]


def forward(key, rows, destination, workers=8, cap=550, source_dir=None, device="cpu"):
    """Batch by prefix and suffix length, then differentiate the yes/no margin."""
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Reference calibration expects cpu, cuda or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA calibration requested but CUDA is unavailable.")
    if workers < 1 or cap < 1:
        raise ValueError("workers and cap must be positive")
    if len(rows) != 96 * 8:
        raise ValueError("Expected 96 questions in 8 languages")
    t = time.monotonic()
    m = Stream(key, source_dir=source_dir)
    m.device = device
    m.c = m.c.to(device)
    m.s = m.s.to(device)
    L = m.L
    gpre = defaultdict(list)
    for i, row in enumerate(rows):
        gpre[tuple(row["prefix"])].append(i)
    emb = m.read("model.embed_tokens.weight")
    prefixes = {}
    batches = []
    for pre, j in gpre.items():
        ix = sorted(j, key=lambda ix: len(rows[ix]["suffix"]), reverse=True)
        tokens = torch.tensor(pre)
        prefixes[pre] = emb[tokens][None].float()
        while ix:
            n = len(rows[ix[0]]["suffix"])
            b = min(len(ix), max(2, cap // n))
            while b > 2 and n - len(rows[ix[b - 1]]["suffix"]) > max(3, n // 10):
                b -= 1
            obj = Batch(ix[:b], rows, tokens, emb)
            obj.key = pre
            batches.append(obj)
            ix = ix[b:]
    del emb
    batches.sort(key=lambda b: -b.z.numel())
    h = torch.empty((len(rows), L + 1, m.D))
    for b in batches:
        h[b.ii, 0] = b.last()
    print(
        key,
        "rows",
        len(rows),
        "batches",
        len(batches),
        "active",
        sum(b.z.numel() // m.D for b in batches),
        "MB",
        peak(),
        file=sys.stderr,
        flush=True,
    )
    prefkv = []

    def transfer(pair, target):
        return tuple(x.to(target) for x in pair)

    def prep(pre):
        z = prefixes[pre].to(device)
        pos = torch.arange(len(pre), device=device)[None]
        z, kv = advance(m, i, z, pos)
        prefixes[pre] = z.cpu()
        return (pre, kv)

    def work(b):
        z, kv = advance(
            m, i, b.z.to(device), b.pos.to(device), shared[b.key], b.mask.to(device)
        )
        b.z = z.cpu()
        b.kvs.append(transfer(kv, "cpu"))
        h[b.ii, i + 1] = b.last()

    def rev(b):
        # By causality, earlier positions cannot depend on the last token.
        x = h[b.ii, i, None, :].to(device).requires_grad_()
        p = [shared[b.key], transfer(b.kvs.pop(), device)]
        y, _ = advance(m, i, x, b.lastpos.to(device), p, b.keep.to(device))
        dx = torch.autograd.grad(y, x, g[b.ii, i + 1, None, :].to(device))[0]
        g[b.ii, i] = dx[:, 0].cpu()
        return (y.detach()[:, 0].cpu() - h[b.ii, i + 1]).abs().max().item()

    # CUDA parallelizes the token matrix inside each batch. Dispatch one
    # batch at a time to avoid multiplying the temporary device footprint.
    with ThreadPoolExecutor(workers) as pool:
        dispatch = pool.map if device.type == "cpu" else map
        for i in range(L):
            m.layer(i)
            shared = dict(dispatch(prep, prefixes))
            list(dispatch(work, batches))
            prefkv.append({p: transfer(kv, "cpu") for p, kv in shared.items()})
            shared.clear()
            m.ws[i] = None
            print(
                key,
                "fwd",
                i + 1,
                round(time.monotonic() - t, 1),
                peak(),
                file=sys.stderr,
                flush=True,
            )
        leaf = h[:, -1].contiguous().to(device).requires_grad_()
        scores = m.emit(rows, leaf)
        g = torch.empty_like(h)
        g[:, -1] = torch.autograd.grad(scores.sum(), leaf)[0].cpu()
        del scores, leaf
        err = []
        for i in reversed(range(L)):
            m.layer(i)
            shared = {p: transfer(kv, device) for p, kv in prefkv.pop().items()}
            err.append(max(dispatch(rev, batches)))
            shared.clear()
            m.ws[i] = None
            if i % 4 == 0:
                print(
                    key,
                    "rev",
                    i + 1,
                    round(time.monotonic() - t, 1),
                    peak(),
                    "max state drift",
                    err[-1],
                    file=sys.stderr,
                    flush=True,
                )
        shape = (96, 8, L + 1, m.D)
    if not torch.isfinite(g).all() or not torch.isfinite(h).all():
        raise ValueError("Nonfinite states or gradients")
    np.savez(destination, h=h.numpy().reshape(shape), g=g.numpy().reshape(shape))
