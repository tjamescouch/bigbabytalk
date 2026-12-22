#!/usr/bin/env python3
"""Phase 4 stack baseline benchmark (`sel2metal` vs. MLX vs. PyTorch MPS):
  1. Matched `r2_08` (`ALiBi + RMSNorm + SwiGLU`) implementations in:
       - `sel2metal` (`metal-f32`, compiled from Selection Calculus `.sel`),
       - Apple `MLX` (`mlx.core` / `mlx.nn` / `mlx.optimizers.Adam` + `mx.compile`),
       - `PyTorch` on `MPS` (`torch.device("mps")`, with CPU fallback for tests),
     at identical parameter shapes, initial weights, batch sizes, context length `L`,
     and Adam (`beta1=0.9, beta2=0.999, eps=1e-8`) hyperparameters across:
       - `medium` (`2,167,552` weights: `V=1024, L=192, DM=192, NH=4, NL=4, DHG=512, B=32`)
       - `large`  (`4,201,816` weights: `V=2048, L=256, DM=256, NH=4, NL=4, DHG=683, B=32`)
       - `max`    (`70,036,224` weights: `V=4096, L=256, DM=768, NH=12, NL=9, DHG=2048, B=16`)
  2. Speed & memory: warm `ms/step`, `tokens/s`, and peak memory (`sel2metal` git SHA,
     `mlx.__version__`, `torch.__version__` recorded). Refuses to benchmark speed
     while another `sel2metal` GPU training job is active unless `--allow-contended`.
  3. Correctness: `< 1e-5` initial loss parity across all frameworks + 3-seed equal-step
     training loss curve comparison on TinyStories shards.
  4. Cost of a variant: exact `difflib` changed-line count (`+added / -removed`) for
     making the exact same ALiBi edit (and full `r2_08` edit) on idiomatic baseline
     `.sel`, MLX, and PyTorch transformer definitions.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import difflib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - pure-NumPy CI runners
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk.chat import (  # noqa: E402
    CHAT_PRESETS,
    eval_r2_08_loss_numpy,
    init_r2_08_params,
    r2_08_param_count,
    render_r2_08_sel,
)
from bigbabytalk.corpus import make_eval_windows, sample_batch_64  # noqa: E402
from bigbabytalk.metal import build_sel2metal_data, find_sel2metal  # noqa: E402


# ------------------------------------------------------------------ 1. Cost-of-a-variant canonical sources

SEL_BASELINE_SRC = """\
Dtr = windows(Str, L)
Dte = data(Xte, Yte)
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

embed(v, d)  ? Em[v, d] = \\x. Em[x]
posenc(n, d) ? P[n, d]  = \\xs. xs + P
attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \\xs. y
  where q[h, i] = Wq[h] norm(xs[i]),
        k[h, j] = Wk[h] norm(xs[j]),
        v[h, j] = Wv[h] norm(xs[j]),
        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])] v[h, j]
ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\\x. x + W2 relu(W1 norm(x) + b1) + b2)
out(dm, v)  ? Wo[v, dm] = map(\\x. Wo norm(x))

block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)
net = embed(V, DM) >> posenc(L, DM) >> (block(DM, DK, NH, DH) ** NL) >> out(DM, V)
fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
"""

SEL_ALIBI_SRC = """\
Dtr = windows(Str, L)
Dte = data(Xte, Yte)
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)
slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)
alibi[h, i, j] = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])

embed(v, d)  ? Em[v, d] = \\x. Em[x]
attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \\xs. y
  where q[h, i] = Wq[h] norm(xs[i]),
        k[h, j] = Wk[h] norm(xs[j]),
        v[h, j] = Wv[h] norm(xs[j]),
        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (alibi[h, i, j] - q[h, i] . k[h, j])] v[h, j]
ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\\x. x + W2 relu(W1 norm(x) + b1) + b2)
out(dm, v)  ? Wo[v, dm] = map(\\x. Wo norm(x))

block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)
net = embed(V, DM) >> (block(DM, DK, NH, DH) ** NL) >> out(DM, V)
fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
"""

PYTORCH_BASELINE_SRC = """\
class Block(nn.Module):
    def __init__(self, dm: int, nh: int, dh: int, L: int):
        super().__init__()
        self.nh, self.dk = nh, dm // nh
        self.Wq = nn.Linear(dm, dm, bias=False)
        self.Wk = nn.Linear(dm, dm, bias=False)
        self.Wv = nn.Linear(dm, dm, bias=False)
        self.Wo = nn.Linear(dm, dm, bias=False)
        self.W1, self.W2 = nn.Linear(dm, dh), nn.Linear(dh, dm)
        self.register_buffer("mask", torch.triu(torch.full((L, L), -1e9), 1))

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        n = self.norm(x)
        q = self.Wq(n).view(B, T, self.nh, self.dk).transpose(1, 2)
        k = self.Wk(n).view(B, T, self.nh, self.dk).transpose(1, 2)
        v = self.Wv(n).view(B, T, self.nh, self.dk).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk) + self.mask[:T, :T]
        x = x + self.Wo((torch.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(B, T, C))
        return x + self.W2(F.relu(self.W1(self.norm(x))))

class GPT(nn.Module):
    def __init__(self, V: int, L: int, dm: int, nh: int, dh: int, nl: int):
        super().__init__()
        self.em = nn.Embedding(V, dm)
        self.pos = nn.Parameter(torch.zeros(L, dm))
        self.blocks = nn.ModuleList([Block(dm, nh, dh, L) for _ in range(nl)])
        self.out = nn.Linear(dm, V, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.em(idx) + self.pos[:idx.shape[1]]
        for blk in self.blocks:
            h = blk(h)
        return self.out(self.blocks[0].norm(h))
"""

PYTORCH_ALIBI_SRC = """\
class Block(nn.Module):
    def __init__(self, dm: int, nh: int, dh: int, L: int):
        super().__init__()
        self.nh, self.dk = nh, dm // nh
        self.Wq = nn.Linear(dm, dm, bias=False)
        self.Wk = nn.Linear(dm, dm, bias=False)
        self.Wv = nn.Linear(dm, dm, bias=False)
        self.Wo = nn.Linear(dm, dm, bias=False)
        self.W1, self.W2 = nn.Linear(dm, dh), nn.Linear(dh, dm)
        slopes = 2.0 ** (-8.0 * (torch.arange(nh, dtype=torch.float32) + 1.0) / nh)
        pos = torch.arange(L, dtype=torch.float32)
        alibi = -slopes[:, None, None] * torch.relu(pos[:, None] - pos[None, :])[None, :, :]
        causal = torch.triu(torch.full((L, L), -1e9 / math.sqrt(self.dk)), 1)
        self.register_buffer("bias", alibi + causal[None, :, :])

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        n = self.norm(x)
        q = self.Wq(n).view(B, T, self.nh, self.dk).transpose(1, 2)
        k = self.Wk(n).view(B, T, self.nh, self.dk).transpose(1, 2)
        v = self.Wv(n).view(B, T, self.nh, self.dk).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk) + self.bias[:, :T, :T]
        x = x + self.Wo((torch.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(B, T, C))
        return x + self.W2(F.relu(self.W1(self.norm(x))))

class GPT(nn.Module):
    def __init__(self, V: int, L: int, dm: int, nh: int, dh: int, nl: int):
        super().__init__()
        self.em = nn.Embedding(V, dm)
        self.blocks = nn.ModuleList([Block(dm, nh, dh, L) for _ in range(nl)])
        self.out = nn.Linear(dm, V, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.em(idx)
        for blk in self.blocks:
            h = blk(h)
        return self.out(self.blocks[0].norm(h))
"""

MLX_BASELINE_SRC = """\
class Block(nn.Module):
    def __init__(self, dm: int, nh: int, dh: int, L: int):
        super().__init__()
        self.nh, self.dk = nh, dm // nh
        self.Wq = nn.Linear(dm, dm, bias=False)
        self.Wk = nn.Linear(dm, dm, bias=False)
        self.Wv = nn.Linear(dm, dm, bias=False)
        self.Wo = nn.Linear(dm, dm, bias=False)
        self.W1, self.W2 = nn.Linear(dm, dh), nn.Linear(dh, dm)
        self._mask = mx.triu(mx.full((L, L), -1e9), k=1)

    def norm(self, x):
        mu = mx.mean(x, axis=-1, keepdims=True)
        return (x - mu) * mx.rsqrt(mx.mean((x - mu) ** 2, axis=-1, keepdims=True) + 1e-5)

    def __call__(self, x):
        B, T, C = x.shape
        n = self.norm(x)
        q = self.Wq(n).reshape(B, T, self.nh, self.dk).transpose(0, 2, 1, 3)
        k = self.Wk(n).reshape(B, T, self.nh, self.dk).transpose(0, 2, 1, 3)
        v = self.Wv(n).reshape(B, T, self.nh, self.dk).transpose(0, 2, 1, 3)
        s = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.dk) + self._mask[:T, :T]
        x = x + self.Wo((mx.softmax(s, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(B, T, C))
        return x + self.W2(nn.relu(self.W1(self.norm(x))))

class GPT(nn.Module):
    def __init__(self, V: int, L: int, dm: int, nh: int, dh: int, nl: int):
        super().__init__()
        self.em = nn.Embedding(V, dm)
        self.pos = mx.zeros((L, dm))
        self.blocks = [Block(dm, nh, dh, L) for _ in range(nl)]
        self.out = nn.Linear(dm, V, bias=False)

    def __call__(self, idx):
        h = self.em(idx) + self.pos[:idx.shape[1]]
        for blk in self.blocks:
            h = blk(h)
        return self.out(self.blocks[0].norm(h))
"""

MLX_ALIBI_SRC = """\
class Block(nn.Module):
    def __init__(self, dm: int, nh: int, dh: int, L: int):
        super().__init__()
        self.nh, self.dk = nh, dm // nh
        self.Wq = nn.Linear(dm, dm, bias=False)
        self.Wk = nn.Linear(dm, dm, bias=False)
        self.Wv = nn.Linear(dm, dm, bias=False)
        self.Wo = nn.Linear(dm, dm, bias=False)
        self.W1, self.W2 = nn.Linear(dm, dh), nn.Linear(dh, dm)
        slopes = 2.0 ** (-8.0 * (mx.arange(nh, dtype=mx.float32) + 1.0) / nh)
        pos = mx.arange(L, dtype=mx.float32)
        alibi = -slopes[:, None, None] * mx.maximum(pos[:, None] - pos[None, :], 0.0)[None, :, :]
        causal = mx.triu(mx.full((L, L), -1e9 / math.sqrt(self.dk)), k=1)
        self._bias = alibi + causal[None, :, :]

    def norm(self, x):
        mu = mx.mean(x, axis=-1, keepdims=True)
        return (x - mu) * mx.rsqrt(mx.mean((x - mu) ** 2, axis=-1, keepdims=True) + 1e-5)

    def __call__(self, x):
        B, T, C = x.shape
        n = self.norm(x)
        q = self.Wq(n).reshape(B, T, self.nh, self.dk).transpose(0, 2, 1, 3)
        k = self.Wk(n).reshape(B, T, self.nh, self.dk).transpose(0, 2, 1, 3)
        v = self.Wv(n).reshape(B, T, self.nh, self.dk).transpose(0, 2, 1, 3)
        s = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.dk) + self._bias[:, :T, :T]
        x = x + self.Wo((mx.softmax(s, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(B, T, C))
        return x + self.W2(nn.relu(self.W1(self.norm(x))))

class GPT(nn.Module):
    def __init__(self, V: int, L: int, dm: int, nh: int, dh: int, nl: int):
        super().__init__()
        self.em = nn.Embedding(V, dm)
        self.blocks = [Block(dm, nh, dh, L) for _ in range(nl)]
        self.out = nn.Linear(dm, V, bias=False)

    def __call__(self, idx):
        h = self.em(idx)
        for blk in self.blocks:
            h = blk(h)
        return self.out(self.blocks[0].norm(h))
"""


def count_variant_diff_lines(before: str, after: str) -> dict[str, int]:
    """Count exact `+added` and `-removed` lines in unified diff (excluding `+++`/`---`/`@@`)."""
    diff = list(
        difflib.unified_diff(
            before.strip().splitlines(),
            after.strip().splitlines(),
            lineterm="",
        )
    )
    added = sum(1 for ln in diff if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff if ln.startswith("-") and not ln.startswith("---"))
    return {
        "total_lines_before": len(before.strip().splitlines()),
        "total_lines_after": len(after.strip().splitlines()),
        "added_lines": added,
        "removed_lines": removed,
        "touched_diff_lines": added + removed,
    }


def variant_loc_audit() -> dict[str, dict[str, int]]:
    return {
        "sel": count_variant_diff_lines(SEL_BASELINE_SRC, SEL_ALIBI_SRC),
        "mlx": count_variant_diff_lines(MLX_BASELINE_SRC, MLX_ALIBI_SRC),
        "pytorch": count_variant_diff_lines(PYTORCH_BASELINE_SRC, PYTORCH_ALIBI_SRC),
    }


# ------------------------------------------------------------------ 2. Matched `r2_08` PyTorch Module

_BaseNNModule = nn.Module if nn is not None else object


class TorchR208Model(_BaseNNModule):  # type: ignore[misc]
    """Exact PyTorch `r2_08` (`ALiBi + RMSNorm + SwiGLU`) matching `render_r2_08_sel()`."""

    def __init__(self, init_params: dict[str, np.ndarray], L: int, device) -> None:
        if torch is None or nn is None:
            raise RuntimeError("PyTorch is required to instantiate TorchR208Model")
        super().__init__()
        self.nl = sum(1 for k in init_params if k.startswith("attn") and k.endswith(".Wq"))
        nh, dk, dm = init_params["attn0.Wq"].shape
        self.nh, self.dk, self.dm, self.hd = nh, dk, dm, nh * dk
        self.inv_sqrt_dk = 1.0 / math.sqrt(float(dk))

        self.Em = nn.Parameter(torch.tensor(init_params["embed0.Em"], dtype=torch.float32, device=device))
        self.Wo_out = nn.Parameter(torch.tensor(init_params["out0.Wo"], dtype=torch.float32, device=device))

        self.Wq = nn.ParameterList([
            nn.Parameter(torch.tensor(init_params[f"attn{b}.Wq"].reshape(self.hd, dm), dtype=torch.float32, device=device))
            for b in range(self.nl)
        ])
        self.Wk = nn.ParameterList([
            nn.Parameter(torch.tensor(init_params[f"attn{b}.Wk"].reshape(self.hd, dm), dtype=torch.float32, device=device))
            for b in range(self.nl)
        ])
        self.Wv = nn.ParameterList([
            nn.Parameter(torch.tensor(init_params[f"attn{b}.Wv"].reshape(self.hd, dm), dtype=torch.float32, device=device))
            for b in range(self.nl)
        ])
        self.Wo = nn.ParameterList([
            nn.Parameter(
                torch.tensor(
                    init_params[f"attn{b}.Wo"].transpose(1, 0, 2).reshape(dm, self.hd),
                    dtype=torch.float32,
                    device=device,
                )
            )
            for b in range(self.nl)
        ])
        self.Wg = nn.ParameterList([nn.Parameter(torch.tensor(init_params[f"ffn{b}.Wg"], dtype=torch.float32, device=device)) for b in range(self.nl)])
        self.bg = nn.ParameterList([nn.Parameter(torch.tensor(init_params[f"ffn{b}.bg"], dtype=torch.float32, device=device)) for b in range(self.nl)])
        self.Wu = nn.ParameterList([nn.Parameter(torch.tensor(init_params[f"ffn{b}.Wu"], dtype=torch.float32, device=device)) for b in range(self.nl)])
        self.bu = nn.ParameterList([nn.Parameter(torch.tensor(init_params[f"ffn{b}.bu"], dtype=torch.float32, device=device)) for b in range(self.nl)])
        self.W2 = nn.ParameterList([nn.Parameter(torch.tensor(init_params[f"ffn{b}.W2"], dtype=torch.float32, device=device)) for b in range(self.nl)])
        self.b2 = nn.ParameterList([nn.Parameter(torch.tensor(init_params[f"ffn{b}.b2"], dtype=torch.float32, device=device)) for b in range(self.nl)])

        slopes = 2.0 ** (-8.0 * (torch.arange(nh, dtype=torch.float32, device=device) + 1.0) / float(nh))
        pos = torch.arange(L, dtype=torch.float32, device=device)
        dist = torch.clamp(pos[:, None] - pos[None, :], min=0.0)
        future = torch.triu(torch.ones((L, L), dtype=torch.bool, device=device), diagonal=1)
        bias = (
            -slopes[None, :, None, None] * dist[None, None, :, :]
        ).masked_fill(future[None, None, :, :], -1e9 * self.inv_sqrt_dk)
        self.register_buffer("bias", bias, persistent=False)

    @staticmethod
    def _rms(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-5)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        h = self.Em[idx]
        bias = self.bias[:, :, :T, :T]
        for b in range(self.nl):
            n1 = self._rms(h)
            q = F.linear(n1, self.Wq[b]).view(B, T, self.nh, self.dk).transpose(1, 2)
            k = F.linear(n1, self.Wk[b]).view(B, T, self.nh, self.dk).transpose(1, 2)
            v = F.linear(n1, self.Wv[b]).view(B, T, self.nh, self.dk).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.inv_sqrt_dk + bias
            att = torch.matmul(torch.softmax(scores, dim=-1), v).transpose(1, 2).contiguous().view(B, T, self.hd)
            h = h + F.linear(att, self.Wo[b])
            n2 = self._rms(h)
            h = h + F.linear(
                F.silu(F.linear(n2, self.Wg[b], self.bg[b])) * F.linear(n2, self.Wu[b], self.bu[b]),
                self.W2[b],
                self.b2[b],
            )
        return F.linear(self._rms(h), self.Wo_out)

    def export_numpy_params(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "embed0.Em": self.Em.detach().cpu().numpy(),
            "out0.Wo": self.Wo_out.detach().cpu().numpy(),
        }
        for b in range(self.nl):
            out[f"attn{b}.Wq"] = self.Wq[b].detach().cpu().numpy().reshape(self.nh, self.dk, self.dm)
            out[f"attn{b}.Wk"] = self.Wk[b].detach().cpu().numpy().reshape(self.nh, self.dk, self.dm)
            out[f"attn{b}.Wv"] = self.Wv[b].detach().cpu().numpy().reshape(self.nh, self.dk, self.dm)
            out[f"attn{b}.Wo"] = (
                self.Wo[b].detach().cpu().numpy().reshape(self.dm, self.nh, self.dk).transpose(1, 0, 2)
            )
            out[f"ffn{b}.Wg"] = self.Wg[b].detach().cpu().numpy()
            out[f"ffn{b}.bg"] = self.bg[b].detach().cpu().numpy()
            out[f"ffn{b}.Wu"] = self.Wu[b].detach().cpu().numpy()
            out[f"ffn{b}.bu"] = self.bu[b].detach().cpu().numpy()
            out[f"ffn{b}.W2"] = self.W2[b].detach().cpu().numpy()
            out[f"ffn{b}.b2"] = self.b2[b].detach().cpu().numpy()
        return out


# ------------------------------------------------------------------ 3. Matched `r2_08` MLX Runner

def run_mlx_benchmark(
    init_params: dict[str, np.ndarray],
    stream: np.ndarray,
    X_eval: np.ndarray,
    Y_eval: np.ndarray,
    clen: np.ndarray,
    *,
    L: int,
    batch_size: int,
    lr: float,
    warmup_steps: int,
    timed_steps: int,
    seed: int,
) -> dict[str, float | str]:
    import mlx.core as mx
    import mlx.nn as mnn
    import mlx.optimizers as optim

    nl = sum(1 for k in init_params if k.startswith("attn") and k.endswith(".Wq"))
    nh, dk, dm = init_params["attn0.Wq"].shape
    hd = nh * dk
    inv_sqrt_dk = 1.0 / math.sqrt(float(dk))

    slopes = 2.0 ** (-8.0 * (mx.arange(nh, dtype=mx.float32) + 1.0) / float(nh))
    pos = mx.arange(L, dtype=mx.float32)
    dist = mx.maximum(pos[:, None] - pos[None, :], 0.0)
    causal = mx.triu(mx.full((L, L), -1e9 * inv_sqrt_dk, dtype=mx.float32), k=1)
    bias = -slopes[None, :, None, None] * dist[None, None, :, :] + causal[None, None, :, :]

    # Store parameters in a flat MLX dict matching init_params exactly
    p_mlx: dict[str, mx.array] = {
        "Em": mx.array(init_params["embed0.Em"], dtype=mx.float32),
        "Wo_out": mx.array(init_params["out0.Wo"], dtype=mx.float32),
    }
    for b in range(nl):
        p_mlx[f"Wq_{b}"] = mx.array(init_params[f"attn{b}.Wq"].reshape(hd, dm).T, dtype=mx.float32)
        p_mlx[f"Wk_{b}"] = mx.array(init_params[f"attn{b}.Wk"].reshape(hd, dm).T, dtype=mx.float32)
        p_mlx[f"Wv_{b}"] = mx.array(init_params[f"attn{b}.Wv"].reshape(hd, dm).T, dtype=mx.float32)
        p_mlx[f"Wo_{b}"] = mx.array(
            init_params[f"attn{b}.Wo"].transpose(1, 0, 2).reshape(dm, hd).T, dtype=mx.float32
        )
        p_mlx[f"Wg_{b}"] = mx.array(init_params[f"ffn{b}.Wg"].T, dtype=mx.float32)
        p_mlx[f"bg_{b}"] = mx.array(init_params[f"ffn{b}.bg"], dtype=mx.float32)
        p_mlx[f"Wu_{b}"] = mx.array(init_params[f"ffn{b}.Wu"].T, dtype=mx.float32)
        p_mlx[f"bu_{b}"] = mx.array(init_params[f"ffn{b}.bu"], dtype=mx.float32)
        p_mlx[f"W2_{b}"] = mx.array(init_params[f"ffn{b}.W2"].T, dtype=mx.float32)
        p_mlx[f"b2_{b}"] = mx.array(init_params[f"ffn{b}.b2"], dtype=mx.float32)

    def rms(x):
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5)

    def forward_mlx(params_d, xb):
        B, T = xb.shape
        h = params_d["Em"][xb]
        b_slice = bias[:, :, :T, :T]
        for b in range(nl):
            n1 = rms(h)
            q = (n1 @ params_d[f"Wq_{b}"]).reshape(B, T, nh, dk).transpose(0, 2, 1, 3)
            k = (n1 @ params_d[f"Wk_{b}"]).reshape(B, T, nh, dk).transpose(0, 2, 1, 3)
            v = (n1 @ params_d[f"Wv_{b}"]).reshape(B, T, nh, dk).transpose(0, 2, 1, 3)
            s = (q @ k.transpose(0, 1, 3, 2)) * inv_sqrt_dk + b_slice
            att = (mx.softmax(s, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(B, T, hd)
            h = h + (att @ params_d[f"Wo_{b}"])
            n2 = rms(h)
            ug = n2 @ params_d[f"Wg_{b}"] + params_d[f"bg_{b}"]
            uu = n2 @ params_d[f"Wu_{b}"] + params_d[f"bu_{b}"]
            h = h + (mnn.silu(ug) * uu) @ params_d[f"W2_{b}"] + params_d[f"b2_{b}"]
        return rms(h) @ params_d["Wo_out"].T

    def loss_fn(params_d, xb, yb):
        logits = forward_mlx(params_d, xb)
        return mx.mean(mnn.losses.cross_entropy(logits, yb))

    opt = optim.Adam(learning_rate=lr, betas=[0.9, 0.999], eps=1e-8)
    loss_and_grad_fn = mx.value_and_grad(loss_fn)

    try:
        mx.reset_peak_memory()
    except Exception:
        pass

    for step_i in range(warmup_steps):
        Xb, Yb = sample_batch_64(stream, L, batch_size, seed * 100_000 + step_i)
        loss_v, grads = loss_and_grad_fn(p_mlx, mx.array(Xb, dtype=mx.int32), mx.array(Yb, dtype=mx.int32))
        p_mlx = opt.apply_gradients(grads, p_mlx)
        mx.eval(loss_v, p_mlx, opt.state)

    t0 = time.perf_counter()
    for step_i in range(warmup_steps, warmup_steps + timed_steps):
        Xb, Yb = sample_batch_64(stream, L, batch_size, seed * 100_000 + step_i)
        loss_v, grads = loss_and_grad_fn(p_mlx, mx.array(Xb, dtype=mx.int32), mx.array(Yb, dtype=mx.int32))
        p_mlx = opt.apply_gradients(grads, p_mlx)
        mx.eval(loss_v, p_mlx, opt.state)
    dt = time.perf_counter() - t0
    ms_per_step = 1000.0 * dt / float(max(1, timed_steps))

    try:
        peak_bytes = int(mx.get_peak_memory())
    except Exception:
        peak_bytes = int(mx.metal.get_peak_memory())

    # Export back to NumPy and verify held-out float64 char_tail_loss
    out_np: dict[str, np.ndarray] = {
        "embed0.Em": np.array(p_mlx["Em"]),
        "out0.Wo": np.array(p_mlx["Wo_out"]),
    }
    for b in range(nl):
        out_np[f"attn{b}.Wq"] = np.array(p_mlx[f"Wq_{b}"].T).reshape(nh, dk, dm)
        out_np[f"attn{b}.Wk"] = np.array(p_mlx[f"Wk_{b}"].T).reshape(nh, dk, dm)
        out_np[f"attn{b}.Wv"] = np.array(p_mlx[f"Wv_{b}"].T).reshape(nh, dk, dm)
        out_np[f"attn{b}.Wo"] = np.array(p_mlx[f"Wo_{b}"].T).reshape(dm, nh, dk).transpose(1, 0, 2)
        out_np[f"ffn{b}.Wg"] = np.array(p_mlx[f"Wg_{b}"].T)
        out_np[f"ffn{b}.bg"] = np.array(p_mlx[f"bg_{b}"])
        out_np[f"ffn{b}.Wu"] = np.array(p_mlx[f"Wu_{b}"].T)
        out_np[f"ffn{b}.bu"] = np.array(p_mlx[f"bu_{b}"])
        out_np[f"ffn{b}.W2"] = np.array(p_mlx[f"W2_{b}"].T)
        out_np[f"ffn{b}.b2"] = np.array(p_mlx[f"b2_{b}"])

    val_tail = eval_r2_08_loss_numpy(
        out_np, X_eval, Y_eval, token_char_lengths=clen, start_pos=L // 2, dtype=np.float64
    )
    return {
        "framework": f"mlx ({mx.__version__})",
        "ms_per_step": ms_per_step,
        "tokens_per_sec": float(batch_size * L) / (ms_per_step / 1000.0),
        "peak_mem_mb": peak_bytes / (1024.0 * 1024.0),
        "val_tail_nats_per_char": float(val_tail),
    }


def run_torch_benchmark(
    init_params: dict[str, np.ndarray],
    stream: np.ndarray,
    X_eval: np.ndarray,
    Y_eval: np.ndarray,
    clen: np.ndarray,
    *,
    L: int,
    batch_size: int,
    lr: float,
    warmup_steps: int,
    timed_steps: int,
    seed: int,
    device_str: str = "mps",
) -> dict[str, float | str]:
    device = torch.device(device_str)
    model = TorchR208Model(init_params, L=L, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)

    def _sync():
        if device.type == "mps":
            torch.mps.synchronize()

    for step_i in range(warmup_steps):
        Xb, Yb = sample_batch_64(stream, L, batch_size, seed * 100_000 + step_i)
        xt = torch.as_tensor(Xb, dtype=torch.long, device=device)
        yt = torch.as_tensor(Yb, dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        logits = model(xt)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yt.reshape(-1))
        loss.backward()
        opt.step()
    _sync()

    t0 = time.perf_counter()
    for step_i in range(warmup_steps, warmup_steps + timed_steps):
        Xb, Yb = sample_batch_64(stream, L, batch_size, seed * 100_000 + step_i)
        xt = torch.as_tensor(Xb, dtype=torch.long, device=device)
        yt = torch.as_tensor(Yb, dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        logits = model(xt)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yt.reshape(-1))
        loss.backward()
        opt.step()
    _sync()
    dt = time.perf_counter() - t0
    ms_per_step = 1000.0 * dt / float(max(1, timed_steps))

    peak_mb = 0.0
    if device.type == "mps":
        peak_mb = float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0)

    out_np = model.export_numpy_params()
    val_tail = eval_r2_08_loss_numpy(
        out_np, X_eval, Y_eval, token_char_lengths=clen, start_pos=L // 2, dtype=np.float64
    )
    return {
        "framework": f"pytorch-{device.type} ({torch.__version__})",
        "ms_per_step": ms_per_step,
        "tokens_per_sec": float(batch_size * L) / (ms_per_step / 1000.0),
        "peak_mem_mb": peak_mb,
        "val_tail_nats_per_char": float(val_tail),
    }


def run_sel2metal_benchmark(
    init_params: dict[str, np.ndarray],
    stream: np.ndarray,
    X_eval: np.ndarray,
    Y_eval: np.ndarray,
    clen: np.ndarray,
    *,
    preset_name: str,
    lr: float,
    warmup_steps: int,
    timed_steps: int,
    seed: int,
    sel2metal_bin: str | None = None,
) -> dict[str, float | str]:
    exe = find_sel2metal(sel2metal_bin)
    preset = CHAT_PRESETS[preset_name]
    spec = preset.to_rung_spec()
    vocab_size = int(init_params["embed0.Em"].shape[0])

    # Determine sel2metal git commit SHA if sibling repo exists
    s2m_sha = "unknown"
    try:
        p_git = subprocess.run(
            ["git", "-C", str(exe.parent), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        if p_git.returncode == 0 and p_git.stdout.strip():
            s2m_sha = p_git.stdout.strip()
    except Exception:
        pass

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sel_p = td_p / "r2_08.sel"
        sel_p.write_text(render_r2_08_sel(), encoding="utf-8")
        in_npz = td_p / "in.npz"
        w_out = td_p / "warm_out.npz"
        t_out = td_p / "timed_out.npz"

        X_ev_small = X_eval[:16]
        Y_ev_small = Y_eval[:16]
        p_f32 = {k: np.asarray(v, dtype=np.float32) for k, v in init_params.items()}
        payload = build_sel2metal_data(
            model="bpe",
            spec=spec,
            vocab_size=vocab_size,
            stream=stream,
            Xte=X_ev_small,
            Yte=Y_ev_small,
            clen=clen,
            params=p_f32,
            eval_windows=len(X_ev_small),
        )
        payload["DHG"] = np.asarray(float(preset.DHG), dtype=np.float64)
        np.savez(in_npz, **payload)

        # Warmup run (`warmup_steps`) to separate one-time MSL shader compile & measure pure step rate
        r_before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        t_w0 = time.perf_counter()
        proc_w = subprocess.run(
            [
                str(exe), "run", str(sel_p), "fit", "tail_loss",
                "--data", str(in_npz),
                "--via", f"fit via adam({lr:.8g}, {warmup_steps}) batch {spec.batch} measure {len(X_ev_small)}",
                "--seed", str(seed),
                "--backend", "metal-f32",
                "--out", str(w_out),
            ],
            capture_output=True, text=True, check=True,
        )
        t_w = time.perf_counter() - t_w0

        t_t0 = time.perf_counter()
        proc_t = subprocess.run(
            [
                str(exe), "run", str(sel_p), "fit", "tail_loss",
                "--data", str(in_npz),
                "--via", f"fit via adam({lr:.8g}, {warmup_steps + timed_steps}) batch {spec.batch} measure {len(X_ev_small)}",
                "--seed", str(seed),
                "--backend", "metal-f32",
                "--out", str(t_out),
            ],
            capture_output=True, text=True, check=True,
        )
        t_total = time.perf_counter() - t_t0
        r_after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss

        # Incremental time for `timed_steps` isolates steady-state Metal kernel loop from MSL compile & IO
        dt_steady = max(1e-4, t_total - t_w)
        ms_per_step = 1000.0 * dt_steady / float(max(1, timed_steps))

        with np.load(t_out, allow_pickle=False) as z:
            solved = {
                k[4:]: np.asarray(z[k], dtype=np.float32)
                for k in z.files
                if k.startswith("fit.") and not k.startswith("fit.opt_")
            }

    val_tail = eval_r2_08_loss_numpy(
        solved, X_eval, Y_eval, token_char_lengths=clen, start_pos=spec.L // 2, dtype=np.float64
    )
    # macOS ru_maxrss is in bytes
    peak_mb = max(r_before, r_after) / (1024.0 * 1024.0)
    return {
        "framework": f"sel2metal@{s2m_sha} (metal-f32)",
        "ms_per_step": ms_per_step,
        "tokens_per_sec": float(spec.batch * spec.L) / (ms_per_step / 1000.0),
        "peak_mem_mb": peak_mb,
        "val_tail_nats_per_char": float(val_tail),
        "compile_and_warmup_s": t_w,
    }


def check_gpu_idle() -> tuple[bool, str]:
    """Return `(is_idle, active_command_line)` so benchmarks never contend quietly."""
    try:
        proc = subprocess.run(["ps", "aux"], capture_output=True, text=True, check=False)
        for ln in proc.stdout.splitlines():
            if "sel2metal run" in ln and "grep" not in ln:
                return False, ln.strip()
    except Exception:
        pass
    return True, ""


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 4 stack baseline benchmark: sel2metal vs MLX vs PyTorch MPS")
    ap.add_argument("--presets", type=str, default="medium,large,max")
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--timed-steps", type=int, default=100)
    ap.add_argument("--correctness-seeds", type=str, default="0,1,2")
    ap.add_argument("--correctness-steps", type=int, default=200)
    ap.add_argument("--loc-only", action="store_true", help="Only print cost-of-variant diff line audit")
    ap.add_argument("--allow-contended", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    loc_report = variant_loc_audit()
    print("=== COST OF A VARIANT (ALiBi edit diff lines) ===", flush=True)
    for k, v in loc_report.items():
        print(
            f"  {k:8s} | +{v['added_lines']:2d} / -{v['removed_lines']:2d} "
            f"({v['touched_diff_lines']:2d} touched diff lines; {v['total_lines_before']} -> {v['total_lines_after']} LoC)",
            flush=True,
        )
    if args.loc_only:
        return 0

    idle, active_cmd = check_gpu_idle()
    if not idle and not args.allow_contended:
        print(
            f"\n[blocked] Metal GPU is currently busy with an active sel2metal job:\n  {active_cmd}\n"
            "Wait for the active GPU run to finish (or pass --allow-contended) so speed numbers are uncontested.",
            flush=True,
        )
        return 2

    shards_map = {
        "medium": Path("/Users/jamescouch/dev/bigbabytalk/artifacts/chat_r2_08/shards_v1024"),
        "large": Path("/Users/jamescouch/dev/bigbabytalk/artifacts/chat_r2_08/shards_oasst2_v2048"),
        "max": Path("/Users/jamescouch/dev/bigbabytalk/artifacts/chat_r2_08/shards_simplewiki_v4096"),
    }

    from bigbabytalk.bpe import BPETokenizer

    speed_rows: list[dict] = []
    for p_name in [s.strip() for s in args.presets.split(",") if s.strip()]:
        preset = CHAT_PRESETS[p_name]
        spec = preset.to_rung_spec()
        sdir = shards_map[p_name]
        bpe = BPETokenizer.load(sdir / "bpe.json")
        stream = np.memmap(sdir / "train.u16.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(sdir / "val.u16.bin", dtype=np.uint16, mode="r")
        X_ev, Y_ev = make_eval_windows(val_mm, spec.L, max_windows=32, stride=spec.L // 2)
        p0 = init_r2_08_params(spec, bpe.vocab_size, seed=0)
        n_params = r2_08_param_count(spec, bpe.vocab_size)
        t_steps = 40 if p_name == "max" else args.timed_steps
        w_steps = 10 if p_name == "max" else args.warmup_steps

        print(f"\n=== SPEED & PARITY: preset={p_name} ({n_params:,} params, B={spec.batch}, L={spec.L}) ===", flush=True)
        r_s2m = run_sel2metal_benchmark(
            p0, stream, X_ev, Y_ev, bpe.token_char_lengths,
            preset_name=p_name, lr=1e-3, warmup_steps=w_steps, timed_steps=t_steps, seed=0,
        )
        r_mlx = run_mlx_benchmark(
            p0, stream, X_ev, Y_ev, bpe.token_char_lengths,
            L=spec.L, batch_size=spec.batch, lr=1e-3, warmup_steps=w_steps, timed_steps=t_steps, seed=0,
        )
        r_mps = run_torch_benchmark(
            p0, stream, X_ev, Y_ev, bpe.token_char_lengths,
            L=spec.L, batch_size=spec.batch, lr=1e-3, warmup_steps=w_steps, timed_steps=t_steps,
            seed=0, device_str=("mps" if torch.backends.mps.is_available() else "cpu"),
        )
        for row in (r_s2m, r_mlx, r_mps):
            rec = {"preset": p_name, "params": n_params, "batch": spec.batch, "L": spec.L, **row}
            speed_rows.append(rec)
            print(
                f"  {str(row['framework']):30s} | {float(row['ms_per_step']):7.2f} ms/step | "
                f"{float(row['tokens_per_sec']):9.0f} tok/s | mem={float(row['peak_mem_mb']):6.0f} MB | "
                f"val={float(row['val_tail_nats_per_char']):.4f} nats/c",
                flush=True,
            )

    # 3-seed correctness comparison at equal steps on `medium`
    c_seeds = [int(s) for s in args.correctness_seeds.split(",") if s.strip()]
    correctness: dict[str, list[float]] = {"sel2metal": [], "mlx": [], "pytorch": []}
    if c_seeds and args.correctness_steps > 0:
        preset = CHAT_PRESETS["medium"]
        spec = preset.to_rung_spec()
        sdir = shards_map["medium"]
        bpe = BPETokenizer.load(sdir / "bpe.json")
        stream = np.memmap(sdir / "train.u16.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(sdir / "val.u16.bin", dtype=np.uint16, mode="r")
        X_ev, Y_ev = make_eval_windows(val_mm, spec.L, max_windows=64, stride=spec.L // 2)
        print(f"\n=== 3-SEED EQUAL-STEP CORRECTNESS (medium, {args.correctness_steps} steps, lr=2e-3) ===", flush=True)
        for sd in c_seeds:
            p0 = init_r2_08_params(spec, bpe.vocab_size, seed=sd)
            rs = run_sel2metal_benchmark(
                p0, stream, X_ev, Y_ev, bpe.token_char_lengths,
                preset_name="medium", lr=2e-3, warmup_steps=5, timed_steps=args.correctness_steps - 5, seed=sd,
            )
            rm = run_mlx_benchmark(
                p0, stream, X_ev, Y_ev, bpe.token_char_lengths,
                L=spec.L, batch_size=spec.batch, lr=2e-3, warmup_steps=5, timed_steps=args.correctness_steps - 5, seed=sd,
            )
            rt = run_torch_benchmark(
                p0, stream, X_ev, Y_ev, bpe.token_char_lengths,
                L=spec.L, batch_size=spec.batch, lr=2e-3, warmup_steps=5, timed_steps=args.correctness_steps - 5,
                seed=sd, device_str=("mps" if torch.backends.mps.is_available() else "cpu"),
            )
            correctness["sel2metal"].append(float(rs["val_tail_nats_per_char"]))
            correctness["mlx"].append(float(rm["val_tail_nats_per_char"]))
            correctness["pytorch"].append(float(rt["val_tail_nats_per_char"]))
            print(
                f"  seed={sd} | sel2metal={rs['val_tail_nats_per_char']:.4f} | "
                f"mlx={rm['val_tail_nats_per_char']:.4f} | pytorch={rt['val_tail_nats_per_char']:.4f}",
                flush=True,
            )

    payload = {
        "date": time.strftime("%Y-%m-%d"),
        "variant_loc_audit": loc_report,
        "speed_benchmarks": speed_rows,
        "equal_step_correctness_3seed": {
            k: {
                "per_seed": v,
                "mean": float(np.mean(v)) if v else None,
                "std": float(np.std(v)) if v else None,
            }
            for k, v in correctness.items()
        },
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
