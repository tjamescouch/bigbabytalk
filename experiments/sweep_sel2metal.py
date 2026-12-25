#!/usr/bin/env python3
"""Fast Apple Silicon Metal (`sel2metal`) convergence & architecture experiment suite
for `bigbabytalk` (Round 1 & Round 2).

Why this script drives `sel2metal` directly in single unchunked runs:
  Running each experiment as a single contiguous `sel2metal run` keeps tensors on
  the Metal GPU, compiles MSL once per variant, and preserves exact float64 host
  Adam momentum and multi-stage (`>>`) LR schedule dynamics across the trajectory.

Round 2 (`--round 2`, default) ranks 12 experiments by expected payoff from Round 1's
findings, anchored directly against the Round 1 champion (`06_wsd_two_stage`):
  - Tier 1 (Highest expected payoff):
      * 3-stage WSD cooldown staircase (`68% peak >> 18% 0.3x >> 14% 0.1x`) at `lr=8e-3`
      * Unshackled Primer `ReLU^2` on `fan_in` init (removing Round 1's `depth_mup` drag)
      * 2-line compile-time ALiBi relative-distance attention bias (shift-invariant on
        `windows(Str, L)`, saving `L * DM` parameters and removing absolute position noise)
      * 1-line `RMSNorm` (~45 fewer Metal reduction kernels than centering LayerNorm)
      * Iso-parameter `SwiGLU` FFN (`DHG = round(2 * DH / 3)`)
  - Tier 2 (Regularization, parameter-efficiency & step-budget probes):
      * Multi-epoch training objective regularizer (`1.5%` uniform label smoothing +
        `1e-4` PaLM/Gemma logit Z-loss on `Dtr`, scored on pure exact `xent` on `Dte`)
      * Tied input/output token embeddings (`codec` module, `-21.9%` parameters) with
        `1/sqrt(2*NL)` residual branch scaling
      * Equal-token `batch=16` (`1.5x` gradient steps) + ALiBi + RMSNorm + SwiGLU + WSD-3
      * Clean ablations: `opt::min_lr_ratio=0.1` cosine floor, ALiBi with plain ReLU,
        and `lr=1.0e-2` high-LR frontier probe

All variants (Round 1 and Round 2, baseline and custom `.sel` architectures alike) are
independently cross-checked in float64 NumPy (`--verify-numpy`) and scored on both the
Round-1 `eval_windows` subset and 100% of strided holdout windows (`full_hold_tail`).

Usage examples:
  python3 experiments/sweep_sel2metal.py --list
  python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy
  python3 experiments/sweep_sel2metal.py --suite all --verify-numpy
  python3 experiments/sweep_sel2metal.py --only r2_01,r2_06,r2_07,r2_08 --seeds 0,1,2 --verify-numpy
  python3 experiments/sweep_sel2metal.py --round 1 --suite all --verify-numpy
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk.corpus import (  # noqa: E402
    PARENT_BABYTALK_CORPUS,
    ShardedCorpus,
    load_sharded_corpus,
    make_eval_windows,
    prepare_sharded_corpus,
)
from bigbabytalk.metal import (  # noqa: E402
    EVAL_TARGETS,
    build_sel2metal_data,
    find_sel2metal,
    parse_sel2metal_backend_flag,
    sel2metal_info,
)
from bigbabytalk import reference  # noqa: E402
from bigbabytalk.rungs import RungSpec, get_rung, nats_to_bpc, param_shapes  # noqa: E402

_OBJ_RE = re.compile(r"objective:\s*([-+0-9.eE]+)")
_BACKEND_RE = re.compile(r'backend:\s*"([^"]+)"')

ALL_ARCHS: tuple[str, ...] = (
    "baseline",
    "relu2",
    "silu",
    "qknorm",
    "qknorm_silu",
    "qknorm_relu2",
    "alibi_relu",
    "alibi_relu2",
    "alibi_rmsnorm_relu2",
    "alibi_rmsnorm_relu2_regxent",
    "alibi_rmsnorm_swiglu",
    "alibi_tied_relu2",
)


def swiglu_hidden_dim(dh: int) -> int:
    """Iso-parameter SwiGLU hidden width (`3 * DHG ~= 2 * DH`)."""
    return max(8, int(round((2.0 * float(dh)) / 3.0)))


# ------------------------------------------------------------------ Declarative .sel model variants

def render_sel_variant(model: str, arch: str) -> str:
    """Return a 1-page Selection Calculus transformer program for `model` ('bpe' or 'char')
    and architecture variant `arch`.
    """
    if arch == "baseline":
        return (REPO_ROOT / "src" / "models" / f"{model}.sel").read_text(encoding="utf-8")
    if arch not in ALL_ARCHS:
        raise ValueError(f"Unknown architecture variant: {arch!r}")

    use_qknorm = arch in ("qknorm", "qknorm_silu", "qknorm_relu2")
    use_alibi = arch.startswith("alibi_")
    use_rmsnorm = arch in (
        "alibi_rmsnorm_relu2",
        "alibi_rmsnorm_relu2_regxent",
        "alibi_rmsnorm_swiglu",
        "alibi_tied_relu2",
    )
    use_swiglu = arch == "alibi_rmsnorm_swiglu"
    use_tied = arch == "alibi_tied_relu2"
    use_regxent = arch == "alibi_rmsnorm_relu2_regxent"

    nfn = "rms" if use_rmsnorm else "norm"
    helper_lines: list[str] = []
    if use_rmsnorm:
        helper_lines.append("rms(x) = x / sqrt(mean(x * x) + 1e-5)")
    if arch in ("silu", "qknorm_silu") or use_swiglu:
        helper_lines.append("silu(u) = u * sigmoid(u)")
    helpers_block = ("\n".join(helper_lines) + "\n\n") if helper_lines else ""

    if use_alibi:
        mask_block = (
            "pos = linspace(0, L - 1, L)\n"
            "M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)\n"
            "slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)\n"
            "alibi[h, i, j] = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])"
        )
        mask_expr = "alibi[h, i, j]"
    else:
        mask_block = (
            "pos = linspace(0, L - 1, L)\n"
            "M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)"
        )
        mask_expr = "M[i, j]"

    if use_qknorm:
        attn_block = (
            f"attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk], g[nh] = \\xs. y\n"
            f"  where q[h, i] = norm(Wq[h] {nfn}(xs[i])),\n"
            f"        k[h, j] = norm(Wk[h] {nfn}(xs[j])),\n"
            f"        v[h, j] = Wv[h] {nfn}(xs[j]),\n"
            f"        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] ({mask_expr} - g[h] * (q[h, i] . k[h, j]))] v[h, j]"
        )
    else:
        attn_block = (
            f"attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \\xs. y\n"
            f"  where q[h, i] = Wq[h] {nfn}(xs[i]),\n"
            f"        k[h, j] = Wk[h] {nfn}(xs[j]),\n"
            f"        v[h, j] = Wv[h] {nfn}(xs[j]),\n"
            f"        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] ({mask_expr} - q[h, i] . k[h, j])] v[h, j]"
        )

    if use_swiglu:
        ffn_block = (
            f"ffn(dm, dhg) ? Wg[dhg, dm], bg[dhg], Wu[dhg, dm], bu[dhg], W2[dm, dhg], b2[dm] =\n"
            f"  map(\\x. (\\nx. x + W2 (silu(Wg nx + bg) * (Wu nx + bu)) + b2) ({nfn}(x)))"
        )
        dh_sym = "DHG"
    elif arch in (
        "relu2",
        "qknorm_relu2",
        "alibi_relu2",
        "alibi_rmsnorm_relu2",
        "alibi_rmsnorm_relu2_regxent",
        "alibi_tied_relu2",
    ):
        ffn_block = (
            f"ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = "
            f"map(\\x. x + W2 (relu(W1 {nfn}(x) + b1) ^ 2) + b2)"
        )
        dh_sym = "DH"
    elif arch in ("silu", "qknorm_silu"):
        ffn_block = (
            f"ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = "
            f"map(\\x. x + W2 silu(W1 {nfn}(x) + b1) + b2)"
        )
        dh_sym = "DH"
    else:
        ffn_block = (
            f"ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = "
            f"map(\\x. x + W2 relu(W1 {nfn}(x) + b1) + b2)"
        )
        dh_sym = "DH"

    if use_tied:
        stem_and_net = (
            f"{attn_block}\n\n"
            f"{ffn_block}\n\n"
            f"block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)\n"
            f"codec(v, dm, body) ? Em[v, dm] = \\x. map(\\h. Em {nfn}(h)) (body Em[x])\n"
            f"net = codec(V, DM, block(DM, DK, NH, {dh_sym}) ** NL)"
        )
    elif use_alibi:
        stem_and_net = (
            f"embed(v, d) ? Em[v, d] = \\x. Em[x]\n\n"
            f"{attn_block}\n\n"
            f"{ffn_block}\n"
            f"out(dm, v)  ? Wo[v, dm] = map(\\x. Wo {nfn}(x))\n\n"
            f"block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)\n"
            f"net = embed(V, DM) >> (block(DM, DK, NH, {dh_sym}) ** NL) >> out(DM, V)"
        )
    else:
        stem_and_net = (
            f"embed(v, d)  ? Em[v, d] = \\x. Em[x]\n"
            f"posenc(n, d) ? P[n, d]  = \\xs. xs + P\n\n"
            f"{attn_block}\n\n"
            f"{ffn_block}\n"
            f"out(dm, v)  ? Wo[v, dm] = map(\\x. Wo {nfn}(x))\n\n"
            f"block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)\n"
            f"net = embed(V, DM) >> posenc(L, DM) >> (block(DM, DK, NH, {dh_sym}) ** NL) >> out(DM, V)"
        )

    if use_regxent:
        fit_block = (
            "reg_xent(z, y) = 0.985 * xent(z, y) + 0.015 * (logsumexp(z) - mean(z)) + 1e-4 * (logsumexp(z) ^ 2)\n"
            "fit = @ E[(x, y) ~ Dtr] +[i] reg_xent(net(x)[i], y[i]) / L"
        )
    else:
        fit_block = "fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L"

    if model == "bpe":
        eval_tail = (
            "tok_loss      = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L\n"
            "tok_tail_loss = E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i]) / (L - L2)\n"
            "full_chars = E[(x, y) ~ Dte] +[i] Clen[y[i]]\n"
            "tail_chars = E[(x, y) ~ Dte] +[i: L2..L-1] Clen[y[i]]\n"
            "loss       = (E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i])) / full_chars\n"
            "tail_loss  = (E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i])) / tail_chars\n"
        )
    else:
        eval_tail = (
            "loss      = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L\n"
            "tail_loss = E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i]) / (L - L2)\n"
        )

    return (
        f"Dtr = windows(Str, L)\n"
        f"Dte = data(Xte, Yte)\n\n"
        f"{mask_block}\n\n"
        f"{helpers_block}"
        f"{stem_and_net}\n\n"
        f"{fit_block}\n"
        f"fit via adam(0.001, 1000) batch 64 warmup 100 decay cosine measure 1024\n\n"
        f"{eval_tail}"
    )


def variant_param_shapes(spec: RungSpec, vocab_size: int, arch: str) -> dict[str, tuple[int, ...]]:
    base = param_shapes(
        V=vocab_size, L=spec.L, DM=spec.DM, DK=spec.DK,
        NH=spec.NH, DH=spec.DH, NL=spec.NL,
    )
    shapes = dict(base)
    if arch.startswith("alibi_"):
        shapes.pop("posenc0.P", None)
    if arch == "alibi_rmsnorm_swiglu":
        dhg = swiglu_hidden_dim(spec.DH)
        for b in range(spec.NL):
            for old_k in ("W1", "b1", "W2", "b2"):
                shapes.pop(f"ffn{b}.{old_k}", None)
            shapes[f"ffn{b}.Wg"] = (dhg, spec.DM)
            shapes[f"ffn{b}.bg"] = (dhg,)
            shapes[f"ffn{b}.Wu"] = (dhg, spec.DM)
            shapes[f"ffn{b}.bu"] = (dhg,)
            shapes[f"ffn{b}.W2"] = (spec.DM, dhg)
            shapes[f"ffn{b}.b2"] = (spec.DM,)
    if arch == "alibi_tied_relu2":
        em_sh = shapes.pop("embed0.Em")
        shapes.pop("out0.Wo", None)
        shapes["codec0.Em"] = em_sh
    if arch in ("qknorm", "qknorm_silu", "qknorm_relu2"):
        for b in range(spec.NL):
            shapes[f"attn{b}.g"] = (spec.NH,)
    return shapes


def make_initial_params(
    spec: RungSpec,
    vocab_size: int,
    *,
    arch: str,
    init_mode: str,
    seed: int,
) -> dict[str, np.ndarray]:
    """Build float32 initial weights for `sel2metal` while sharing identical random draws
    across common tensors:
      - 'fan_in'     : standard 1 / sqrt(fan_in) matching `bigbabytalk/reference.py`
      - 'res_scaled' : 1 / sqrt(fan_in) embeddings & readout, 1 / sqrt(2*NL*fan_in) on
                       residual output projections (`attn*.Wo`, `ffn*.W2`)
      - 'depth_mup'  : Round-1 sigma=0.02 embeddings/posenc, 1/sqrt(2*NL*fan_in) residual
                       projections, and 0.25/sqrt(DM) on `out0.Wo`
    """
    base = reference.init_params_numpy(spec, vocab_size, seed=seed)
    rng = np.random.default_rng(seed + 991)

    if init_mode == "depth_mup":
        res_scale = 1.0 / math.sqrt(2.0 * max(1, spec.NL))
        base["embed0.Em"] = rng.standard_normal(base["embed0.Em"].shape) * 0.02
        base["posenc0.P"] = rng.standard_normal(base["posenc0.P"].shape) * 0.02
        for b in range(spec.NL):
            base[f"attn{b}.Wo"] = base[f"attn{b}.Wo"] * res_scale
            base[f"ffn{b}.W2"] = base[f"ffn{b}.W2"] * res_scale
        base["out0.Wo"] = base["out0.Wo"] * 0.25
    elif init_mode == "res_scaled":
        res_scale = 1.0 / math.sqrt(2.0 * max(1, spec.NL))
        for b in range(spec.NL):
            base[f"attn{b}.Wo"] = base[f"attn{b}.Wo"] * res_scale
            base[f"ffn{b}.W2"] = base[f"ffn{b}.W2"] * res_scale
    elif init_mode != "fan_in":
        raise ValueError(f"Unknown init_mode: {init_mode!r}")

    params = dict(base)
    if arch.startswith("alibi_"):
        params.pop("posenc0.P", None)

    if arch == "alibi_rmsnorm_swiglu":
        dhg = swiglu_hidden_dim(spec.DH)
        res_mult = (1.0 / math.sqrt(2.0 * max(1, spec.NL))) if init_mode != "fan_in" else 1.0
        for b in range(spec.NL):
            for old_k in ("W1", "b1", "W2", "b2"):
                params.pop(f"ffn{b}.{old_k}", None)
            grng = np.random.default_rng(seed + 1777 + b)
            s_in = 1.0 / math.sqrt(float(spec.DM))
            s_out = res_mult / math.sqrt(float(dhg))
            params[f"ffn{b}.Wg"] = grng.standard_normal((dhg, spec.DM)) * s_in
            params[f"ffn{b}.bg"] = np.zeros((dhg,), dtype=np.float64)
            params[f"ffn{b}.Wu"] = grng.standard_normal((dhg, spec.DM)) * s_in
            params[f"ffn{b}.bu"] = np.zeros((dhg,), dtype=np.float64)
            params[f"ffn{b}.W2"] = grng.standard_normal((spec.DM, dhg)) * s_out
            params[f"ffn{b}.b2"] = np.zeros((spec.DM,), dtype=np.float64)

    if arch == "alibi_tied_relu2":
        em = params.pop("embed0.Em")
        params.pop("out0.Wo", None)
        params["codec0.Em"] = em

    if arch in ("qknorm", "qknorm_silu", "qknorm_relu2"):
        for b in range(spec.NL):
            params[f"attn{b}.g"] = np.full((spec.NH,), 2.5, dtype=np.float32)

    return {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}


# ------------------------------------------------------------------ Independent float64 NumPy verifier (all archs)

def _rmsnorm_fwd(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps)


def forward_variant_numpy(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    *,
    arch: str,
    nl: int,
) -> np.ndarray:
    """Independent pure-NumPy float64 forward pass for every Round 1 & Round 2 `.sel` variant."""
    if arch == "baseline":
        p64 = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
        return reference.forward_batch(p64, X)

    X_i = np.asarray(X, dtype=np.int64)
    single = X_i.ndim == 1
    if single:
        X_i = X_i[None, :]

    p64 = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    use_qknorm = arch in ("qknorm", "qknorm_silu", "qknorm_relu2")
    use_alibi = arch.startswith("alibi_")
    use_rmsnorm = arch in (
        "alibi_rmsnorm_relu2",
        "alibi_rmsnorm_relu2_regxent",
        "alibi_rmsnorm_swiglu",
        "alibi_tied_relu2",
    )
    use_swiglu = arch == "alibi_rmsnorm_swiglu"
    use_tied = arch == "alibi_tied_relu2"

    def norm_fn(t: np.ndarray) -> np.ndarray:
        return _rmsnorm_fwd(t) if use_rmsnorm else reference._layernorm_fwd(t)[0]

    em_key = "codec0.Em" if use_tied else "embed0.Em"
    h = p64[em_key][X_i]
    if not use_alibi:
        h = h + p64["posenc0.P"][None, :, :]

    L = int(X_i.shape[1])
    future = np.triu(np.ones((L, L), dtype=bool), 1)[None, None, :, :]

    for b in range(nl):
        Wq = p64[f"attn{b}.Wq"]
        Wk = p64[f"attn{b}.Wk"]
        Wv = p64[f"attn{b}.Wv"]
        Wo = p64[f"attn{b}.Wo"]
        nh, dk, _ = Wq.shape

        n1 = norm_fn(h)
        q = np.einsum("hkd,bid->bhik", Wq, n1)
        k = np.einsum("hkd,bjd->bhjk", Wk, n1)
        v = np.einsum("hkd,bjd->bhjk", Wv, n1)

        if use_qknorm:
            q, _ = reference._layernorm_fwd(q)
            k, _ = reference._layernorm_fwd(k)
            g = p64[f"attn{b}.g"][None, :, None, None]
            dots = g * np.einsum("bhik,bhjk->bhij", q, k)
        else:
            dots = np.einsum("bhik,bhjk->bhij", q, k)

        if use_alibi:
            slopes = 2.0 ** (-8.0 * (np.arange(nh, dtype=np.float64) + 1.0) / float(nh))
            pos_idx = np.arange(L, dtype=np.float64)
            dist = np.maximum(pos_idx[:, None] - pos_idx[None, :], 0.0)
            alibi_bias = math.sqrt(float(dk)) * slopes[None, :, None, None] * dist[None, None, :, :]
            scores = (dots - 1e9 * future - alibi_bias) / math.sqrt(float(dk))
        else:
            scores = (dots - 1e9 * future) / math.sqrt(float(dk))

        att = np.einsum("bhij,bhjk->bhik", reference.softmax(scores), v)
        h = h + np.einsum("hdk,bhik->bid", Wo, att)

        n2 = norm_fn(h)
        if use_swiglu:
            Wg = p64[f"ffn{b}.Wg"]
            bg = p64[f"ffn{b}.bg"]
            Wu = p64[f"ffn{b}.Wu"]
            bu = p64[f"ffn{b}.bu"]
            W2 = p64[f"ffn{b}.W2"]
            b2 = p64[f"ffn{b}.b2"]
            ug = np.einsum("ud,bid->biu", Wg, n2) + bg
            uu = np.einsum("ud,bid->biu", Wu, n2) + bu
            act = (ug / (1.0 + np.exp(-ug))) * uu
            h = h + np.einsum("du,biu->bid", W2, act) + b2
        else:
            W1 = p64[f"ffn{b}.W1"]
            b1 = p64[f"ffn{b}.b1"]
            W2 = p64[f"ffn{b}.W2"]
            b2 = p64[f"ffn{b}.b2"]
            u = np.einsum("ud,bid->biu", W1, n2) + b1
            if arch in (
                "relu2",
                "qknorm_relu2",
                "alibi_relu2",
                "alibi_rmsnorm_relu2",
                "alibi_rmsnorm_relu2_regxent",
                "alibi_tied_relu2",
            ):
                act = np.maximum(u, 0.0) ** 2
            elif arch in ("silu", "qknorm_silu"):
                act = u / (1.0 + np.exp(-u))
            else:
                act = np.maximum(u, 0.0)
            h = h + np.einsum("du,biu->bid", W2, act) + b2

    nf = norm_fn(h)
    Wo_out = p64["codec0.Em"] if use_tied else p64["out0.Wo"]
    logits = np.einsum("vd,bid->biv", Wo_out, nf)
    return logits[0] if single else logits


def char_loss_variant_numpy(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    *,
    arch: str,
    nl: int,
    token_char_lengths: np.ndarray | None = None,
    start_pos: int = 0,
    batch_chunk: int = 64,
) -> float:
    """Exact character-normalized cross-entropy (`nats/char`) in float64 NumPy for any variant."""
    X_i = np.asarray(X, dtype=np.int64)
    Y_i = np.asarray(Y, dtype=np.int64)
    n = len(X_i)
    total = 0.0
    for s in range(0, n, batch_chunk):
        xb = X_i[s:s + batch_chunk]
        yb = Y_i[s:s + batch_chunk, start_pos:]
        logits = forward_variant_numpy(params, xb, arch=arch, nl=nl)[:, start_pos:, :]
        m = logits.max(axis=-1, keepdims=True)
        logp = logits - m - np.log(np.exp(logits - m).sum(axis=-1, keepdims=True))
        picked = np.take_along_axis(logp, yb[:, :, None], axis=-1)[..., 0]
        total += float((-picked).mean(axis=-1).sum())
    tok_loss = total / max(1, n)
    if token_char_lengths is None:
        return tok_loss
    clen = np.asarray(token_char_lengths, dtype=np.float64)
    mean_cpt = float(clen[Y_i[:, start_pos:]].mean())
    return tok_loss / max(1e-12, mean_cpt)


# ------------------------------------------------------------------ Experiment Matrices (Round 1 & Round 2)

@dataclass(frozen=True)
class ExperimentSpec:
    id: str
    suite: str             # "quick" or "extended"
    description: str
    arch: str = "baseline"
    init_mode: str = "fan_in"
    lr: float = 3e-3
    lr_stage2: float | None = None
    lr_stage3: float | None = None
    stage1_frac: float = 0.76
    stage2_frac: float = 0.18
    warmup_frac: float = 0.024
    cosine_decay: bool = True
    min_lr_ratio: float | None = None
    batch_override: int | None = None
    scale_steps_with_batch: bool = True
    payoff_tier: str = "tier1"

    def build_via(self, total_steps: int, base_batch: int, measure_rows: int) -> tuple[str, int, int]:
        eff_batch = self.batch_override if self.batch_override is not None else base_batch
        if self.scale_steps_with_batch and eff_batch != base_batch:
            eff_steps = max(10, int(round(total_steps * (base_batch / float(eff_batch)))))
        else:
            eff_steps = total_steps

        wu = max(0, int(round(eff_steps * self.warmup_frac)))
        if self.lr_stage2 is not None and self.lr_stage3 is not None:
            s1 = max(1, int(round(eff_steps * self.stage1_frac)))
            s2 = max(1, min(eff_steps - s1 - 1, int(round(eff_steps * self.stage2_frac))))
            s3 = max(1, eff_steps - s1 - s2)
            stage_expr = (
                f"adam({self.lr:g}, {s1}) >> adam({self.lr_stage2:g}, {s2}) >> adam({self.lr_stage3:g}, {s3})"
            )
        elif self.lr_stage2 is not None:
            s1 = max(1, int(round(eff_steps * self.stage1_frac)))
            s2 = max(1, eff_steps - s1)
            stage_expr = f"adam({self.lr:g}, {s1}) >> adam({self.lr_stage2:g}, {s2})"
        else:
            stage_expr = f"adam({self.lr:g}, {eff_steps})"

        parts = [stage_expr, f"batch {eff_batch}"]
        if wu > 0:
            parts.append(f"warmup {wu}")
        if self.cosine_decay:
            parts.append("decay cosine")
        parts.append(f"measure {measure_rows}")
        return " ".join(parts), eff_steps, eff_batch


ROUND1_EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        id="01_baseline_lr3e3",
        suite="quick",
        description="Baseline (ReLU, fan-in init, lr=3e-3, warmup=2.4%, cosine)",
        arch="baseline", init_mode="fan_in", lr=3e-3, warmup_frac=20 / 850,
        payoff_tier="control",
    ),
    ExperimentSpec(
        id="02_lr5e3",
        suite="extended",
        description="Higher peak LR (lr=5e-3, warmup=5%, cosine)",
        arch="baseline", init_mode="fan_in", lr=5e-3, warmup_frac=0.05,
    ),
    ExperimentSpec(
        id="03_lr6e3",
        suite="quick",
        description="Aggressive peak LR (lr=6e-3, warmup=6%, cosine)",
        arch="baseline", init_mode="fan_in", lr=6e-3, warmup_frac=0.06,
    ),
    ExperimentSpec(
        id="04_lr8e3",
        suite="extended",
        description="High peak LR probe (lr=8e-3, warmup=8%, cosine)",
        arch="baseline", init_mode="fan_in", lr=8e-3, warmup_frac=0.08,
    ),
    ExperimentSpec(
        id="05_warmup12pct_lr6e3",
        suite="extended",
        description="Longer 12% warmup at lr=6e-3",
        arch="baseline", init_mode="fan_in", lr=6e-3, warmup_frac=0.12,
    ),
    ExperimentSpec(
        id="06_wsd_two_stage",
        suite="quick",
        description="2-stage WSD schedule: steady lr=6e-3 (76%) >> cooldown lr=1.2e-3 (24%)",
        arch="baseline", init_mode="fan_in",
        lr=6e-3, lr_stage2=1.2e-3, stage1_frac=0.76, warmup_frac=0.04, cosine_decay=False,
    ),
    ExperimentSpec(
        id="07_small_batch16_eq_tokens",
        suite="extended",
        description="Equal-token budget with smaller batch=16 (1.5x more gradient steps, lr=4.5e-3)",
        arch="baseline", init_mode="fan_in",
        lr=4.5e-3, warmup_frac=0.06, batch_override=16, scale_steps_with_batch=True,
    ),
    ExperimentSpec(
        id="08_depth_scaled_init",
        suite="quick",
        description="Depth-scaled + muP output-head init (step-0 loss -> ln V) + lr=6e-3",
        arch="baseline", init_mode="depth_mup", lr=6e-3, warmup_frac=0.06,
    ),
    ExperimentSpec(
        id="09_relu2_primer",
        suite="quick",
        description="Squared-ReLU FFN (Primer relu^2) + depth-scaled init + lr=6e-3",
        arch="relu2", init_mode="depth_mup", lr=6e-3, warmup_frac=0.06,
    ),
    ExperimentSpec(
        id="10_silu_ffn",
        suite="quick",
        description="Smooth SiLU FFN (u * sigmoid(u)) + depth-scaled init + lr=6e-3",
        arch="silu", init_mode="depth_mup", lr=6e-3, warmup_frac=0.06,
    ),
    ExperimentSpec(
        id="11_qknorm_lr1e2",
        suite="extended",
        description="QK-Norm attention with learnable head gain g[h] + high lr=1e-2",
        arch="qknorm", init_mode="depth_mup", lr=1e-2, warmup_frac=0.08,
    ),
    ExperimentSpec(
        id="12_combined_qknorm_silu",
        suite="quick",
        description="Combined QK-Norm + SiLU FFN + depth-scaled init + lr=8e-3",
        arch="qknorm_silu", init_mode="depth_mup", lr=8e-3, warmup_frac=0.07,
    ),
    ExperimentSpec(
        id="13_combined_qknorm_relu2",
        suite="extended",
        description="Combined QK-Norm + Squared-ReLU FFN + depth-scaled init + lr=8e-3",
        arch="qknorm_relu2", init_mode="depth_mup", lr=8e-3, warmup_frac=0.07,
    ),
)

ROUND2_EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        id="r2_01_r1_champion_wsd_lr6e3",
        suite="quick",
        payoff_tier="control",
        description="Control: Round-1 #1 winner (baseline, fan-in, 2-stage WSD 6e-3 >> 1.2e-3)",
        arch="baseline",
        init_mode="fan_in",
        lr=6e-3,
        lr_stage2=1.2e-3,
        stage1_frac=0.76,
        warmup_frac=0.04,
        cosine_decay=False,
    ),
    ExperimentSpec(
        id="r2_02_cosine_floor_lr8e3",
        suite="extended",
        payoff_tier="ablation",
        description="Cosine LR floor ablation (baseline, fan-in, lr=8e-3, min_lr_ratio=0.10 -> 8e-4)",
        arch="baseline",
        init_mode="fan_in",
        lr=8e-3,
        warmup_frac=0.08,
        cosine_decay=True,
        min_lr_ratio=0.10,
    ),
    ExperimentSpec(
        id="r2_03_wsd3_lr8e3",
        suite="quick",
        payoff_tier="tier1",
        description="3-stage WSD cooldown staircase on unmodified bpe.sel (8e-3 >> 2.4e-3 >> 8e-4)",
        arch="baseline",
        init_mode="fan_in",
        lr=8e-3,
        lr_stage2=2.4e-3,
        lr_stage3=8e-4,
        stage1_frac=0.68,
        stage2_frac=0.18,
        warmup_frac=0.06,
        cosine_decay=False,
    ),
    ExperimentSpec(
        id="r2_04_relu2_fanin_wsd3_lr8e3",
        suite="quick",
        payoff_tier="tier1",
        description="Primer ReLU^2 unshackled on fan-in init + 3-stage WSD @ lr=8e-3",
        arch="relu2",
        init_mode="fan_in",
        lr=8e-3,
        lr_stage2=2.4e-3,
        lr_stage3=8e-4,
        stage1_frac=0.68,
        stage2_frac=0.18,
        warmup_frac=0.06,
        cosine_decay=False,
    ),
    ExperimentSpec(
        id="r2_05_alibi_relu_wsd3_lr8e3",
        suite="extended",
        payoff_tier="ablation",
        description="ALiBi shift-invariant attention ablation (plain ReLU, no posenc, -4,096 params) + WSD-3 @ 8e-3",
        arch="alibi_relu",
        init_mode="fan_in",
        lr=8e-3,
        lr_stage2=2.4e-3,
        lr_stage3=8e-4,
        stage1_frac=0.68,
        stage2_frac=0.18,
        warmup_frac=0.06,
        cosine_decay=False,
    ),
    ExperimentSpec(
        id="r2_06_alibi_relu2_wsd3_lr8e3",
        suite="quick",
        payoff_tier="tier1",
        description="ALiBi relative-distance attention + Primer ReLU^2 + fan-in + WSD-3 @ lr=8e-3",
        arch="alibi_relu2",
        init_mode="fan_in",
        lr=8e-3,
        lr_stage2=2.4e-3,
        lr_stage3=8e-4,
        stage1_frac=0.68,
        stage2_frac=0.18,
        warmup_frac=0.06,
        cosine_decay=False,
    ),
    ExperimentSpec(
        id="r2_07_alibi_rmsnorm_relu2_wsd3_lr8e3",
        suite="quick",
        payoff_tier="tier1",
        description="ALiBi + RMSNorm (-45 Metal kernels) + Primer ReLU^2 + fan-in + WSD-3 @ lr=8e-3",
        arch="alibi_rmsnorm_relu2",
        init_mode="fan_in",
        lr=8e-3,
        lr_stage2=2.4e-3,
        lr_stage3=8e-4,
        stage1_frac=0.68,
        stage2_frac=0.18,
        warmup_frac=0.06,
        cosine_decay=False,
    ),
    ExperimentSpec(
        id="r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3",
        suite="quick",
        payoff_tier="tier1",
        description="ALiBi + RMSNorm + iso-param SwiGLU (DHG=2/3 DH, -3,796 params) + WSD-3 @ lr=8e-3",
        arch="alibi_rmsnorm_swiglu",
        init_mode="fan_in",
        lr=8e-3,
        lr_stage2=2.4e-3,
        lr_stage3=8e-4,
        stage1_frac=0.68,
        stage2_frac=0.18,
        warmup_frac=0.06,
        cosine_decay=False,
    ),
    ExperimentSpec(
        id="r2_09_alibi_rmsnorm_relu2_wsd3_lr1e2",
        suite="extended",
        payoff_tier="tier2",
        description="High-LR frontier probe (lr=1.0e-2 >> 3.0e-3 >> 1.0e-3) on ALiBi + RMSNorm + ReLU^2",
        arch="alibi_rmsnorm_relu2",
        init_mode="fan_in",
        lr=1.0e-2,
        lr_stage2=3.0e-3,
        lr_stage3=1.0e-3,
        stage1_frac=0.68,
        stage2_frac=0.18,
        warmup_frac=0.08,
        cosine_decay=False,
    ),
    ExperimentSpec(
        id="r2_10_alibi_rmsnorm_relu2_regxent_wsd3",
        suite="quick",
        payoff_tier="tier2",
        description="Multi-epoch regularizer (1.5% label smoothing + 1e-4 Z-loss on Dtr, exact xent on Dte)",
        arch="alibi_rmsnorm_relu2_regxent",
        init_mode="fan_in",
        lr=8e-3,
        lr_stage2=2.4e-3,
        lr_stage3=8e-4,
        stage1_frac=0.68,
        stage2_frac=0.18,
        warmup_frac=0.06,
        cosine_decay=False,
    ),
    ExperimentSpec(
        id="r2_11_alibi_tied_relu2_wsd3_lr8e3",
        suite="extended",
        payoff_tier="tier2",
        description="Tied input/output token embeddings (-21.9% params) + 1/sqrt(2*NL) residual init + ALiBi + ReLU^2",
        arch="alibi_tied_relu2",
        init_mode="res_scaled",
        lr=8e-3,
        lr_stage2=2.4e-3,
        lr_stage3=8e-4,
        stage1_frac=0.68,
        stage2_frac=0.18,
        warmup_frac=0.06,
        cosine_decay=False,
    ),
    ExperimentSpec(
        id="r2_12_alibi_rmsnorm_swiglu_batch16_wsd3",
        suite="extended",
        payoff_tier="tier1",
        description="Equal-token batch=16 (1.5x steps = 1,275) + ALiBi + RMSNorm + SwiGLU + WSD-3 @ lr=6.5e-3",
        arch="alibi_rmsnorm_swiglu",
        init_mode="fan_in",
        lr=6.5e-3,
        lr_stage2=1.95e-3,
        lr_stage3=6.5e-4,
        stage1_frac=0.68,
        stage2_frac=0.18,
        warmup_frac=0.06,
        cosine_decay=False,
        batch_override=16,
        scale_steps_with_batch=True,
    ),
)

# Backwards-compatible alias for existing imports (`from experiments.sweep_sel2metal import EXPERIMENTS`)
EXPERIMENTS: tuple[ExperimentSpec, ...] = ROUND1_EXPERIMENTS
EXPERIMENTS_BY_ROUND: dict[int, tuple[ExperimentSpec, ...]] = {
    1: ROUND1_EXPERIMENTS,
    2: ROUND2_EXPERIMENTS,
}


def get_experiments(round_num: int) -> tuple[ExperimentSpec, ...]:
    if round_num == 0:
        return ROUND1_EXPERIMENTS + ROUND2_EXPERIMENTS
    if round_num not in EXPERIMENTS_BY_ROUND:
        raise ValueError(f"Unknown --round={round_num}; expected 1, 2, or 0 (both)")
    return EXPERIMENTS_BY_ROUND[round_num]


def ensure_local_shards(model: str, shards_arg: str | None, bpe_vocab: int) -> ShardedCorpus:
    if shards_arg is not None:
        return load_sharded_corpus(Path(shards_arg))
    default_dir = REPO_ROOT / "artifacts" / ("local_ts297_bpe" if model == "bpe" else "local_ts297")
    if (default_dir / "corpus.meta.json").exists():
        return load_sharded_corpus(default_dir)
    if not PARENT_BABYTALK_CORPUS.exists():
        raise FileNotFoundError(
            "Could not find prepared shards or sibling ../babytalk/corpus.txt; pass --shards <dir>"
        )
    print(f"[setup] preparing {model} shards from {PARENT_BABYTALK_CORPUS} -> {default_dir}", flush=True)
    return prepare_sharded_corpus(
        PARENT_BABYTALK_CORPUS,
        default_dir,
        hold_chars=25_555,
        excluded_hashes=set(),
        tokenizer=model,
        bpe_vocab_size=bpe_vocab,
    )


def _run_with_heartbeat(cmd: list[str], *, label: str, interval_s: float = 8.0) -> tuple[subprocess.CompletedProcess[str], float]:
    """Run a subprocess while printing a non-spammy elapsed heartbeat if it exceeds `interval_s`."""
    stop_evt = threading.Event()
    t0 = time.time()

    def _ticker() -> None:
        while not stop_evt.wait(interval_s):
            el = time.time() - t0
            print(f"      ... {label} running ({el:.1f}s elapsed)", flush=True)

    th = threading.Thread(target=_ticker, daemon=True)
    th.start()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        stop_evt.set()
        th.join(timeout=0.2)
    return proc, time.time() - t0


def run_one_experiment(
    exp: ExperimentSpec,
    *,
    exe: Path,
    model: str,
    spec: RungSpec,
    corpus: ShardedCorpus,
    Xte: np.ndarray,
    Yte: np.ndarray,
    X_hold_full: np.ndarray | None = None,
    Y_hold_full: np.ndarray | None = None,
    steps: int,
    batch: int,
    seed: int,
    s2m_backend: str,
    out_dir: Path,
    dry_run: bool,
    verify_numpy: bool,
    multi_seed_mode: bool = False,
) -> dict:
    sel_text = render_sel_variant(model, exp.arch)
    exp_dir = (out_dir / exp.id / f"seed_{seed}") if multi_seed_mode else (out_dir / exp.id)
    exp_dir.mkdir(parents=True, exist_ok=True)
    sel_path = exp_dir / f"{model}_{exp.arch}.sel"
    sel_path.write_text(sel_text, encoding="utf-8")

    via_clause, eff_steps, eff_batch = exp.build_via(
        total_steps=steps, base_batch=batch, measure_rows=min(1024, len(Xte))
    )
    eff_spec = replace(spec, batch=eff_batch)
    clen = corpus.clen_vector
    init_params = make_initial_params(
        eff_spec, corpus.vocab_size, arch=exp.arch, init_mode=exp.init_mode, seed=seed
    )
    shapes = variant_param_shapes(eff_spec, corpus.vocab_size, exp.arch)
    n_params = int(sum(math.prod(sh) for sh in shapes.values()))

    payload = build_sel2metal_data(
        model=model,
        spec=eff_spec,
        vocab_size=corpus.vocab_size,
        stream=corpus.open_train(),
        Xte=Xte,
        Yte=Yte,
        clen=clen,
        params=init_params,
        opt_min_lr_ratio=exp.min_lr_ratio,
        max_stream_tokens=16_000_000,
        eval_windows=len(Xte),
    )
    if exp.arch == "alibi_rmsnorm_swiglu":
        payload["DHG"] = np.asarray(float(swiglu_hidden_dim(eff_spec.DH)), dtype=np.float64)

    if dry_run:
        with tempfile.TemporaryDirectory() as td:
            in_npz = Path(td) / "dry_in.npz"
            metal_out = exp_dir / "compiled.metal"
            np.savez(in_npz, **payload)
            t0 = time.time()
            proc = subprocess.run(
                [
                    str(exe),
                    "emit",
                    str(sel_path),
                    "fit",
                    "--precision",
                    "df64" if s2m_backend == "metal-df64" else "f32",
                    "--data",
                    str(in_npz),
                    "--via",
                    f"fit via {via_clause}",
                    "-o",
                    str(metal_out),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"[{exp.id}] sel2metal emit failed:\n{(proc.stderr or proc.stdout).strip()}"
                )
            dt = time.time() - t0
            msl_txt = metal_out.read_text(encoding="utf-8", errors="replace")
            n_kernels = len(re.findall(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", msl_txt))
            return {
                "id": exp.id,
                "seed": seed,
                "payoff_tier": exp.payoff_tier,
                "description": exp.description,
                "arch": exp.arch,
                "init_mode": exp.init_mode,
                "via": via_clause,
                "min_lr_ratio": exp.min_lr_ratio,
                "params": n_params,
                "kernels": n_kernels,
                "metal_bytes": metal_out.stat().st_size,
                "compile_s": round(dt, 3),
                "status": "compiled_ok",
            }

    eval_tgts = list(EVAL_TARGETS[model])
    out_npz = exp_dir / "result.npz"
    with tempfile.TemporaryDirectory() as td:
        in_npz = Path(td) / "train_in.npz"
        np.savez(in_npz, **payload)
        cmd = [
            str(exe),
            "run",
            str(sel_path),
            "fit",
            *eval_tgts,
            "--data",
            str(in_npz),
            "--via",
            f"fit via {via_clause}",
            "--seed",
            str(seed),
            "--backend",
            s2m_backend,
            "--out",
            str(out_npz),
        ]
        proc, elapsed = _run_with_heartbeat(cmd, label=f"{exp.id}[seed={seed}]")
        if proc.returncode != 0:
            raise RuntimeError(
                f"[{exp.id}] sel2metal run failed (exit {proc.returncode}):\n"
                f"{(proc.stderr or proc.stdout).strip()}"
            )

    m_obj = _OBJ_RE.search(proc.stdout)
    m_back = _BACKEND_RE.search(proc.stdout)
    active_backend = m_back.group(1) if m_back else s2m_backend

    with np.load(out_npz, allow_pickle=False) as z:
        metrics = {t: float(np.asarray(z[t]).reshape(-1)[0]) for t in eval_tgts}
        solved_params = {
            pname: np.asarray(z[f"fit.{pname}"], dtype=np.float64).reshape(pshape)
            for pname, pshape in shapes.items()
        }

    held_loss = metrics["loss"]
    tail_loss = metrics["tail_loss"]
    tok_loss = metrics.get("tok_loss", held_loss * corpus.chars_per_token)
    tok_tail_loss = metrics.get("tok_tail_loss", tail_loss * corpus.chars_per_token)
    train_tok_obj = float(m_obj.group(1)) if m_obj else float("nan")
    tokens_seen = eff_steps * eff_batch * eff_spec.L
    chars_seen = int(round(tokens_seen * corpus.chars_per_token))

    tok_clen = clen if model == "bpe" else None
    numpy_diff = None
    if verify_numpy:
        ref_tail = char_loss_variant_numpy(
            solved_params,
            Xte,
            Yte,
            arch=exp.arch,
            nl=eff_spec.NL,
            token_char_lengths=tok_clen,
            start_pos=eff_spec.L2,
        )
        numpy_diff = abs(ref_tail - tail_loss)

    full_hold_tail = None
    full_hold_bpc = None
    if X_hold_full is not None and Y_hold_full is not None:
        if len(X_hold_full) == len(Xte) and np.array_equal(X_hold_full, Xte):
            full_hold_tail = tail_loss
        else:
            full_hold_tail = char_loss_variant_numpy(
                solved_params,
                X_hold_full,
                Y_hold_full,
                arch=exp.arch,
                nl=eff_spec.NL,
                token_char_lengths=tok_clen,
                start_pos=eff_spec.L2,
            )
        full_hold_bpc = nats_to_bpc(full_hold_tail)

    rec = {
        "id": exp.id,
        "seed": seed,
        "payoff_tier": exp.payoff_tier,
        "description": exp.description,
        "arch": exp.arch,
        "init_mode": exp.init_mode,
        "via": via_clause,
        "min_lr_ratio": exp.min_lr_ratio,
        "backend": active_backend,
        "params": n_params,
        "steps": eff_steps,
        "batch": eff_batch,
        "tokens_seen": tokens_seen,
        "chars_seen": chars_seen,
        "train_obj_tok_nats": train_tok_obj,
        "held_tok_nats": tok_loss,
        "tail_tok_nats": tok_tail_loss,
        "held_nats_per_char": held_loss,
        "tail_nats_per_char": tail_loss,
        "tail_bpc": nats_to_bpc(tail_loss),
        "full_hold_windows": int(len(X_hold_full)) if X_hold_full is not None else None,
        "full_hold_tail_nats_per_char": full_hold_tail,
        "full_hold_tail_bpc": full_hold_bpc,
        "elapsed_s": elapsed,
        "steps_per_sec": eff_steps / max(1e-6, elapsed),
        "ms_per_step": 1000.0 * elapsed / max(1, eff_steps),
        "numpy_tail_diff": numpy_diff,
        "out_npz": str(out_npz),
    }
    (exp_dir / "metrics.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


def _parse_seeds(seed_single: int, seeds_csv: str | None) -> list[int]:
    if not seeds_csv:
        return [int(seed_single)]
    out: list[int] = []
    for tok in seeds_csv.split(","):
        tok = tok.strip()
        if tok:
            v = int(tok)
            if v not in out:
                out.append(v)
    if not out:
        raise ValueError("--seeds must specify at least one integer seed")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sweep bigbabytalk convergence variations on sel2metal")
    ap.add_argument(
        "--round",
        type=int,
        choices=(0, 1, 2),
        default=2,
        help="Experiment round: 2 (default, payoff-ranked Round 2), 1 (original 13-run Round 1), or 0 (both)",
    )
    ap.add_argument("--model", choices=("bpe", "char"), default="bpe", help="Model family (default: bpe)")
    ap.add_argument("--rung", default="tiny", help="Ladder A rung name (default: tiny; e.g. tiny, A0)")
    ap.add_argument("--shards", default=None, help="Prepared shard directory (auto-detected if omitted)")
    ap.add_argument("--bpe-vocab", type=int, default=512, help="BPE vocab if auto-preparing local shards")
    ap.add_argument("--steps", type=int, default=850, help="Base optimizer steps (default: 850)")
    ap.add_argument("--batch", type=int, default=24, help="Base minibatch size (default: 24)")
    ap.add_argument(
        "--eval-windows",
        type=int,
        default=128,
        help="Held-out strided eval windows passed to sel2metal (default: 128; pass 0 for all holdout windows)",
    )
    ap.add_argument("--seed", type=int, default=0, help="Random seed when --seeds is omitted (default: 0)")
    ap.add_argument(
        "--seeds",
        default=None,
        help="Optional comma-separated multi-seed list (e.g. '0,1,2') reporting mean +/- std across seeds",
    )
    ap.add_argument(
        "--backend",
        default="metal-f32",
        help="sel2metal backend: metal-f32 (default, fastest GPU), metal-df64, auto, or cpu",
    )
    ap.add_argument(
        "--suite",
        choices=("quick", "all"),
        default="quick",
        help="'quick' runs the highest-payoff core experiments; 'all' runs the full round matrix",
    )
    ap.add_argument("--only", default=None, help="Comma-separated experiment IDs or substrings to run")
    ap.add_argument(
        "--out",
        default=None,
        help="Output directory (defaults to artifacts/sweeps/sel2metal_round2 for round 2, sel2metal_latest for round 1)",
    )
    ap.add_argument("--sel2metal", default=None, help="Explicit path to sel2metal binary")
    ap.add_argument(
        "--verify-numpy",
        action="store_true",
        help="Cross-check ALL solved checkpoints (every architecture) against float64 NumPy",
    )
    ap.add_argument("--dry-run", action="store_true", help="Compile all selected .sel variants to .metal without running training")
    ap.add_argument("--list", action="store_true", help="List available experiments and exit")
    args = ap.parse_args(argv)

    pool = get_experiments(args.round)
    if args.list:
        print(f"{'ID':<40} {'SUITE':<9} {'TIER':<9} {'ARCH':<28} {'INIT':<11} DESCRIPTION")
        for e in pool:
            print(
                f"{e.id:<40} {e.suite:<9} {e.payoff_tier:<9} {e.arch:<28} {e.init_mode:<11} {e.description}"
            )
        return 0

    if args.only:
        tokens = [t.strip() for t in args.only.split(",") if t.strip()]
        candidates = (ROUND1_EXPERIMENTS + ROUND2_EXPERIMENTS) if args.round == 0 else pool
        selected = [e for e in candidates if any(tok in e.id for tok in tokens)]
        if not selected:
            # Also search across both rounds if an explicit ID from the other round was requested
            both = ROUND1_EXPERIMENTS + ROUND2_EXPERIMENTS
            selected = [e for e in both if any(tok in e.id for tok in tokens)]
        if not selected:
            raise SystemExit(f"No experiments matched --only={args.only!r}")
    elif args.suite == "quick":
        selected = [e for e in pool if e.suite == "quick"]
    else:
        selected = list(pool)

    seeds = _parse_seeds(args.seed, args.seeds)
    multi_seed = len(seeds) > 1

    info = sel2metal_info(args.sel2metal)
    exe = find_sel2metal(args.sel2metal)
    s2m_backend = parse_sel2metal_backend_flag(args.backend)
    if not args.dry_run and s2m_backend in ("metal-f32", "metal-df64") and "no" in info["gpu"].lower():
        raise SystemExit(
            f"Metal GPU is not visible to this process ({info['gpu']}).\n"
            f"Run this script directly in your macOS terminal (outside any sandbox) "
            f"or pass --backend cpu."
        )

    spec = get_rung(args.rung)
    corpus = ensure_local_shards(args.model, args.shards, args.bpe_vocab)
    max_win = None if args.eval_windows <= 0 else int(args.eval_windows)
    Xte, Yte = make_eval_windows(
        corpus.open_hold(), spec.L, max_windows=max_win, stride=spec.L2
    )
    X_hold_all, Y_hold_all = make_eval_windows(
        corpus.open_hold(), spec.L, max_windows=None, stride=spec.L2
    )
    # Score 100% of strided holdout windows automatically whenever the full holdout split is compact (<= 1024 windows)
    X_full_opt = X_hold_all if len(X_hold_all) <= 1024 else None
    Y_full_opt = Y_hold_all if len(X_hold_all) <= 1024 else None

    default_out = (
        "artifacts/sweeps/sel2metal_round2"
        if args.round == 2
        else ("artifacts/sweeps/sel2metal_latest" if args.round == 1 else "artifacts/sweeps/sel2metal_combined")
    )
    out_dir = Path(args.out) if args.out is not None else Path(default_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_runs = len(selected) * len(seeds)
    print(f"sel2metal : {info['binary']} ({info['version']})", flush=True)
    print(f"GPU       : {info['gpu']}", flush=True)
    print(f"Backend   : {s2m_backend}{' (dry-run shader emit)' if args.dry_run else ''}", flush=True)
    print(
        f"Workload  : round={args.round}, model={args.model} (V={corpus.vocab_size}, {corpus.chars_per_token:.2f} chars/tok), "
        f"rung={spec.name} (L={spec.L}, DM={spec.DM}, NL={spec.NL}), "
        f"base_steps={args.steps}, base_batch={args.batch}, eval_windows={len(Xte)} "
        f"(full_hold_windows={len(X_hold_all)}), seeds={seeds}",
        flush=True,
    )
    print(f"Running {len(selected)} variant(s) x {len(seeds)} seed(s) = {total_runs} run(s) -> {out_dir}\n", flush=True)

    results: list[dict] = []
    control_by_seed: dict[int, float] = {}
    run_counter = 0
    sweep_t0 = time.time()

    for exp in selected:
        for sd in seeds:
            run_counter += 1
            seed_tag = f" [seed={sd}]" if multi_seed else ""
            print(
                f"[{run_counter}/{total_runs}] {exp.id}{seed_tag} ({exp.payoff_tier}) — {exp.description}",
                flush=True,
            )
            rec = run_one_experiment(
                exp,
                exe=exe,
                model=args.model,
                spec=spec,
                corpus=corpus,
                Xte=Xte,
                Yte=Yte,
                X_hold_full=X_full_opt,
                Y_hold_full=Y_full_opt,
                steps=args.steps,
                batch=args.batch,
                seed=sd,
                s2m_backend=s2m_backend,
                out_dir=out_dir,
                dry_run=args.dry_run,
                verify_numpy=args.verify_numpy,
                multi_seed_mode=multi_seed,
            )
            results.append(rec)
            if args.dry_run:
                print(
                    f"      compiled {rec['metal_bytes']:,} B .metal ({rec['kernels']} kernels, "
                    f"{rec['params']:,} params) in {rec['compile_s']:.2f}s | via: {rec['via']}",
                    flush=True,
                )
                continue

            if sd not in control_by_seed and (
                exp.payoff_tier == "control" or exp.id.startswith(("01_", "r2_01_"))
            ):
                control_by_seed[sd] = rec["tail_nats_per_char"]

            delta_str = ""
            if sd in control_by_seed:
                d = rec["tail_nats_per_char"] - control_by_seed[sd]
                delta_str = f" (vs control {d:+.4f})"

            full_str = ""
            if rec["full_hold_tail_nats_per_char"] is not None:
                full_str = f" | full_hold={rec['full_hold_tail_nats_per_char']:.4f}"

            np_str = ""
            if rec["numpy_tail_diff"] is not None:
                np_str = f" | np_diff={rec['numpy_tail_diff']:.2e}"

            done_el = time.time() - sweep_t0
            rem_runs = total_runs - run_counter
            eta_s = (done_el / run_counter) * rem_runs if run_counter > 0 else 0.0
            eta_str = f" | ETA {eta_s:.0f}s" if rem_runs > 0 else ""

            print(
                f"      tail={rec['tail_nats_per_char']:.4f} nats/c{delta_str}{full_str} | "
                f"bpc={rec['tail_bpc']:.4f} | params={rec['params']:,} | "
                f"{rec['elapsed_s']:.2f}s ({rec['ms_per_step']:.1f} ms/step){np_str}{eta_str}",
                flush=True,
            )

    # Aggregate per-variant summary across seeds
    by_exp: dict[str, list[dict]] = {}
    for r in results:
        by_exp.setdefault(r["id"], []).append(r)

    aggregated: list[dict] = []
    if not args.dry_run and results:
        for eid, recs in by_exp.items():
            tails = [x["tail_nats_per_char"] for x in recs]
            fulls = [
                x["full_hold_tail_nats_per_char"]
                for x in recs
                if x["full_hold_tail_nats_per_char"] is not None
            ]
            ms_vals = [x["ms_per_step"] for x in recs]
            np_diffs = [x["numpy_tail_diff"] for x in recs if x["numpy_tail_diff"] is not None]
            aggregated.append(
                {
                    "id": eid,
                    "payoff_tier": recs[0]["payoff_tier"],
                    "arch": recs[0]["arch"],
                    "init_mode": recs[0]["init_mode"],
                    "params": recs[0]["params"],
                    "n_seeds": len(recs),
                    "tail_mean": statistics.fmean(tails),
                    "tail_std": statistics.stdev(tails) if len(tails) > 1 else 0.0,
                    "tail_bpc_mean": nats_to_bpc(statistics.fmean(tails)),
                    "full_hold_tail_mean": statistics.fmean(fulls) if fulls else None,
                    "full_hold_tail_std": statistics.stdev(fulls) if len(fulls) > 1 else 0.0,
                    "ms_per_step_mean": statistics.fmean(ms_vals),
                    "max_numpy_tail_diff": max(np_diffs) if np_diffs else None,
                }
            )

    summary_path = out_dir / "summary.json"
    summary_payload = {
        "round": args.round,
        "model": args.model,
        "rung": spec.name,
        "vocab_size": corpus.vocab_size,
        "chars_per_token": corpus.chars_per_token,
        "base_steps": args.steps,
        "base_batch": args.batch,
        "eval_windows": len(Xte),
        "full_hold_windows": len(X_hold_all),
        "seeds": seeds,
        "backend": s2m_backend,
        "dry_run": args.dry_run,
        "aggregated": aggregated,
        "results": results,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    if not args.dry_run and aggregated:
        ranked = sorted(aggregated, key=lambda r: r["tail_mean"])
        ctrl_candidates = [
            r["tail_mean"]
            for r in aggregated
            if r["payoff_tier"] == "control" or r["id"].startswith(("01_", "r2_01_"))
        ]
        ctrl_base = ctrl_candidates[0] if ctrl_candidates else ranked[-1]["tail_mean"]

        print("\nLeaderboard (sorted by held-out strided tail_loss in nats/char, lower is better):", flush=True)
        if multi_seed:
            print(
                f"{'RANK':<5} {'EXPERIMENT':<40} {'TAIL MEAN+/-STD':>18} {'VS CTRL':>9} "
                f"{'FULL-HOLD':>11} {'BPC':>7} {'PARAMS':>9} {'MS/STEP':>8}",
                flush=True,
            )
            for rank, r in enumerate(ranked, start=1):
                delta = r["tail_mean"] - ctrl_base
                fh = f"{r['full_hold_tail_mean']:.4f}" if r["full_hold_tail_mean"] is not None else "   n/a"
                t_col = f"{r['tail_mean']:.4f}+/-{r['tail_std']:.4f}"
                print(
                    f"{rank:<5} {r['id']:<40} {t_col:>18} {delta:>+9.4f} "
                    f"{fh:>11} {r['tail_bpc_mean']:>7.3f} {r['params']:>9,} {r['ms_per_step_mean']:>7.1f}",
                    flush=True,
                )
        else:
            print(
                f"{'RANK':<5} {'EXPERIMENT':<40} {'TAIL (nats/c)':>14} {'VS CTRL':>9} "
                f"{'FULL-HOLD':>11} {'BPC':>7} {'PARAMS':>9} {'MS/STEP':>8}",
                flush=True,
            )
            for rank, r in enumerate(ranked, start=1):
                delta = r["tail_mean"] - ctrl_base
                fh = f"{r['full_hold_tail_mean']:.4f}" if r["full_hold_tail_mean"] is not None else "   n/a"
                print(
                    f"{rank:<5} {r['id']:<40} {r['tail_mean']:>14.4f} {delta:>+9.4f} "
                    f"{fh:>11} {r['tail_bpc_mean']:>7.3f} {r['params']:>9,} {r['ms_per_step_mean']:>7.1f}",
                    flush=True,
                )
        if args.verify_numpy:
            diffs = [r["max_numpy_tail_diff"] for r in ranked if r["max_numpy_tail_diff"] is not None]
            if diffs:
                print(
                    f"\nFloat64 NumPy verification: {len(diffs)}/{len(ranked)} variants checked; "
                    f"max |sel2metal - numpy| = {max(diffs):.2e} nats/char",
                    flush=True,
                )
        print(f"Saved full leaderboard & per-run weights to: {summary_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
