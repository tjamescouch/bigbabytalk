"""Independent pure-NumPy float64 reference for the `models/` family (no SEL, no JAX).

Provides:
  1. Parameter initialization matching sel's Module.init scale (1 / sqrt(fan_in)).
  2. Exact forward pass, token-level `loss` / `tail_loss`, and exact
     character-normalized `char_loss` / `char_tail_loss` matching both
     `models/char.sel` (Clen = 1) and `models/bpe.sel` (Clen = token char lengths).
  3. Exact analytical vectorized backpropagation (`loss_and_grad`).
  4. Streaming / 64-bit count-based character n-gram baselines (orders 1..4).
"""
from __future__ import annotations

import math
import numpy as np

from .rungs import RungSpec, param_shapes


def init_params_numpy(spec: RungSpec, vocab_size: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Initialize all module parameters of `models/char.sel` or `models/bpe.sel` in float64."""
    rng = np.random.default_rng(seed)
    shapes = param_shapes(
        V=vocab_size, L=spec.L, DM=spec.DM, DK=spec.DK,
        NH=spec.NH, DH=spec.DH, NL=spec.NL,
    )
    params: dict[str, np.ndarray] = {}
    for name, shp in shapes.items():
        if len(shp) >= 2:
            scale = 1.0 / math.sqrt(shp[-1])
            params[name] = (rng.standard_normal(shp) * scale).astype(np.float64)
        else:
            params[name] = np.zeros(shp, dtype=np.float64)
    return params


def _layernorm_fwd(x: np.ndarray, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    mu = x.mean(axis=-1, keepdims=True)
    d = x - mu
    var = (d * d).mean(axis=-1, keepdims=True)
    r = 1.0 / np.sqrt(var + eps)
    return d * r, r


def _layernorm_bwd(dout: np.ndarray, x_hat: np.ndarray, r: np.ndarray) -> np.ndarray:
    return r * (
        dout
        - dout.mean(axis=-1, keepdims=True)
        - x_hat * (dout * x_hat).mean(axis=-1, keepdims=True)
    )


def softmax(s: np.ndarray) -> np.ndarray:
    m = s.max(axis=-1, keepdims=True)
    e = np.exp(s - m)
    return e / e.sum(axis=-1, keepdims=True)


def forward_batch(params: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """Logits (B, L, V) for integer token windows X of shape (B, L)."""
    X = np.asarray(X, dtype=np.int64)
    single = X.ndim == 1
    if single:
        X = X[None, :]
    h = params["embed0.Em"][X] + params["posenc0.P"][None, :, :]
    B, L, DM = h.shape
    future_bias = np.triu(np.full((L, L), -1e9, dtype=h.dtype), 1)[None, None, :, :]
    b = 0
    while f"attn{b}.Wq" in params:
        Wq = params[f"attn{b}.Wq"]
        Wk = params[f"attn{b}.Wk"]
        Wv = params[f"attn{b}.Wv"]
        Wo = params[f"attn{b}.Wo"]
        nh, dk, _ = Wq.shape
        n, _ = _layernorm_fwd(h)
        n_2d = n.reshape(B * L, DM)
        q = (n_2d @ Wq.reshape(nh * dk, DM).T).reshape(B, L, nh, dk).transpose(0, 2, 1, 3)
        k = (n_2d @ Wk.reshape(nh * dk, DM).T).reshape(B, L, nh, dk).transpose(0, 2, 1, 3)
        v = (n_2d @ Wv.reshape(nh * dk, DM).T).reshape(B, L, nh, dk).transpose(0, 2, 1, 3)
        s = (q @ k.transpose(0, 1, 3, 2) + future_bias) * (1.0 / math.sqrt(dk))
        att = (softmax(s) @ v).transpose(0, 2, 1, 3).reshape(B * L, nh * dk)
        Wo_2d = Wo.transpose(1, 0, 2).reshape(DM, nh * dk)
        h = h + (att @ Wo_2d.T).reshape(B, L, DM)

        W1 = params[f"ffn{b}.W1"]
        b1 = params[f"ffn{b}.b1"]
        W2 = params[f"ffn{b}.W2"]
        b2 = params[f"ffn{b}.b2"]
        n2, _ = _layernorm_fwd(h)
        act = np.maximum((n2.reshape(B * L, DM) @ W1.T) + b1, 0.0)
        h = h + (act @ W2.T).reshape(B, L, DM) + b2
        b += 1

    nf, _ = _layernorm_fwd(h)
    logits = (nf.reshape(B * L, DM) @ params["out0.Wo"].T).reshape(B, L, -1)
    return logits[0] if single else logits


def forward(params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Logits (L, V) for one window (L,) or (B, L, V) for batch (B, L)."""
    return forward_batch(params, x)


def loss(params: dict[str, np.ndarray], X: np.ndarray, Y: np.ndarray, start_pos: int = 0, batch_chunk: int = 64) -> float:
    """Mean next-token cross-entropy (nats/token; equals nats/char when tokens are chars)."""
    X = np.asarray(X, dtype=np.int64)
    Y = np.asarray(Y, dtype=np.int64)
    n = len(X)
    total = 0.0
    for s in range(0, n, batch_chunk):
        xb = X[s:s + batch_chunk]
        yb = Y[s:s + batch_chunk, start_pos:]
        logits = forward_batch(params, xb)[:, start_pos:, :]
        m = logits.max(axis=-1, keepdims=True)
        logp = logits - m - np.log(np.exp(logits - m).sum(axis=-1, keepdims=True))
        picked = np.take_along_axis(logp, yb[:, :, None], axis=-1)[..., 0]
        total += float((-picked).mean(axis=-1).sum())
    return total / n


def tail_loss(params: dict[str, np.ndarray], X: np.ndarray, Y: np.ndarray, L2: int | None = None) -> float:
    """Strided-tail next-token cross-entropy (nats/token)."""
    L = X.shape[1]
    start = (L // 2) if L2 is None else int(L2)
    return loss(params, X, Y, start_pos=start)


def both_losses(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    L2: int | None = None,
    batch_chunk: int = 64,
) -> tuple[float, float]:
    """Compute (full_tok_loss, tail_tok_loss) in a single forward pass over (X, Y)."""
    X = np.asarray(X, dtype=np.int64)
    Y = np.asarray(Y, dtype=np.int64)
    n = len(X)
    L = X.shape[1]
    start = (L // 2) if L2 is None else int(L2)
    full_total = 0.0
    tail_total = 0.0
    for s in range(0, n, batch_chunk):
        xb = X[s : s + batch_chunk]
        yb = Y[s : s + batch_chunk]
        logits = forward_batch(params, xb)
        m = logits.max(axis=-1, keepdims=True)
        logp = logits - m - np.log(np.exp(logits - m).sum(axis=-1, keepdims=True))
        nll = -np.take_along_axis(logp, yb[:, :, None], axis=-1)[..., 0]
        full_total += float(nll.mean(axis=-1).sum())
        tail_total += float(nll[:, start:].mean(axis=-1).sum())
    return full_total / n, tail_total / n


def char_loss(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    token_char_lengths: np.ndarray | None = None,
    start_pos: int = 0,
    batch_chunk: int = 64,
) -> float:
    """Exact character-normalized cross-entropy (nats/char) matching `loss` in
    `models/char.sel` (Clen = 1) and `models/bpe.sel` (`(E +[i] xent) / (E +[i] Clen[y[i]])`)."""
    tok_l = loss(params, X, Y, start_pos=start_pos, batch_chunk=batch_chunk)
    if token_char_lengths is None:
        return tok_l
    clen = np.asarray(token_char_lengths, dtype=np.float64)
    ys = np.asarray(Y[:, start_pos:], dtype=np.int64)
    mean_chars_per_tok = float(clen[ys].mean())
    return tok_l / max(1e-12, mean_chars_per_tok)


def char_tail_loss(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    token_char_lengths: np.ndarray | None = None,
    L2: int | None = None,
) -> float:
    """Exact character-normalized strided-tail loss (nats/char) matching `tail_loss`
    in `models/char.sel` and `models/bpe.sel`."""
    L = X.shape[1]
    start = (L // 2) if L2 is None else int(L2)
    return char_loss(params, X, Y, token_char_lengths=token_char_lengths, start_pos=start)


def _estimate_moving_block_size(residuals: np.ndarray) -> int:
    """Estimate circular moving-block bootstrap length via Geyer's (1992) initial
    positive sequence integrated autocorrelation time on window influence residuals.

    Strided evaluation windows (`stride = L // 2`) overlap by 50% and contiguous
    windows from the same document/play/conversation tree share style and perplexity.
    IID window resampling (`block_size = 1`) underestimates variance whenever multi-
    window documents cluster together; Geyer's paired-lag positive-sequence sum adapts
    `block_size` from `1` on uncorrelated windows up to `n // 6` on long plays/articles.
    """
    r = np.asarray(residuals, dtype=np.float64).ravel()
    n = int(r.size)
    if n < 12:
        return 1
    rc = r - float(np.mean(r))
    var = float(np.dot(rc, rc))
    if var <= 1e-18:
        return 1

    max_lag = min(n // 3, 256)
    tau = 1.0
    for m in range(1, (max_lag // 2) + 1):
        k1 = 2 * m - 1
        k2 = 2 * m
        rho1 = float(np.dot(rc[:-k1], rc[k1:])) / var
        rho2 = (float(np.dot(rc[:-k2], rc[k2:])) / var) if k2 < n else 0.0
        pair = rho1 + rho2
        if pair <= 0.0:
            break
        tau += 2.0 * pair
    max_block = max(1, n // 6)
    return int(max(1, min(max_block, round(tau))))


def bootstrap_char_loss_interval(
    win_nats: np.ndarray,
    win_chars: np.ndarray,
    *,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
    block_size: int | None = None,
) -> tuple[float, float, float]:
    """Autocorrelation-aware circular moving-block ratio-of-sums bootstrap interval
    `(point_est, ci_lo, ci_hi)` over per-window total nats `win_nats` and decoded
    character counts `win_chars`.

    When `block_size is None` (default), estimates block length automatically from the
    linearized ratio influence residuals `win_nats - point * win_chars` so contiguous
    overlapping windows from whole plays, articles, or trees are resampled in coherent
    blocks rather than treated as independent draws.
    """
    wn = np.asarray(win_nats, dtype=np.float64).ravel()
    wc = np.asarray(win_chars, dtype=np.float64).ravel()
    if wn.size == 0 or wn.shape != wc.shape:
        raise ValueError(f"Invalid window arrays for bootstrap: {wn.shape} vs {wc.shape}")
    denom = max(1e-12, float(np.sum(wc)))
    point = float(np.sum(wn) / denom)
    if wn.size == 1 or int(n_boot) <= 0:
        return point, point, point

    n_w = int(wn.size)
    b_len = (
        _estimate_moving_block_size(wn - point * wc)
        if block_size is None
        else max(1, min(n_w, int(block_size)))
    )
    rng = np.random.default_rng(int(seed))
    n_b = int(n_boot)
    boot_vals = np.empty((n_b,), dtype=np.float64)
    chunk = max(1, min(250, n_b))

    if b_len <= 1:
        for s in range(0, n_b, chunk):
            e = min(n_b, s + chunk)
            idx = rng.integers(0, n_w, size=(e - s, n_w))
            num_b = np.sum(wn[idx], axis=1)
            den_b = np.maximum(1e-12, np.sum(wc[idx], axis=1))
            boot_vals[s:e] = num_b / den_b
    else:
        n_blocks = (n_w + b_len - 1) // b_len
        offsets = np.arange(b_len, dtype=np.int64)[None, None, :]
        for s in range(0, n_b, chunk):
            e = min(n_b, s + chunk)
            starts = rng.integers(0, n_w, size=(e - s, n_blocks, 1), dtype=np.int64)
            idx = ((starts + offsets) % n_w).reshape(e - s, n_blocks * b_len)[:, :n_w]
            num_b = np.sum(wn[idx], axis=1)
            den_b = np.maximum(1e-12, np.sum(wc[idx], axis=1))
            boot_vals[s:e] = num_b / den_b

    alpha = 0.5 * (1.0 - float(np.clip(ci, 1e-3, 1.0 - 1e-6)))
    lo, hi = np.percentile(boot_vals, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return point, float(lo), float(hi)


def char_tail_loss_with_ci(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    token_char_lengths: np.ndarray | None = None,
    L2: int | None = None,
    *,
    batch_chunk: int = 64,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float | int]:
    """Evaluate `char_tail_loss` and a ratio-of-sums bootstrap confidence interval
    over evaluation windows `(X, Y)` in `float64`.
    """
    X_i = np.asarray(X, dtype=np.int64)
    Y_i = np.asarray(Y, dtype=np.int64)
    L = int(X_i.shape[1])
    start = (L // 2) if L2 is None else int(L2)
    clen = (
        np.asarray(token_char_lengths, dtype=np.float64)
        if token_char_lengths is not None
        else None
    )
    win_nats_parts: list[np.ndarray] = []
    win_chars_parts: list[np.ndarray] = []
    for s in range(0, len(X_i), batch_chunk):
        xb = X_i[s : s + batch_chunk]
        yb = Y_i[s : s + batch_chunk, start:]
        logits = forward_batch(params, xb)[:, start:, :]
        m = logits.max(axis=-1, keepdims=True)
        logp = logits - m - np.log(np.exp(logits - m).sum(axis=-1, keepdims=True))
        picked = np.take_along_axis(logp, yb[:, :, None], axis=-1)[..., 0]
        win_nats_parts.append(np.sum(-picked, axis=-1, dtype=np.float64))
        if clen is not None:
            win_chars_parts.append(np.sum(clen[yb], axis=-1, dtype=np.float64))
        else:
            win_chars_parts.append(np.full((len(xb),), float(L - start), dtype=np.float64))
    wn = np.concatenate(win_nats_parts)
    wc = np.concatenate(win_chars_parts)
    pt, lo, hi = bootstrap_char_loss_interval(wn, wc, n_boot=n_boot, ci=ci, seed=seed)
    return {
        "nats_per_char": pt,
        "ci_lo": lo,
        "ci_hi": hi,
        "n_windows": int(len(wn)),
    }


def loss_and_grad(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    start_pos: int = 0,
) -> tuple[float, dict[str, np.ndarray]]:
    """Exact float64 value and gradient of mean token cross-entropy on batch (X, Y)."""
    X = np.asarray(X, dtype=np.int64)
    Y = np.asarray(Y, dtype=np.int64)
    B, L = X.shape
    future = np.triu(np.ones((L, L), dtype=bool), 1)[None, None, :, :]

    h = params["embed0.Em"][X] + params["posenc0.P"][None, :, :]
    cache = []
    n_blocks = 0
    while f"attn{n_blocks}.Wq" in params:
        b = n_blocks
        Wq, Wk, Wv, Wo = (params[f"attn{b}.{k}"] for k in ("Wq", "Wk", "Wv", "Wo"))
        dk = Wq.shape[1]
        scale = 1.0 / math.sqrt(dk)
        n_hat, r_attn = _layernorm_fwd(h)
        q = np.einsum("hkd,bid->bhik", Wq, n_hat)
        k = np.einsum("hkd,bjd->bhjk", Wk, n_hat)
        v = np.einsum("hkd,bjd->bhjk", Wv, n_hat)
        s = (np.einsum("bhik,bhjk->bhij", q, k) - 1e9 * future) * scale
        p = softmax(s)
        att = np.einsum("bhij,bhjk->bhik", p, v)
        h_mid = h + np.einsum("hdk,bhik->bid", Wo, att)

        W1, b1, W2, b2 = (params[f"ffn{b}.{k}"] for k in ("W1", "b1", "W2", "b2"))
        n2_hat, r_ffn = _layernorm_fwd(h_mid)
        pre = np.einsum("ud,bid->biu", W1, n2_hat) + b1
        act = np.maximum(pre, 0.0)
        h = h_mid + np.einsum("du,biu->bid", W2, act) + b2
        cache.append((n_hat, r_attn, q, k, v, p, att, scale, n2_hat, r_ffn, pre, act))
        n_blocks += 1

    nf_hat, r_out = _layernorm_fwd(h)
    Wo_out = params["out0.Wo"]
    logits = np.einsum("vd,bid->biv", Wo_out, nf_hat)

    scored = L - start_pos
    logits_s = logits[:, start_pos:, :]
    m = logits_s.max(axis=-1, keepdims=True)
    shifted = logits_s - m
    exp_s = np.exp(shifted)
    sum_exp = exp_s.sum(axis=-1, keepdims=True)
    logp = shifted - np.log(sum_exp)
    ys = Y[:, start_pos:]
    picked = np.take_along_axis(logp, ys[:, :, None], axis=-1)[..., 0]
    val = float((-picked).mean())

    probs_s = exp_s / sum_exp
    dlogits = np.zeros_like(logits)
    dlogits_s = probs_s.copy()
    np.add.at(
        dlogits_s,
        (np.arange(B)[:, None], np.arange(scored)[None, :], ys),
        -1.0,
    )
    dlogits[:, start_pos:, :] = dlogits_s / float(B * scored)

    grads: dict[str, np.ndarray] = {}
    grads["out0.Wo"] = np.einsum("biv,bid->vd", dlogits, nf_hat)
    dnf = np.einsum("vd,biv->bid", Wo_out, dlogits)
    dh = _layernorm_bwd(dnf, nf_hat, r_out)

    for b in range(n_blocks - 1, -1, -1):
        n_hat, r_attn, q, k, v, p, att, scale, n2_hat, r_ffn, pre, act = cache[b]
        W1, W2 = params[f"ffn{b}.W1"], params[f"ffn{b}.W2"]
        grads[f"ffn{b}.b2"] = dh.sum(axis=(0, 1))
        grads[f"ffn{b}.W2"] = np.einsum("bid,biu->du", dh, act)
        dact = np.einsum("du,bid->biu", W2, dh)
        dpre = np.where(pre > 0.0, dact, 0.0)
        grads[f"ffn{b}.b1"] = dpre.sum(axis=(0, 1))
        grads[f"ffn{b}.W1"] = np.einsum("biu,bid->ud", dpre, n2_hat)
        dn2 = np.einsum("ud,biu->bid", W1, dpre)
        dh_mid = dh + _layernorm_bwd(dn2, n2_hat, r_ffn)

        Wq, Wk, Wv, Wo = (params[f"attn{b}.{nm}"] for nm in ("Wq", "Wk", "Wv", "Wo"))
        grads[f"attn{b}.Wo"] = np.einsum("bid,bhik->hdk", dh_mid, att)
        datt = np.einsum("hdk,bid->bhik", Wo, dh_mid)
        dp = np.einsum("bhik,bhjk->bhij", datt, v)
        dv = np.einsum("bhij,bhik->bhjk", p, datt)
        ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True)) * scale
        dq = np.einsum("bhij,bhjk->bhik", ds, k)
        dk_t = np.einsum("bhij,bhik->bhjk", ds, q)
        grads[f"attn{b}.Wq"] = np.einsum("bhik,bid->hkd", dq, n_hat)
        grads[f"attn{b}.Wk"] = np.einsum("bhjk,bjd->hkd", dk_t, n_hat)
        grads[f"attn{b}.Wv"] = np.einsum("bhjk,bjd->hkd", dv, n_hat)
        dn = (
            np.einsum("hkd,bhik->bid", Wq, dq)
            + np.einsum("hkd,bhjk->bjd", Wk, dk_t)
            + np.einsum("hkd,bhjk->bjd", Wv, dv)
        )
        dh = dh_mid + _layernorm_bwd(dn, n_hat, r_attn)

    grads["posenc0.P"] = dh.sum(axis=0)
    dEm = np.zeros_like(params["embed0.Em"])
    np.add.at(dEm, X, dh)
    grads["embed0.Em"] = dEm
    return val, grads


def sample(
    params: dict[str, np.ndarray],
    prompt_ids: np.ndarray,
    n_tokens: int,
    rng: np.random.Generator,
    temperature: float = 0.8,
) -> np.ndarray:
    """Autoregressively sample `n_tokens` token ids following `prompt_ids`."""
    L = params["posenc0.P"].shape[0]
    pad_id = int(prompt_ids[0]) if len(prompt_ids) else 0
    ids = list(int(x) for x in prompt_ids)
    if len(ids) < L:
        cur = list(ids)
        for _ in range(n_tokens):
            if len(cur) < L:
                win = np.asarray(cur + [pad_id] * (L - len(cur)), dtype=np.int64)
                logits = forward_batch(params, win)[len(cur) - 1]
            else:
                win = np.asarray(cur[-L:], dtype=np.int64)
                logits = forward_batch(params, win)[-1]
            if temperature <= 0.0:
                nxt = int(np.argmax(logits))
            else:
                p = softmax(logits / temperature)
                nxt = int(rng.choice(len(p), p=p))
            cur.append(nxt)
        return np.asarray(cur[len(ids):], dtype=np.int32)

    for _ in range(n_tokens):
        logits = forward_batch(params, np.asarray(ids[-L:], dtype=np.int64))[-1]
        if temperature <= 0.0:
            nxt = int(np.argmax(logits))
        else:
            p = softmax(logits / temperature)
            nxt = int(rng.choice(len(p), p=p))
        ids.append(nxt)
    return np.asarray(ids[len(prompt_ids):], dtype=np.int32)


def sample_until_chars(
    params: dict[str, np.ndarray],
    prompt_ids: np.ndarray,
    target_chars: int,
    decode_fn,
    rng: np.random.Generator,
    temperature: float = 0.8,
) -> str:
    """Autoregressively sample tokens (char or BPE) until at least `target_chars`
    decoded characters have been generated, returning the trimmed continuation."""
    L = params["posenc0.P"].shape[0]
    pad_id = int(prompt_ids[0]) if len(prompt_ids) else 0
    cur = list(int(x) for x in prompt_ids)
    gen: list[int] = []
    acc_chars = 0
    max_steps = max(target_chars + 16, 1)
    for _ in range(max_steps):
        if len(cur) < L:
            win = np.asarray(cur + [pad_id] * (L - len(cur)), dtype=np.int64)
            logits = forward_batch(params, win)[len(cur) - 1]
        else:
            win = np.asarray(cur[-L:], dtype=np.int64)
            logits = forward_batch(params, win)[-1]
        if temperature <= 0.0:
            nxt = int(np.argmax(logits))
        else:
            p = softmax(logits / temperature)
            nxt = int(rng.choice(len(p), p=p))
        cur.append(nxt)
        gen.append(nxt)
        acc_chars += len(decode_fn([nxt]))
        if acc_chars >= target_chars:
            break
    return decode_fn(gen)[:target_chars]


def ngram_loss(
    train_ids: np.ndarray,
    test_ids: np.ndarray,
    order: int,
    vocab: int,
    alpha: float = 0.1,
    chunk_size: int = 8_000_000,
) -> float:
    """Held-out cross-entropy (nats/char) of an order-n count model (n >= 1)."""
    if order < 1:
        raise ValueError("order must be >= 1 (1=unigram, 2=bigram, 3=trigram, 4=4-gram)")
    if order == 1:
        counts = np.zeros(vocab, dtype=np.int64)
        n_tr = int(train_ids.shape[0])
        for start in range(0, n_tr, chunk_size):
            sl = np.asarray(train_ids[start:min(start + chunk_size, n_tr)], dtype=np.int64)
            counts += np.bincount(sl, minlength=vocab)
        probs = (counts + alpha) / (counts.sum() + alpha * vocab)
        te = np.asarray(test_ids, dtype=np.int64)
        return float((-np.log(probs[te])).mean())

    ctx_len = order - 1
    powers = vocab ** np.arange(ctx_len, -1, -1, dtype=np.int64)
    dense_space = int(vocab) ** int(order)

    def encode_windows(arr: np.ndarray) -> np.ndarray:
        w = np.lib.stride_tricks.sliding_window_view(np.asarray(arr, dtype=np.int64), order)
        return w @ powers

    # Fast dense O(N) C-level bincount path whenever vocab^order <= 16,777,216 (orders 2 & 3 on char V<=256)
    if dense_space <= 16_777_216:
        joint_dense = np.zeros(dense_space, dtype=np.int64)
        n_tr = int(train_ids.shape[0])
        step = max(order + 1, chunk_size * 4)
        pos = 0
        while pos + order <= n_tr:
            end = min(n_tr, pos + step + ctx_len)
            codes = encode_windows(train_ids[pos:end])
            joint_dense += np.bincount(codes, minlength=dense_space)
            pos += step
        ctx_dense = joint_dense.reshape(dense_space // vocab, vocab).sum(axis=1)
        tq = encode_windows(test_ids)
        nats = -np.log((joint_dense[tq] + alpha) / (ctx_dense[tq // vocab] + alpha * vocab))
        return float(nats.mean())

    # Fast test-context-filtered C bincount path for order >= 4 whenever vocab^(order-1) <= 16,777,216
    ctx_space = int(vocab) ** int(ctx_len)
    tq = encode_windows(test_ids)
    tq_ctx = tq // vocab
    uniq_ctx, inv_te = np.unique(tq_ctx, return_inverse=True)
    n_active_ctx = int(uniq_ctx.shape[0])
    if ctx_space <= 16_777_216 and n_active_ctx * int(vocab) <= 33_554_432:
        ctx_slot = np.zeros(ctx_space, dtype=np.int32)
        ctx_slot[uniq_ctx] = np.arange(1, n_active_ctx + 1, dtype=np.int32)
        ctx_powers = powers[:-1] // vocab
        joint_active = np.zeros(n_active_ctx * int(vocab), dtype=np.int64)
        n_tr = int(train_ids.shape[0])
        step = max(order + 1, chunk_size * 4)
        pos = 0
        while pos + order <= n_tr:
            end = min(n_tr, pos + step + ctx_len)
            w = np.lib.stride_tricks.sliding_window_view(
                np.asarray(train_ids[pos:end], dtype=np.int64), order
            )
            c_codes = w[:, :-1] @ ctx_powers
            slots = ctx_slot[c_codes]
            mask = slots > 0
            if np.any(mask):
                active_codes = (slots[mask].astype(np.int64) - 1) * int(vocab) + w[mask, -1]
                joint_active += np.bincount(active_codes, minlength=n_active_ctx * int(vocab))
            pos += step
        ctx_totals = joint_active.reshape(n_active_ctx, int(vocab)).sum(axis=1)
        te_last = np.asarray(test_ids[ctx_len:], dtype=np.int64)
        te_joint_idx = inv_te * int(vocab) + te_last
        nats = -np.log(
            (joint_active[te_joint_idx] + alpha) / (ctx_totals[inv_te] + alpha * vocab)
        )
        return float(nats.mean())

    joint_counts: dict[int, int] = {}
    n_tr = int(train_ids.shape[0])
    step = max(order + 1, chunk_size * 4)
    pos = 0
    while pos + order <= n_tr:
        end = min(n_tr, pos + step + ctx_len)
        codes = encode_windows(train_ids[pos:end])
        uniq, cnts = np.unique(codes, return_counts=True)
        for u, c in zip(uniq.tolist(), cnts.tolist()):
            joint_counts[u] = joint_counts.get(u, 0) + c
        pos += step

    ju = np.array(sorted(joint_counts), dtype=np.int64)
    jn = np.array([joint_counts[k] for k in ju], dtype=np.int64)

    ctx_codes = ju // vocab
    cu, inv = np.unique(ctx_codes, return_inverse=True)
    cn = np.bincount(inv, weights=jn).astype(np.int64)

    def lookup(uniq: np.ndarray, counts: np.ndarray, q: np.ndarray) -> np.ndarray:
        if len(uniq) == 0:
            return np.zeros_like(q)
        k = np.searchsorted(uniq, q)
        k = np.clip(k, 0, len(uniq) - 1)
        return np.where(uniq[k] == q, counts[k], 0)

    tq = encode_windows(test_ids)
    nats = -np.log((lookup(ju, jn, tq) + alpha) / (lookup(cu, cn, tq // vocab) + alpha * vocab))
    return float(nats.mean())
