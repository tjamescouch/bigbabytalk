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
    L = h.shape[1]
    future = np.triu(np.ones((L, L), dtype=bool), 1)[None, None, :, :]
    b = 0
    while f"attn{b}.Wq" in params:
        Wq = params[f"attn{b}.Wq"]
        Wk = params[f"attn{b}.Wk"]
        Wv = params[f"attn{b}.Wv"]
        Wo = params[f"attn{b}.Wo"]
        dk = Wq.shape[1]
        n, _ = _layernorm_fwd(h)
        q = np.einsum("hkd,bid->bhik", Wq, n)
        k = np.einsum("hkd,bjd->bhjk", Wk, n)
        v = np.einsum("hkd,bjd->bhjk", Wv, n)
        s = (np.einsum("bhik,bhjk->bhij", q, k) - 1e9 * future) / math.sqrt(dk)
        att = np.einsum("bhij,bhjk->bhik", softmax(s), v)
        h = h + np.einsum("hdk,bhik->bid", Wo, att)

        W1 = params[f"ffn{b}.W1"]
        b1 = params[f"ffn{b}.b1"]
        W2 = params[f"ffn{b}.W2"]
        b2 = params[f"ffn{b}.b2"]
        n2, _ = _layernorm_fwd(h)
        act = np.maximum(np.einsum("ud,bid->biu", W1, n2) + b1, 0.0)
        h = h + np.einsum("du,biu->bid", W2, act) + b2
        b += 1

    nf, _ = _layernorm_fwd(h)
    logits = np.einsum("vd,bid->biv", params["out0.Wo"], nf)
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

    def encode_windows(arr: np.ndarray) -> np.ndarray:
        w = np.lib.stride_tricks.sliding_window_view(np.asarray(arr, dtype=np.int64), order)
        return w @ powers

    joint_counts: dict[int, int] = {}
    n_tr = int(train_ids.shape[0])
    step = max(order + 1, chunk_size)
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
