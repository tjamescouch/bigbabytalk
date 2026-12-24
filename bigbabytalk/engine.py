"""Execution engine for the `models/` family (`char.sel` and `bpe.sel`) across
`jax`, `sel2metal`, `sel`, and `numpy` backends.

Design contract (docs/PLAN.md):
  1. `models/char.sel` and `models/bpe.sel` are the mathematical definitions of
     each model variant and its module parameter names (`embed0.Em`, `posenc0.P`,
     `attn{b}.*`, `ffn{b}.*`, `out0.Wo`). Hardware, bfloat16 casts, checkpointing,
     and multi-GPU data parallelism live strictly here, never inside `net`.
  2. Held-out `held_loss` and `tail_loss` are ALWAYS reported in `nats/char`
     (exact `Clen[y]` normalization for `bpe`, `Clen = 1` for `char`), while
     `held_tok_loss` and `tail_tok_loss` also report raw `nats/token`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import tempfile
import time

import numpy as np

from .checkpoint import latest_checkpoint_path, load_checkpoint, save_checkpoint
from .corpus import ShardedCorpus, make_eval_windows, sample_batch_64
from .metal import (
    EVAL_TARGETS,
    _run_sel2metal,
    _save_npz,
    build_sel2metal_data,
    build_via_clause,
    eval_on_sel2metal,
    has_sel2metal,
    init_params_via_sel2metal,
    parse_sel2metal_backend_flag,
)
from .models import get_model
from . import reference
from .rungs import RungSpec, param_shapes

_S2M_OBJ_RE = re.compile(r"objective\s+([-+0-9.eE]+)")


def cosine_lr(peak_lr: float, step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1) -> float:
    """1-indexed linear warmup followed by cosine decay to `min_lr_ratio * peak_lr`."""
    if step <= 0:
        return 0.0
    if warmup_steps > 0 and step <= warmup_steps:
        return peak_lr * (float(step) / float(warmup_steps))
    if total_steps <= warmup_steps:
        return peak_lr
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def should_decay_param(name: str, arr: np.ndarray) -> bool:
    """Decoupled AdamW decays 2D+ linear/embedding projections, never 1D biases or posenc."""
    if name == "posenc0.P":
        return False
    return np.ndim(arr) >= 2


def select_backend(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import jax  # noqa: F401
        return "jax"
    except ImportError:
        return "numpy"


@dataclass
class TrainResult:
    rung: str
    model: str
    backend: str
    step: int
    tokens_seen: int
    chars_seen: int
    params: dict[str, np.ndarray]
    history: list[dict]
    checkpoint_path: Path | None
    weights_sha256: str | None


# ---------------------------------------------------------------- NumPy backend

def _adamw_step_numpy(
    params: dict[str, np.ndarray],
    grads: dict[str, np.ndarray],
    opt_m: dict[str, np.ndarray],
    opt_v: dict[str, np.ndarray],
    *,
    step: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> float:
    sq_sum = sum(float(np.sum(g * g)) for g in grads.values())
    grad_norm = math.sqrt(sq_sum)
    clip_scale = min(1.0, grad_clip / (grad_norm + 1e-12)) if grad_clip > 0 else 1.0

    bc1 = 1.0 - (beta1 ** step)
    bc2 = 1.0 - (beta2 ** step)
    for k, p in params.items():
        g = grads[k] * clip_scale
        m = beta1 * opt_m[k] + (1.0 - beta1) * g
        v = beta2 * opt_v[k] + (1.0 - beta2) * (g * g)
        opt_m[k] = m
        opt_v[k] = v
        mh = m / bc1
        vh = v / bc2
        upd = mh / (np.sqrt(vh) + eps)
        if weight_decay > 0.0 and should_decay_param(k, p):
            p = p * (1.0 - lr * weight_decay)
        params[k] = p - lr * upd
    return grad_norm


# ---------------------------------------------------------------- JAX backend

def _build_jax_stepper(spec: RungSpec):
    import jax
    import jax.numpy as jnp

    compute_dtype = {
        "bf16": jnp.bfloat16,
        "f32": jnp.float32,
        "f64": jnp.float64,
    }[spec.dtype]
    master_dtype = jnp.float64 if spec.dtype == "f64" else jnp.float32
    L = spec.L
    future = jnp.triu(jnp.ones((L, L), dtype=bool), 1)[None, None, :, :]

    def ln_f32(x):
        xf = x.astype(jnp.float32) if compute_dtype == jnp.bfloat16 else x
        mu = jnp.mean(xf, axis=-1, keepdims=True)
        var = jnp.var(xf, axis=-1, keepdims=True)
        out = (xf - mu) / jnp.sqrt(var + 1e-5)
        return out.astype(compute_dtype)

    def forward_batch_jax(params, X):
        Em = params["embed0.Em"].astype(compute_dtype)
        P = params["posenc0.P"].astype(compute_dtype)
        h = Em[X] + P[None, :, :]
        for b in range(spec.NL):
            Wq = params[f"attn{b}.Wq"].astype(compute_dtype)
            Wk = params[f"attn{b}.Wk"].astype(compute_dtype)
            Wv = params[f"attn{b}.Wv"].astype(compute_dtype)
            Wo = params[f"attn{b}.Wo"].astype(compute_dtype)
            n = ln_f32(h)
            q = jnp.einsum("hkd,bid->bhik", Wq, n)
            k = jnp.einsum("hkd,bjd->bhjk", Wk, n)
            v = jnp.einsum("hkd,bjd->bhjk", Wv, n)
            scores = jnp.einsum("bhik,bhjk->bhij", q, k).astype(jnp.float32)
            scores = (scores - 1e9 * future) / math.sqrt(spec.DK)
            probs = jax.nn.softmax(scores, axis=-1).astype(compute_dtype)
            att = jnp.einsum("bhij,bhjk->bhik", probs, v)
            h = h + jnp.einsum("hdk,bhik->bid", Wo, att)

            W1 = params[f"ffn{b}.W1"].astype(compute_dtype)
            b1 = params[f"ffn{b}.b1"].astype(compute_dtype)
            W2 = params[f"ffn{b}.W2"].astype(compute_dtype)
            b2 = params[f"ffn{b}.b2"].astype(compute_dtype)
            n2 = ln_f32(h)
            act = jax.nn.relu(jnp.einsum("ud,bid->biu", W1, n2) + b1)
            h = h + jnp.einsum("du,biu->bid", W2, act) + b2

        nf = ln_f32(h)
        Wo_out = params["out0.Wo"].astype(compute_dtype)
        return jnp.einsum("vd,bid->biv", Wo_out, nf).astype(jnp.float32)

    def batch_loss(params, X, Y, start_pos: int = 0):
        logits = forward_batch_jax(params, X)[:, start_pos:, :]
        logp = jax.nn.log_softmax(logits, axis=-1)
        ys = Y[:, start_pos:]
        picked = jnp.take_along_axis(logp, ys[:, :, None], axis=-1)[..., 0]
        return -jnp.mean(picked)

    vg = jax.value_and_grad(lambda p, X, Y: batch_loss(p, X, Y, 0))

    def make_step(mask_dict, multi_device: bool = False):
        def single_grad(params, X, Y):
            return vg(params, X, Y)

        def apply_updates(params, grads, opt_m, opt_v, step_f, lr_f):
            sq = sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in grads.values())
            gnorm = jnp.sqrt(sq)
            scale = jnp.where(
                spec.grad_clip > 0,
                jnp.minimum(1.0, spec.grad_clip / (gnorm + 1e-12)),
                1.0,
            ).astype(master_dtype)
            bc1 = 1.0 - (0.9 ** step_f)
            bc2 = 1.0 - (0.999 ** step_f)
            new_p, new_m, new_v = {}, {}, {}
            for k in params:
                g = grads[k].astype(master_dtype) * scale
                m = 0.9 * opt_m[k] + 0.1 * g
                v = 0.999 * opt_v[k] + 0.001 * (g * g)
                new_m[k] = m
                new_v[k] = v
                upd = (m / bc1) / (jnp.sqrt(v / bc2) + 1e-8)
                p = params[k]
                if spec.weight_decay > 0.0 and mask_dict[k]:
                    p = p * (1.0 - lr_f * spec.weight_decay)
                new_p[k] = p - lr_f * upd
            return new_p, new_m, new_v, gnorm

        if not multi_device:
            @jax.jit
            def step_fn(params, opt_m, opt_v, X, Y, step_f, lr_f):
                loss_v, grads = single_grad(params, X, Y)
                new_p, new_m, new_v, gnorm = apply_updates(params, grads, opt_m, opt_v, step_f, lr_f)
                return new_p, new_m, new_v, loss_v, gnorm
            return step_fn

        def pmap_body(params, opt_m, opt_v, X_shard, Y_shard, step_f, lr_f):
            loss_v, grads = single_grad(params, X_shard, Y_shard)
            loss_v = jax.lax.pmean(loss_v, axis_name="dp")
            grads = jax.lax.pmean(grads, axis_name="dp")
            new_p, new_m, new_v, gnorm = apply_updates(params, grads, opt_m, opt_v, step_f, lr_f)
            return new_p, new_m, new_v, loss_v, gnorm

        return jax.pmap(pmap_body, axis_name="dp")

    @jax.jit
    def eval_full_fn(params, X, Y):
        return batch_loss(params, X, Y, 0)

    @jax.jit
    def eval_tail_fn(params, X, Y):
        return batch_loss(params, X, Y, spec.L2)

    return master_dtype, forward_batch_jax, make_step, eval_full_fn, eval_tail_fn


# ---------------------------------------------------------------- Unified trainer

def train_rung(
    spec: RungSpec,
    corpus: ShardedCorpus,
    *,
    model: str | None = None,
    ckpt_dir: Path | None = None,
    max_steps: int | None = None,
    schedule_steps: int | None = None,
    eval_every: int = 100,
    ckpt_every: int = 250,
    eval_windows: int = 128,
    seed: int = 0,
    backend: str = "auto",
    resume: bool = True,
    verbose: bool = True,
) -> TrainResult:
    """Train or resume a Ladder A rung (`char` or `bpe`) up to `max_steps`."""
    model_name = (model or corpus.tokenizer).strip().lower()
    variant = get_model(model_name)
    if variant.tokenizer != corpus.tokenizer:
        raise ValueError(
            f"Model {variant.name!r} expects {variant.tokenizer!r} shards, "
            f"but corpus has tokenizer={corpus.tokenizer!r}"
        )

    chosen = select_backend(backend)
    default_steps = spec.steps_for(corpus.chars_per_token)
    stop_step = int(max_steps) if max_steps is not None else default_steps
    horizon_steps = int(schedule_steps) if schedule_steps is not None else max(default_steps, stop_step)

    train_mm = corpus.open_train()
    hold_mm = corpus.open_hold()
    Xte, Yte = make_eval_windows(hold_mm, spec.L, max_windows=eval_windows, stride=spec.L2)
    clen = corpus.clen_vector
    full_c_per_tok = float(clen[Yte].mean())
    tail_c_per_tok = float(clen[Yte[:, spec.L2:]].mean())
    cpt = corpus.chars_per_token

    start_step = 0
    history: list[dict] = []
    ckpt_path: Path | None = None
    sha: str | None = None

    if resume and ckpt_dir is not None and latest_checkpoint_path(ckpt_dir) is not None:
        st = load_checkpoint(ckpt_dir)
        params = st.params
        expected_shapes = param_shapes(
            V=corpus.vocab_size,
            L=spec.L,
            DM=spec.DM,
            DK=spec.DK,
            NH=spec.NH,
            DH=spec.DH,
            NL=spec.NL,
        )
        mismatches = [
            f"{k}: checkpoint {tuple(params[k].shape)} vs spec {exp_sh}"
            for k, exp_sh in expected_shapes.items()
            if k not in params or tuple(params[k].shape) != exp_sh
        ]
        extra_keys = sorted(set(params) - set(expected_shapes))
        if mismatches or extra_keys:
            detail = "; ".join(mismatches[:4])
            if extra_keys:
                detail += ("; " if detail else "") + f"unexpected tensors {extra_keys[:4]}"
            raise ValueError(
                f"Cannot resume {ckpt_dir} into rung {spec.name!r} (L={spec.L}, V={corpus.vocab_size}): "
                f"parameter shape mismatch ({detail})"
            )
        opt_m = st.opt_m or {k: np.zeros_like(v) for k, v in params.items()}
        opt_v = st.opt_v or {k: np.zeros_like(v) for k, v in params.items()}
        start_step = st.step
        history = st.history
        sha = st.weights_sha256
        if verbose:
            print(f"[resume:{model_name}] loaded step {start_step}/{stop_step} from {ckpt_dir} (sha256={sha[:12]}...)")
    else:
        if chosen == "sel":
            params = init_params_via_sel(spec, corpus.vocab_size, seed=seed, model=model_name, clen=clen)
        elif chosen.startswith("sel2metal"):
            if stop_step > 0:
                params = None
                opt_m = None
                opt_v = None
            else:
                params = init_params_via_sel2metal(
                    spec, corpus.vocab_size, seed=seed, model=model_name, clen=clen
                )
                opt_m = {k: np.zeros_like(v) for k, v in params.items()}
                opt_v = {k: np.zeros_like(v) for k, v in params.items()}
        else:
            params = reference.init_params_numpy(spec, corpus.vocab_size, seed=seed)
            opt_m = {k: np.zeros_like(v) for k, v in params.items()}
            opt_v = {k: np.zeros_like(v) for k, v in params.items()}

    if chosen == "sel":
        return _train_via_sel_program(
            spec, corpus, train_mm, Xte, Yte, params,
            model_name=model_name,
            start_step=start_step, total_steps=stop_step,
            ckpt_dir=ckpt_dir, seed=seed, history=history, verbose=verbose,
        )

    if chosen.startswith("sel2metal"):
        return _train_via_sel2metal(
            spec, corpus, train_mm, Xte, Yte, params,
            opt_m=opt_m,
            opt_v=opt_v,
            model_name=model_name,
            backend_label=chosen,
            start_step=start_step,
            total_steps=stop_step,
            horizon_steps=horizon_steps,
            eval_every=eval_every,
            ckpt_every=ckpt_every,
            ckpt_dir=ckpt_dir,
            seed=seed,
            history=history,
            verbose=verbose,
        )

    t0 = time.time()
    if chosen == "jax":
        import jax
        import jax.numpy as jnp

        n_dev = jax.local_device_count()
        multi = (n_dev > 1) and (spec.batch % n_dev == 0)
        master_dtype, _, make_step, eval_full_fn, eval_tail_fn = _build_jax_stepper(spec)
        mask_dict = {k: should_decay_param(k, v) for k, v in params.items()}
        step_fn = make_step(mask_dict, multi_device=multi)

        j_params = {k: jnp.asarray(v, dtype=master_dtype) for k, v in params.items()}
        j_m = {k: jnp.asarray(v, dtype=master_dtype) for k, v in opt_m.items()}
        j_v = {k: jnp.asarray(v, dtype=master_dtype) for k, v in opt_v.items()}
        if multi:
            j_params = jax.device_put_replicated(j_params, jax.local_devices())
            j_m = jax.device_put_replicated(j_m, jax.local_devices())
            j_v = jax.device_put_replicated(j_v, jax.local_devices())

        def unrep(tree):
            return {k: np.asarray(v[0] if multi else v) for k, v in tree.items()}

        for step in range(start_step + 1, stop_step + 1):
            lr_t = cosine_lr(spec.lr, step, spec.warmup_steps, horizon_steps)
            step_seed = (seed * 1_000_003) + step
            Xb, Yb = sample_batch_64(train_mm, spec.L, spec.batch, step_seed)
            if multi:
                per_dev = spec.batch // n_dev
                Xb_in = Xb.reshape(n_dev, per_dev, spec.L)
                Yb_in = Yb.reshape(n_dev, per_dev, spec.L)
                s_in = jnp.full((n_dev,), float(step), dtype=master_dtype)
                lr_in = jnp.full((n_dev,), float(lr_t), dtype=master_dtype)
                j_params, j_m, j_v, loss_v, gnorm_v = step_fn(j_params, j_m, j_v, Xb_in, Yb_in, s_in, lr_in)
                tr_tok_loss = float(loss_v[0])
                gnorm = float(gnorm_v[0])
            else:
                j_params, j_m, j_v, loss_v, gnorm_v = step_fn(
                    j_params, j_m, j_v, Xb, Yb,
                    jnp.asarray(float(step), dtype=master_dtype),
                    jnp.asarray(float(lr_t), dtype=master_dtype),
                )
                tr_tok_loss = float(loss_v)
                gnorm = float(gnorm_v)

            tokens_seen = step * spec.batch * spec.L
            chars_seen = int(round(tokens_seen * cpt))
            tr_char_loss = tr_tok_loss / max(1e-12, float(clen[Yb].mean()))
            if step == 1 or step % eval_every == 0 or step == stop_step:
                eval_p = {k: (v[0] if multi else v) for k, v in j_params.items()}
                full_tok = float(eval_full_fn(eval_p, Xte, Yte))
                tail_tok = float(eval_tail_fn(eval_p, Xte, Yte))
                full_l = full_tok / max(1e-12, full_c_per_tok)
                tail_l = tail_tok / max(1e-12, tail_c_per_tok)
                rec = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "chars_seen": chars_seen,
                    "lr": lr_t,
                    "train_tok_loss": tr_tok_loss,
                    "train_loss": tr_char_loss,
                    "held_tok_loss": full_tok,
                    "tail_tok_loss": tail_tok,
                    "held_loss": full_l,
                    "tail_loss": tail_l,
                    "grad_norm": gnorm,
                    "elapsed_s": time.time() - t0,
                }
                history.append(rec)
                if verbose:
                    print(
                        f"[{model_name} step {step:6d}/{stop_step}] {chars_seen:>12,} chars | "
                        f"train {tr_char_loss:.4f} | held {full_l:.4f} | tail {tail_l:.4f} nats/char"
                    )

            if ckpt_dir is not None and (step % ckpt_every == 0 or step == stop_step):
                params = unrep(j_params)
                opt_m = unrep(j_m)
                opt_v = unrep(j_v)
                ckpt_path, sha = save_checkpoint(
                    ckpt_dir, rung=spec.name, step=step, chars_seen=chars_seen,
                    seed=seed, params=params, opt_m=opt_m, opt_v=opt_v,
                    history=history,
                    extra={"model": model_name, "vocab_size": corpus.vocab_size, "dtype": spec.dtype},
                )

        params = unrep(j_params)
        tot_toks = stop_step * spec.batch * spec.L
        return TrainResult(
            rung=spec.name, model=model_name, backend="jax", step=stop_step,
            tokens_seen=tot_toks, chars_seen=int(round(tot_toks * cpt)),
            params=params, history=history, checkpoint_path=ckpt_path, weights_sha256=sha,
        )

    # Pure-NumPy analytical training loop
    params = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
    opt_m = {k: np.array(v, dtype=np.float64, copy=True) for k, v in opt_m.items()}
    opt_v = {k: np.array(v, dtype=np.float64, copy=True) for k, v in opt_v.items()}

    for step in range(start_step + 1, stop_step + 1):
        lr_t = cosine_lr(spec.lr, step, spec.warmup_steps, horizon_steps)
        step_seed = (seed * 1_000_003) + step
        Xb, Yb = sample_batch_64(train_mm, spec.L, spec.batch, step_seed)
        tr_tok_loss, grads = reference.loss_and_grad(params, Xb, Yb, start_pos=0)
        gnorm = _adamw_step_numpy(
            params, grads, opt_m, opt_v,
            step=step, lr=lr_t, weight_decay=spec.weight_decay, grad_clip=spec.grad_clip,
        )
        tokens_seen = step * spec.batch * spec.L
        chars_seen = int(round(tokens_seen * cpt))
        tr_char_loss = tr_tok_loss / max(1e-12, float(clen[Yb].mean()))
        if step == 1 or step % eval_every == 0 or step == stop_step:
            full_tok = reference.loss(params, Xte, Yte, start_pos=0)
            tail_tok = reference.tail_loss(params, Xte, Yte, L2=spec.L2)
            full_l = full_tok / max(1e-12, full_c_per_tok)
            tail_l = tail_tok / max(1e-12, tail_c_per_tok)
            rec = {
                "step": step,
                "tokens_seen": tokens_seen,
                "chars_seen": chars_seen,
                "lr": lr_t,
                "train_tok_loss": tr_tok_loss,
                "train_loss": tr_char_loss,
                "held_tok_loss": full_tok,
                "tail_tok_loss": tail_tok,
                "held_loss": full_l,
                "tail_loss": tail_l,
                "grad_norm": gnorm,
                "elapsed_s": time.time() - t0,
            }
            history.append(rec)
            if verbose:
                print(
                    f"[{model_name} step {step:6d}/{stop_step}] {chars_seen:>12,} chars | "
                    f"train {tr_char_loss:.4f} | held {full_l:.4f} | tail {tail_l:.4f} nats/char"
                )
        if ckpt_dir is not None and (step % ckpt_every == 0 or step == stop_step):
            ckpt_path, sha = save_checkpoint(
                ckpt_dir, rung=spec.name, step=step, chars_seen=chars_seen,
                seed=seed, params=params, opt_m=opt_m, opt_v=opt_v,
                history=history,
                extra={"model": model_name, "vocab_size": corpus.vocab_size, "dtype": "f64"},
            )

    tot_toks = stop_step * spec.batch * spec.L
    return TrainResult(
        rung=spec.name, model=model_name, backend="numpy", step=stop_step,
        tokens_seen=tot_toks, chars_seen=int(round(tot_toks * cpt)),
        params=params, history=history, checkpoint_path=ckpt_path, weights_sha256=sha,
    )


# ---------------------------------------------------------------- Direct SEL Program bridge

def init_params_via_sel(
    spec: RungSpec,
    vocab_size: int,
    seed: int = 0,
    *,
    model: str = "char",
    clen: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Instantiate `models/{model}.sel` in `sel.Program` and extract initial parameters."""
    import sel

    variant = get_model(model)
    dummy_str = np.zeros(spec.L + 4, dtype=np.int32)
    dummy_x = np.zeros((2, spec.L), dtype=np.int32)
    data = {**spec.sel_data_dims(vocab_size), "Str": dummy_str, "Xte": dummy_x, "Yte": dummy_x}
    if variant.name == "bpe":
        data["Clen"] = np.ones((vocab_size,), dtype=np.float64) if clen is None else np.asarray(clen, dtype=np.float64)
    p = sel.Program(
        variant.sel_path.read_text(encoding="utf-8"),
        data=data,
        seed=seed,
        config={"dtype": "f32"} if spec.dtype != "f64" else None,
    )
    w = p.run("fit", via="sgd(0.0, 1) batch 2 measure 2")
    return {k: np.asarray(v) for k, v in w.values.items() if "." in k}


def _train_via_sel_program(
    spec: RungSpec,
    corpus: ShardedCorpus,
    train_mm: np.ndarray,
    Xte: np.ndarray,
    Yte: np.ndarray,
    params: dict[str, np.ndarray],
    *,
    model_name: str,
    start_step: int,
    total_steps: int,
    ckpt_dir: Path | None,
    seed: int,
    history: list[dict],
    verbose: bool,
) -> TrainResult:
    import sel

    variant = get_model(model_name)
    rem_steps = max(0, total_steps - start_step)
    stream_arg = (
        train_mm
        if (int(train_mm.shape[0]) >= (1 << 31) and train_mm.dtype == np.uint8)
        else np.asarray(train_mm, dtype=np.int32)
    )
    data = {
        **spec.sel_data_dims(corpus.vocab_size),
        "Str": stream_arg,
        "Xte": Xte,
        "Yte": Yte,
    }
    if variant.name == "bpe":
        data["Clen"] = corpus.clen_vector

    p = sel.Program(
        variant.sel_path.read_text(encoding="utf-8"),
        data=data,
        seed=seed + start_step,
        config={"dtype": "f32", "chunk": 128} if spec.dtype != "f64" else {"chunk": 128},
    )
    t0 = time.time()
    if rem_steps > 0:
        wu = max(0, spec.warmup_steps - start_step)
        via = (
            f"adam({spec.lr}, {rem_steps}) batch {spec.batch} "
            f"{f'warmup {wu} ' if wu > 0 else ''}decay cosine measure {min(1024, len(Xte))}"
        )
        w = p.run("fit", via=via, start=params)
        params = {k: np.asarray(v) for k, v in w.values.items() if "." in k}
        tr_obj = float(w.objective)
    else:
        _ = p.run("fit", via="sgd(0.0, 1) batch 2 measure 2", start=params)
        tr_obj = float("nan")

    held_l = float(np.asarray(p.eval("loss")))
    tail_l = float(np.asarray(p.eval("tail_loss")))
    tokens_seen = total_steps * spec.batch * spec.L
    chars_seen = int(round(tokens_seen * corpus.chars_per_token))
    rec = {
        "step": total_steps, "tokens_seen": tokens_seen, "chars_seen": chars_seen,
        "lr": spec.lr, "train_tok_loss": tr_obj,
        "train_loss": tr_obj / max(1e-12, corpus.chars_per_token),
        "held_loss": held_l, "tail_loss": tail_l,
        "elapsed_s": time.time() - t0,
    }
    if variant.name == "bpe":
        rec["held_tok_loss"] = float(np.asarray(p.eval("tok_loss")))
        rec["tail_tok_loss"] = float(np.asarray(p.eval("tok_tail_loss")))
    history.append(rec)

    ckpt_path, sha = (None, None)
    if ckpt_dir is not None:
        ckpt_path, sha = save_checkpoint(
            ckpt_dir, rung=spec.name, step=total_steps, chars_seen=chars_seen,
            seed=seed, params=params, history=history,
            extra={"model": model_name, "vocab_size": corpus.vocab_size, "backend": "sel"},
        )
    if verbose:
        print(f"[sel:{model_name}] {spec.name} finished {total_steps} steps: held={held_l:.4f}, tail={tail_l:.4f} nats/char")
    return TrainResult(
        rung=spec.name, model=model_name, backend="sel", step=total_steps,
        tokens_seen=tokens_seen, chars_seen=chars_seen,
        params=params, history=history, checkpoint_path=ckpt_path, weights_sha256=sha,
    )


def _train_via_sel2metal(
    spec: RungSpec,
    corpus: ShardedCorpus,
    train_mm: np.ndarray,
    Xte: np.ndarray,
    Yte: np.ndarray,
    params: dict[str, np.ndarray] | None,
    *,
    opt_m: dict[str, np.ndarray] | None = None,
    opt_v: dict[str, np.ndarray] | None = None,
    model_name: str,
    backend_label: str,
    start_step: int,
    total_steps: int,
    horizon_steps: int,
    eval_every: int,
    ckpt_every: int,
    ckpt_dir: Path | None,
    seed: int,
    history: list[dict],
    verbose: bool,
    min_lr_ratio: float = 0.1,
) -> TrainResult:
    variant = get_model(model_name)
    s2m_backend = parse_sel2metal_backend_flag(backend_label)
    # In models/bpe.sel, tok_loss == loss * full_c_per_tok and tok_tail_loss == tail_loss * tail_c_per_tok
    # identically, so compiling only ("loss", "tail_loss") avoids 2 redundant Metal compiles & buffer allocations.
    chunk_eval_tgts = ("loss", "tail_loss") if variant.name in ("char", "bpe") else list(EVAL_TARGETS[variant.name])
    clen = corpus.clen_vector
    full_c_per_tok = float(clen[Yte].mean())
    tail_c_per_tok = float(clen[Yte[:, spec.L2:]].mean())
    dims = spec.sel_data_dims(corpus.vocab_size)
    expected_shapes = param_shapes(
        **{k: dims[k] for k in ("V", "L", "DM", "DK", "NH", "DH", "NL")}
    )
    n_params = int(sum(math.prod(sh) for sh in expected_shapes.values()))
    # Bound in-shader Xte/Yte windows only when a single forward attention tensor would exceed 3 GB;
    # live-range MTLBuffer arena reuse keeps normal eval_windows=128 well under 2.2 GB on GPU.
    Xte_s2m = Xte
    Yte_s2m = Yte
    eval_attn_bytes = int(len(Xte)) * int(spec.NH) * int(spec.L) * int(spec.L) * 4
    if s2m_backend != "cpu" and eval_attn_bytes > 3 * (1024 ** 3):
        max_w = max(4, int((3 * (1024 ** 3)) // max(1, int(spec.NH) * int(spec.L) * int(spec.L) * 4)))
        ev_cap = max(2, min(len(Xte), max_w))
        if len(Xte) > ev_cap:
            idx_ev = np.linspace(0, len(Xte) - 1, ev_cap, dtype=np.int64)
            Xte_s2m = np.ascontiguousarray(Xte[idx_ev])
            Yte_s2m = np.ascontiguousarray(Yte[idx_ev])
    s2m_full_cpt = float(clen[Yte_s2m].mean())
    s2m_tail_cpt = float(clen[Yte_s2m[:, spec.L2:]].mean())

    # Keep host master weights and Adam moments in float64 to match sel2metal's
    # IEEE-754 double host optimizer state bit-for-bit across chunks and resumes.
    if params is not None:
        params = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
        cur_opt_m: dict[str, np.ndarray] | None = {
            k: np.array(opt_m[k], dtype=np.float64, copy=True)
            if (opt_m is not None and k in opt_m)
            else np.zeros_like(v, dtype=np.float64)
            for k, v in params.items()
        }
        cur_opt_v: dict[str, np.ndarray] | None = {
            k: np.array(opt_v[k], dtype=np.float64, copy=True)
            if (opt_v is not None and k in opt_v)
            else np.zeros_like(v, dtype=np.float64)
            for k, v in params.items()
        }
    else:
        cur_opt_m = None
        cur_opt_v = None

    rem_steps = max(0, total_steps - start_step)
    chunk = max(1, min(int(eval_every), int(ckpt_every)))
    milestones: list[int] = []
    if rem_steps == 0:
        milestones.append(start_step)
    else:
        cur = start_step
        while cur < total_steps:
            nxt = min(total_steps, cur + chunk)
            milestones.append(nxt)
            cur = nxt

    t0 = time.time()
    cur_step = start_step
    ckpt_path: Path | None = None
    sha: str | None = None
    first_pname = next(iter(expected_shapes))
    window_cap = 16_000_000
    n_stream = int(train_mm.shape[0])

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for chunk_idx, m_step in enumerate(milestones):
            delta = m_step - cur_step
            if delta > 0:
                if n_stream > window_cap:
                    stride = 12_000_000
                    max_start = n_stream - window_cap
                    n_windows = max(1, (max_start // stride) + 1)
                    slice_idx = (start_step // max(1, chunk)) + chunk_idx
                    win_start = min(max_start, ((slice_idx % n_windows) * stride))
                    stream_slice = np.asarray(train_mm[win_start : win_start + window_cap])
                    chunk_seed = seed if params is None else ((seed * 100_003) + slice_idx)
                else:
                    stream_slice = train_mm
                    chunk_seed = seed

                via_clause = build_via_clause(
                    spec,
                    steps=delta,
                    batch=spec.batch,
                    warmup_steps=spec.warmup_steps,
                    lr=spec.lr,
                    cosine_decay=True,
                    measure_rows=min(max(spec.batch, 64), len(Xte_s2m)),
                )
                payload = build_sel2metal_data(
                    model=variant.name,
                    spec=spec,
                    vocab_size=corpus.vocab_size,
                    stream=stream_slice,
                    Xte=Xte_s2m,
                    Yte=Yte_s2m,
                    clen=clen,
                    params=params,
                    opt_m=cur_opt_m,
                    opt_v=cur_opt_v,
                    opt_step=cur_step,
                    opt_horizon_steps=horizon_steps,
                    opt_min_lr_ratio=min_lr_ratio,
                    opt_weight_decay=spec.weight_decay,
                    opt_grad_clip=spec.grad_clip,
                    max_stream_tokens=window_cap,
                    eval_windows=len(Xte_s2m),
                )
                in_npz = _save_npz(td_p / f"step_{m_step}_in.npz", payload)
                out_npz = td_p / f"step_{m_step}_out.npz"
                try:
                    proc = _run_sel2metal(
                        [
                            "run",
                            str(variant.sel_path),
                            "fit",
                            *chunk_eval_tgts,
                            "--data",
                            str(in_npz),
                            "--via",
                            f"fit via {via_clause}",
                            "--seed",
                            str(chunk_seed),
                            "--backend",
                            s2m_backend,
                            "--out",
                            str(out_npz),
                        ]
                    )
                    m_obj = _S2M_OBJ_RE.search(proc.stdout)
                    with np.load(out_npz, allow_pickle=False) as z:
                        params = {
                            pname: np.asarray(z[f"fit.{pname}"], dtype=np.float64).reshape(pshape)
                            for pname, pshape in expected_shapes.items()
                        }
                        if f"fit.opt_m.{first_pname}" in z.files:
                            cur_opt_m = {
                                pname: np.asarray(z[f"fit.opt_m.{pname}"], dtype=np.float64).reshape(pshape)
                                for pname, pshape in expected_shapes.items()
                            }
                            cur_opt_v = {
                                pname: np.asarray(z[f"fit.opt_v.{pname}"], dtype=np.float64).reshape(pshape)
                                for pname, pshape in expected_shapes.items()
                            }
                        metrics = {t: float(np.asarray(z[t]).reshape(-1)[0]) for t in chunk_eval_tgts}
                finally:
                    # Unlink per-chunk ~1-2 GB staging `.npz` archives immediately so multi-day
                    # 32..48-chunk sweeps hold O(1) `$TMPDIR` disk instead of O(chunks * params).
                    in_npz.unlink(missing_ok=True)
                    out_npz.unlink(missing_ok=True)
                if len(Xte_s2m) < len(Xte):
                    held_tok, tail_tok = reference.both_losses(params, Xte, Yte, L2=spec.L2)
                    held_l = held_tok / max(1e-12, full_c_per_tok)
                    tail_l = tail_tok / max(1e-12, tail_c_per_tok)
                else:
                    held_l = metrics["loss"]
                    tail_l = metrics["tail_loss"]
                    held_tok = metrics.get("tok_loss", held_l * s2m_full_cpt)
                    tail_tok = metrics.get("tok_tail_loss", tail_l * s2m_tail_cpt)
                lr_eff = cosine_lr(
                    spec.lr, max(1, m_step), spec.warmup_steps, horizon_steps, min_lr_ratio=min_lr_ratio
                )
                tr_obj = float(m_obj.group(1)) if m_obj else held_tok
            else:
                metrics = eval_on_sel2metal(
                    model=variant.name,
                    spec=spec,
                    params=params,
                    Xte=Xte,
                    Yte=Yte,
                    vocab_size=corpus.vocab_size,
                    clen=clen,
                    sel2metal_backend=s2m_backend,
                )
                held_l = metrics["loss"]
                tail_l = metrics["tail_loss"]
                held_tok = metrics.get("tok_loss", held_l * full_c_per_tok)
                tail_tok = metrics.get("tok_tail_loss", tail_l * tail_c_per_tok)
                lr_eff = cosine_lr(
                    spec.lr, max(1, m_step), spec.warmup_steps, horizon_steps, min_lr_ratio=min_lr_ratio
                )
                tr_obj = held_tok

            tokens_seen = m_step * spec.batch * spec.L
            chars_seen = int(round(tokens_seen * corpus.chars_per_token))
            tr_char_loss = tr_obj / max(1e-12, corpus.chars_per_token)
            rec = {
                "step": m_step,
                "tokens_seen": tokens_seen,
                "chars_seen": chars_seen,
                "lr": lr_eff,
                "train_tok_loss": tr_obj,
                "train_loss": tr_char_loss,
                "held_tok_loss": held_tok,
                "tail_tok_loss": tail_tok,
                "held_loss": held_l,
                "tail_loss": tail_l,
                "elapsed_s": time.time() - t0,
            }
            history.append(rec)
            if verbose:
                print(
                    f"[{backend_label}:{model_name} step {m_step:6d}/{total_steps}] "
                    f"{chars_seen:>12,} chars | train {tr_char_loss:.4f} | "
                    f"held {held_l:.4f} | tail {tail_l:.4f} nats/char"
                )
            if ckpt_dir is not None and (m_step % ckpt_every == 0 or m_step == total_steps):
                ckpt_path, sha = save_checkpoint(
                    ckpt_dir,
                    rung=spec.name,
                    step=m_step,
                    chars_seen=chars_seen,
                    seed=seed,
                    params=params,
                    opt_m=cur_opt_m,
                    opt_v=cur_opt_v,
                    history=history,
                    extra={
                        "model": model_name,
                        "vocab_size": corpus.vocab_size,
                        "backend": backend_label,
                    },
                )
            cur_step = m_step

    tot_toks = total_steps * spec.batch * spec.L
    return TrainResult(
        rung=spec.name,
        model=model_name,
        backend=backend_label,
        step=total_steps,
        tokens_seen=tot_toks,
        chars_seen=int(round(tot_toks * corpus.chars_per_token)),
        params=params,
        history=history,
        checkpoint_path=ckpt_path,
        weights_sha256=sha,
    )


def bench_no_hidden_tax(
    spec: RungSpec,
    vocab_size: int | None = None,
    steps: int = 10,
    *,
    model: str = "char",
) -> dict:
    """PLAN.md Rule #2 ('No hidden tax'): verify `models/{model}.sel` across `sel2metal`,
    `sel.Program`, `JAX`, and `NumPy` forward passes (in nats/char) and compare step times."""
    variant = get_model(model)
    v = int(vocab_size) if vocab_size is not None else variant.default_vocab_tiny
    rng = np.random.default_rng(42)
    n_stream = max(spec.L * 32, 4096)
    stream = rng.integers(0, v, size=n_stream, dtype=np.int32)
    Xte, Yte = make_eval_windows(stream[-spec.L * 8:], spec.L, max_windows=8, stride=spec.L2)
    clen = (
        np.ones((v,), dtype=np.float64)
        if variant.name == "char"
        else rng.integers(1, 7, size=(v,)).astype(np.float64)
    )
    params = reference.init_params_numpy(spec, v, seed=7)

    # 1. Pure NumPy reference loss (exact nats/char)
    ref_full = reference.char_loss(params, Xte, Yte, token_char_lengths=clen, start_pos=0)
    ref_tail = reference.char_tail_loss(params, Xte, Yte, token_char_lengths=clen, L2=spec.L2)

    report: dict = {
        "model": variant.name,
        "rung": spec.name,
        "vocab_size": v,
        "ref_full_loss": ref_full,
        "ref_tail_loss": ref_tail,
    }

    # 2. Native sel2metal compiler & runtime evaluation + step timing
    if has_sel2metal():
        s2m_eval = eval_on_sel2metal(
            model=variant.name,
            spec=spec,
            params=params,
            Xte=Xte,
            Yte=Yte,
            vocab_size=v,
            clen=clen,
            sel2metal_backend="auto",
        )
        s2m_full = s2m_eval["loss"]
        s2m_tail = s2m_eval["tail_loss"]
        payload = build_sel2metal_data(
            model=variant.name,
            spec=spec,
            vocab_size=v,
            stream=stream,
            Xte=Xte,
            Yte=Yte,
            clen=clen,
            params=params,
        )
        with tempfile.TemporaryDirectory() as td:
            in_npz = _save_npz(Path(td) / "bench_in.npz", payload)
            t_s2m0 = time.time()
            _run_sel2metal(
                [
                    "run",
                    str(variant.sel_path),
                    "fit",
                    "--data",
                    str(in_npz),
                    "--via",
                    f"fit via adam({spec.lr}, {steps}) batch {min(spec.batch, 16)} measure 8",
                    "--backend",
                    "auto",
                ]
            )
            s2m_sec_per_step = (time.time() - t_s2m0) / max(1, steps)
        report.update(
            {
                "sel2metal_full_loss": s2m_full,
                "sel2metal_tail_loss": s2m_tail,
                "sel2metal_vs_numpy_diff": abs(s2m_full - ref_full),
                "sel2metal_tail_vs_numpy_diff": abs(s2m_tail - ref_tail),
                "sel2metal_sec_per_step": s2m_sec_per_step,
            }
        )

    # 3. SEL Program evaluation & step timing (if sel is installed)
    try:
        import sel
    except ImportError:
        sel = None  # type: ignore[assignment]
    if sel is not None:
        sel_data = {**spec.sel_data_dims(v), "Str": stream, "Xte": Xte, "Yte": Yte}
        if variant.name == "bpe":
            sel_data["Clen"] = clen
        p = sel.Program(
            variant.sel_path.read_text(encoding="utf-8"),
            data=sel_data,
            config={"dtype": "f32"} if spec.dtype != "f64" else None,
        )
        _ = p.run("fit", via="sgd(0.0, 1) batch 4 measure 4", start=params)
        sel_full = float(np.asarray(p.eval("loss")))
        sel_tail = float(np.asarray(p.eval("tail_loss")))

        t_sel0 = time.time()
        _ = p.run("fit", via=f"adam({spec.lr}, {steps}) batch {min(spec.batch, 16)} measure 8", start=params)
        sel_sec_per_step = (time.time() - t_sel0) / max(1, steps)
        report.update(
            {
                "sel_full_loss": sel_full,
                "sel_vs_numpy_diff": abs(sel_full - ref_full),
                "sel_tail_vs_numpy_diff": abs(sel_tail - ref_tail),
                "sel_sec_per_step": sel_sec_per_step,
            }
        )

    # 4. JAX engine evaluation & step timing (if jax is installed)
    try:
        import jax.numpy as jnp
    except ImportError:
        jnp = None  # type: ignore[assignment]
    if jnp is not None:
        master_dtype, _, make_step, eval_full_fn, eval_tail_fn = _build_jax_stepper(spec)
        j_params = {k: jnp.asarray(val, dtype=master_dtype) for k, val in params.items()}
        j_m = {k: jnp.zeros_like(val) for k, val in j_params.items()}
        j_v = {k: jnp.zeros_like(val) for k, val in j_params.items()}
        jax_full = float(eval_full_fn(j_params, Xte, Yte)) / float(clen[Yte].mean())
        jax_tail = float(eval_tail_fn(j_params, Xte, Yte)) / float(clen[Yte[:, spec.L2:]].mean())

        step_fn = make_step({k: should_decay_param(k, v_arr) for k, v_arr in params.items()}, multi_device=False)
        Xb, Yb = sample_batch_64(stream, spec.L, min(spec.batch, 16), 1)
        j_params, j_m, j_v, _, _ = step_fn(
            j_params, j_m, j_v, Xb, Yb,
            jnp.asarray(1.0, dtype=master_dtype), jnp.asarray(spec.lr, dtype=master_dtype),
        )
        t_jax0 = time.time()
        for s in range(1, steps + 1):
            j_params, j_m, j_v, loss_v, _ = step_fn(
                j_params, j_m, j_v, Xb, Yb,
                jnp.asarray(float(s), dtype=master_dtype), jnp.asarray(spec.lr, dtype=master_dtype),
            )
        _ = float(loss_v)
        jax_sec_per_step = (time.time() - t_jax0) / max(1, steps)
        report.update(
            {
                "jax_full_loss": jax_full,
                "jax_vs_numpy_diff": abs(jax_full - ref_full),
                "jax_tail_vs_numpy_diff": abs(jax_tail - ref_tail),
                "jax_sec_per_step": jax_sec_per_step,
            }
        )

    return report


def export_teacher_soft_targets(
    teacher_params: dict[str, np.ndarray],
    tokens: np.ndarray,
    out_npz: Path,
    *,
    student_L: int = 16,
    max_windows: int = 8192,
    temperature: float = 1.0,
) -> Path:
    """Export teacher probability targets (Xtr, Ytr, Ptr) for `models/taught.sel`."""
    teacher_L = teacher_params["posenc0.P"].shape[0]
    if len(tokens) <= teacher_L + 1:
        raise ValueError("Corpus stream shorter than teacher context window")
    starts = np.linspace(0, len(tokens) - teacher_L - 2, min(max_windows, len(tokens) - teacher_L - 1), dtype=np.int64)
    X_stu, Y_stu, P_stu = [], [], []
    for st in starts:
        x_full = np.asarray(tokens[st:st + teacher_L], dtype=np.int64)
        y_full = np.asarray(tokens[st + 1:st + teacher_L + 1], dtype=np.int64)
        logits = reference.forward_batch(teacher_params, x_full)[-student_L:]
        probs = reference.softmax(logits / temperature).astype(np.float32)
        X_stu.append(x_full[-student_L:].astype(np.int32))
        Y_stu.append(y_full[-student_L:].astype(np.int32))
        P_stu.append(probs)
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        Xtr=np.stack(X_stu),
        Ytr=np.stack(Y_stu),
        Ptr=np.stack(P_stu),
    )
    return out_npz
