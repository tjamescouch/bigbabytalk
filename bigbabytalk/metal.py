"""Native `sel2metal` compilation target and execution bridge for `bigbabytalk`.

Compiles the hardware-agnostic Selection Calculus model family in `models/`
(`models/char.sel`, `models/bpe.sel`, `models/taught.sel`) into standalone
Apple Silicon Metal Shading Language (`.metal`) compute shaders (`f32` or
emulated double-float `df64`) and Ranked Tensor SSA IR (`.ir.txt`), and runs
native Metal/Accelerate evaluation and training while preserving `bigbabytalk`'s
universal `nats/char` yardstick and atomic checkpoint format.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import zipfile

import numpy as np

from .models import PACKAGE_ROOT, get_model
from . import reference
from .rungs import RungSpec, get_rung, param_shapes


MODEL_TARGETS: dict[str, tuple[str, ...]] = {
    "char": ("fit", "loss", "tail_loss"),
    "bpe": ("fit", "loss", "tail_loss", "tok_loss", "tok_tail_loss", "full_chars", "tail_chars"),
    "taught": ("taught", "taught_heldout"),
    "grpo": ("fit", "grpo_obj", "loss", "tail_loss", "tok_loss", "tok_tail_loss", "full_chars", "tail_chars"),
    "dream": ("fit", "dream_obj", "loss", "tail_loss", "tok_loss", "tok_tail_loss", "full_chars", "tail_chars"),
}

DEFAULT_COMPILE_TARGET: dict[str, str] = {
    "char": "fit",
    "bpe": "fit",
    "taught": "taught",
    "grpo": "fit",
    "dream": "fit",
}

EVAL_TARGETS: dict[str, tuple[str, ...]] = {
    "char": ("loss", "tail_loss"),
    "bpe": ("loss", "tail_loss", "tok_loss", "tok_tail_loss"),
    "taught": ("taught_heldout",),
    "grpo": ("grpo_obj", "loss", "tail_loss", "tok_loss", "tok_tail_loss"),
    "dream": ("dream_obj", "loss", "tail_loss", "tok_loss", "tok_tail_loss"),
}

# Fixed architecture dimensions of `models/taught.sel` (matching babytalk's 34,112-weight talk_lm.v)
TAUGHT_L = 16
TAUGHT_DM = 64
TAUGHT_DK = 32
TAUGHT_DH = 128

_KERNEL_RE = re.compile(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_IR_VALUE_RE = re.compile(r"^\s*%\d+\s*:", re.MULTILINE)


@dataclass(frozen=True)
class MetalCompileArtifact:
    model: str
    sel_file: str
    rung: str
    target: str
    precision: str
    via: str | None
    vocab_size: int
    param_count: int
    kernel_count: int
    kernel_names: tuple[str, ...]
    ir_node_count: int
    metal_bytes: int
    metal_sha256: str
    checkpoint_step: int | None
    weights_sha256: str | None
    sel2metal_binary: str
    sel2metal_version: str
    metal_path: Path
    ir_path: Path | None
    data_path: Path | None
    manifest_path: Path
    repro_commands: tuple[str, ...]

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("metal_path", "ir_path", "data_path", "manifest_path"):
            if d[k] is not None:
                d[k] = str(d[k])
        d["kernel_names"] = list(self.kernel_names)
        d["repro_commands"] = list(self.repro_commands)
        return d


def _resolve_candidate_binary(candidate: str | Path) -> Path | None:
    p = Path(candidate).expanduser()
    if p.is_file() and os.access(p, os.X_OK):
        return p.resolve()
    if p.is_dir():
        for rel in (
            Path("build") / "sel2metal",
            Path("build-cuda") / "sel2metal",
            Path("build-portable") / "sel2metal",
            Path("sel2metal"),
        ):
            sub = p / rel
            if sub.is_file() and os.access(sub, os.X_OK):
                return sub.resolve()
    return None


def find_sel2metal(explicit: str | Path | None = None) -> Path:
    """Locate the native `sel2metal` compiler binary.

    Search order:
      1. `explicit` argument (binary path or `sel2metal` repo directory)
      2. `$SEL2METAL` environment variable (binary path or repo directory)
      3. `sel2metal` on `$PATH`
      4. Sibling checkout `../sel2metal/build/sel2metal`
    """
    if explicit is not None:
        found = _resolve_candidate_binary(explicit)
        if found is not None:
            return found
        raise FileNotFoundError(f"sel2metal binary not found at explicit path: {explicit}")

    env_val = os.environ.get("SEL2METAL", "").strip()
    if env_val:
        found = _resolve_candidate_binary(env_val)
        if found is not None:
            return found
        raise FileNotFoundError(f"sel2metal binary not found at $SEL2METAL={env_val!r}")

    for sib_name in ("sel2metal", "sel2metal-native"):
        sibling = _resolve_candidate_binary(PACKAGE_ROOT.parent / sib_name)
        if sibling is not None:
            return sibling

    which_val = shutil.which("sel2metal")
    if which_val:
        return Path(which_val).resolve()

    raise FileNotFoundError(
        "Could not locate `sel2metal` compiler binary. Build sibling `../sel2metal` "
        "(`make -C ../sel2metal -j8`) or set $SEL2METAL=/path/to/sel2metal."
    )


def has_sel2metal(explicit: str | Path | None = None) -> bool:
    try:
        find_sel2metal(explicit)
        return True
    except FileNotFoundError:
        return False


def sel2metal_info(binary: str | Path | None = None) -> dict[str, str]:
    exe = find_sel2metal(binary)
    proc = subprocess.run(
        [str(exe), "info"],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    metal_gpu = ""
    cuda_gpu = ""
    for ln in lines[1:]:
        low = ln.lower()
        if low.startswith("metal gpu"):
            metal_gpu = ln
        elif low.startswith("cuda gpu"):
            cuda_gpu = ln
    if "yes" in metal_gpu.lower():
        active_gpu = metal_gpu
    elif "yes" in cuda_gpu.lower():
        active_gpu = cuda_gpu
    else:
        active_gpu = " ; ".join(lines[1:]) if len(lines) > 1 else ""
    return {
        "binary": str(exe),
        "version": lines[0] if lines else "sel2metal",
        "gpu": active_gpu,
        "metal_gpu": metal_gpu,
        "cuda_gpu": cuda_gpu,
    }


def parse_sel2metal_backend_flag(backend: str) -> str:
    """Map `bigbabytalk` backend aliases onto `sel2metal --backend` values."""
    key = backend.strip().lower()
    mapping = {
        "sel2metal": "auto",
        "sel2metal-auto": "auto",
        "auto": "auto",
        "sel2metal-f32": "metal-f32",
        "metal-f32": "metal-f32",
        "f32": "metal-f32",
        "sel2metal-df64": "metal-df64",
        "metal-df64": "metal-df64",
        "df64": "metal-df64",
        "sel2metal-cuda-f32": "cuda-f32",
        "cuda-f32": "cuda-f32",
        "cuda": "cuda-f32",
        "sel2metal-cuda-tc": "cuda-tc",
        "cuda-tc": "cuda-tc",
        "cuda-tensorcore": "cuda-tc",
        "sel2metal-cuda-df64": "cuda-df64",
        "cuda-df64": "cuda-df64",
        "sel2metal-cuda-f64": "cuda-f64",
        "cuda-f64": "cuda-f64",
        "sel2metal-cpu": "cpu",
        "cpu": "cpu",
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(
        f"Unknown sel2metal backend {backend!r}; expected auto, metal-f32, metal-df64, "
        "cuda-tc, cuda-f32, cuda-df64, cuda-f64, or cpu"
    )


def parse_via_sel2metal(
    sel_path: str | Path,
    *,
    unicode: bool = False,
    binary: str | Path | None = None,
) -> str:
    """Parse and canonical-print a `.sel` file via `sel2metal parse`."""
    exe = find_sel2metal(binary)
    cmd = [str(exe), "parse", str(sel_path)]
    if unicode:
        cmd.append("--unicode")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return proc.stdout


def build_via_clause(
    spec: RungSpec,
    *,
    steps: int,
    batch: int | None = None,
    warmup_steps: int | None = None,
    measure_rows: int | None = None,
    lr: float | None = None,
    cosine_decay: bool = True,
) -> str:
    """Format a hardware-agnostic SEL `via` clause for `models/{char,bpe}.sel`."""
    lr_v = float(spec.lr if lr is None else lr)
    b_v = int(spec.batch if batch is None else batch)
    wu_v = int(spec.warmup_steps if warmup_steps is None else warmup_steps)
    parts = [f"adam({lr_v:.12g}, {max(1, int(steps))})", f"batch {max(1, b_v)}"]
    if wu_v > 0:
        parts.append(f"warmup {wu_v}")
    if cosine_decay:
        parts.append("decay cosine")
    if measure_rows is not None and measure_rows > 0:
        parts.append(f"measure {int(measure_rows)}")
    return " ".join(parts)


# ---------------------------------------------------------------- taught.sel helpers

def taught_param_shapes(vocab_size: int = 65) -> dict[str, tuple[int, ...]]:
    """Exact module parameter shapes of `models/taught.sel` (34,112 weights at V=65)."""
    v = int(vocab_size)
    return {
        "embed0.Em": (v, TAUGHT_DM),
        "posenc0.P": (TAUGHT_L, TAUGHT_DM),
        "attn0.Wq": (TAUGHT_DK, TAUGHT_DM),
        "attn0.Wk": (TAUGHT_DK, TAUGHT_DM),
        "attn0.Wv": (TAUGHT_DM, TAUGHT_DM),
        "ffn0.W1": (TAUGHT_DH, TAUGHT_DM),
        "ffn0.b1": (TAUGHT_DH,),
        "ffn0.W2": (TAUGHT_DM, TAUGHT_DH),
        "ffn0.b2": (TAUGHT_DM,),
        "out0.Wo": (v, TAUGHT_DM),
    }


def taught_param_count(vocab_size: int = 65) -> int:
    return int(sum(math.prod(sh) for sh in taught_param_shapes(vocab_size).values()))


def init_taught_params_numpy(vocab_size: int = 65, seed: int = 0) -> dict[str, np.ndarray]:
    """Deterministic float32 initialization for `models/taught.sel`."""
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}
    for name, sh in taught_param_shapes(vocab_size).items():
        if len(sh) == 1:
            out[name] = np.zeros(sh, dtype=np.float32)
        else:
            scale = 0.02 if name in ("embed0.Em", "posenc0.P") else (1.0 / math.sqrt(sh[-1]))
            out[name] = rng.normal(0.0, scale, size=sh).astype(np.float32)
    return out


def taught_forward_numpy(params: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """Independent float64 NumPy forward pass for `models/taught.sel` (1-head post-norm)."""
    X_idx = np.asarray(X, dtype=np.int64)
    squeeze = X_idx.ndim == 1
    if squeeze:
        X_idx = X_idx[None, :]
    _, L = X_idx.shape

    Em = np.asarray(params["embed0.Em"], dtype=np.float64)
    P = np.asarray(params["posenc0.P"], dtype=np.float64)
    Wq = np.asarray(params["attn0.Wq"], dtype=np.float64)
    Wk = np.asarray(params["attn0.Wk"], dtype=np.float64)
    Wv = np.asarray(params["attn0.Wv"], dtype=np.float64)
    W1 = np.asarray(params["ffn0.W1"], dtype=np.float64)
    b1 = np.asarray(params["ffn0.b1"], dtype=np.float64)
    W2 = np.asarray(params["ffn0.W2"], dtype=np.float64)
    b2 = np.asarray(params["ffn0.b2"], dtype=np.float64)
    Wo = np.asarray(params["out0.Wo"], dtype=np.float64)

    h = Em[X_idx] + P[None, :L, :]
    q = np.einsum("kd,bid->bik", Wq, h)
    k = np.einsum("kd,bjd->bjk", Wk, h)
    v = np.einsum("od,bjd->bjo", Wv, h)
    future = np.triu(np.ones((L, L), dtype=np.float64), k=1)[None, :, :]
    scores = (np.einsum("bik,bjk->bij", q, k) - 1e9 * future) / math.sqrt(float(Wq.shape[0]))
    scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores_shift)
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    h = h + np.einsum("bij,bjo->bio", probs, v)

    pre = np.einsum("ud,bid->biu", W1, h) + b1[None, None, :]
    act = np.maximum(pre, 0.0)
    h = h + np.einsum("du,biu->bid", W2, act) + b2[None, None, :]

    mu = np.mean(h, axis=-1, keepdims=True)
    diff = h - mu
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    norm_h = diff / np.sqrt(var + 1e-5)
    logits = np.einsum("vd,bid->biv", Wo, norm_h)
    return logits[0] if squeeze else logits


def taught_loss_numpy(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    Ptr: np.ndarray | None = None,
) -> float:
    """Independent float64 NumPy loss for `taught_heldout` (Ptr=None) or `taught` (with Ptr)."""
    logits = taught_forward_numpy(params, X)
    Y_idx = np.asarray(Y, dtype=np.int64)
    B, L, _ = logits.shape
    mx = np.max(logits, axis=-1)
    lse = mx + np.log(np.sum(np.exp(logits - mx[..., None]), axis=-1))
    b_ix = np.arange(B)[:, None]
    l_ix = np.arange(L)[None, :]
    hard_xent = lse - logits[b_ix, l_ix, Y_idx]
    if Ptr is None:
        return float(np.mean(hard_xent))
    P_f64 = np.asarray(Ptr, dtype=np.float64)
    soft_xent = lse - np.sum(P_f64 * logits, axis=-1)
    return float(np.mean(0.5 * hard_xent + 0.5 * soft_xent))


# ---------------------------------------------------------------- Data archive builder

def build_sel2metal_data(
    *,
    model: str,
    spec: RungSpec | None = None,
    vocab_size: int | None = None,
    stream: np.ndarray | None = None,
    Xte: np.ndarray | None = None,
    Yte: np.ndarray | None = None,
    clen: np.ndarray | None = None,
    params: dict[str, np.ndarray] | None = None,
    opt_m: dict[str, np.ndarray] | None = None,
    opt_v: dict[str, np.ndarray] | None = None,
    opt_step: int | None = None,
    opt_horizon_steps: int | None = None,
    opt_min_lr_ratio: float | None = None,
    opt_weight_decay: float | None = None,
    opt_grad_clip: float | None = None,
    Xtr: np.ndarray | None = None,
    Ytr: np.ndarray | None = None,
    Ptr: np.ndarray | None = None,
    OldNLL: np.ndarray | None = None,
    RefNLL: np.ndarray | None = None,
    Adv: np.ndarray | None = None,
    RlMask: np.ndarray | None = None,
    DMask: np.ndarray | None = None,
    SftMask: np.ndarray | None = None,
    grpo_eps: float = 0.2,
    grpo_beta: float = 0.04,
    grpo_alpha_sft: float = 0.5,
    max_stream_tokens: int | None = None,
    eval_windows: int = 16,
) -> dict[str, np.ndarray]:
    """Assemble the `.npz` tensor dictionary consumed by `sel2metal` for `models/{model}.sel`."""
    variant = get_model(model)
    payload: dict[str, np.ndarray] = {}

    if variant.name == "taught":
        if params is not None and "embed0.Em" in params:
            v = int(params["embed0.Em"].shape[0])
        elif Ptr is not None:
            v = int(Ptr.shape[-1])
        elif vocab_size is not None:
            v = int(vocab_size)
        else:
            v = variant.default_vocab_tiny

        rng = np.random.default_rng(0)
        if Xtr is None or Ytr is None or Ptr is None:
            n_tr = 8
            Xtr_arr = rng.integers(0, v, size=(n_tr, TAUGHT_L), dtype=np.int32)
            Ytr_arr = rng.integers(0, v, size=(n_tr, TAUGHT_L), dtype=np.int32)
            raw_p = rng.uniform(0.01, 1.0, size=(n_tr, TAUGHT_L, v))
            Ptr_arr = (raw_p / raw_p.sum(axis=-1, keepdims=True)).astype(np.float64)
        else:
            Xtr_arr = np.asarray(Xtr, dtype=np.int32)
            Ytr_arr = np.asarray(Ytr, dtype=np.int32)
            Ptr_arr = np.asarray(Ptr)

        if Xte is None or Yte is None:
            n_te = min(8, int(Xtr_arr.shape[0]))
            Xte_arr = np.asarray(Xtr_arr[:n_te], dtype=np.int32)
            Yte_arr = np.asarray(Ytr_arr[:n_te], dtype=np.int32)
        else:
            Xte_arr = np.asarray(Xte, dtype=np.int32)
            Yte_arr = np.asarray(Yte, dtype=np.int32)

        payload["V"] = np.asarray(float(v), dtype=np.float64)
        payload["Xtr"] = Xtr_arr
        payload["Ytr"] = Ytr_arr
        payload["Ptr"] = Ptr_arr
        payload["Xte"] = Xte_arr
        payload["Yte"] = Yte_arr
    elif variant.name == "grpo":
        if spec is None:
            spec = get_rung("tiny")
        if params is not None and "embed0.Em" in params:
            v = int(params["embed0.Em"].shape[0])
        elif vocab_size is not None:
            v = int(vocab_size)
        else:
            v = variant.default_vocab_tiny if spec.name == "tiny" else variant.default_vocab_ladder

        for dim_k, dim_v in spec.sel_data_dims(v).items():
            payload[dim_k] = np.asarray(float(dim_v), dtype=np.float64)
        dhg = (
            int(params["ffn0.Wg"].shape[0])
            if (params is not None and "ffn0.Wg" in params)
            else max(8, int(round((2.0 * float(spec.DH)) / 3.0)))
        )
        payload["DHG"] = np.asarray(float(dhg), dtype=np.float64)
        payload["EPS"] = np.asarray(float(grpo_eps), dtype=np.float64)
        payload["BETA"] = np.asarray(float(grpo_beta), dtype=np.float64)
        payload["ALPHA_SFT"] = np.asarray(float(grpo_alpha_sft), dtype=np.float64)

        rng = np.random.default_rng(0)
        if Xtr is None or Ytr is None:
            n_tr = max(2, int(spec.batch))
            Xtr_arr = rng.integers(0, v, size=(n_tr, spec.L), dtype=np.int32)
            Ytr_arr = rng.integers(0, v, size=(n_tr, spec.L), dtype=np.int32)
        else:
            Xtr_arr = np.asarray(Xtr, dtype=np.int32)
            Ytr_arr = np.asarray(Ytr, dtype=np.int32)

        tr_shape = Xtr_arr.shape
        onll_arr = (
            rng.uniform(1.0, 4.0, size=tr_shape).astype(np.float64)
            if OldNLL is None
            else np.asarray(OldNLL)
        )
        rnll_arr = (
            onll_arr.copy()
            if RefNLL is None
            else np.asarray(RefNLL)
        )
        adv_arr = (
            rng.normal(0.0, 0.5, size=tr_shape).astype(np.float64)
            if Adv is None
            else np.asarray(Adv)
        )
        rl_m_arr = (
            np.ones(tr_shape, dtype=np.float64)
            if RlMask is None
            else np.asarray(RlMask)
        )
        sft_m_arr = (
            np.zeros(tr_shape, dtype=np.float64)
            if SftMask is None
            else np.asarray(SftMask)
        )

        if Xte is None or Yte is None:
            n_ev = max(2, int(eval_windows))
            Xte_arr = rng.integers(0, v, size=(n_ev, spec.L), dtype=np.int32)
            Yte_arr = rng.integers(0, v, size=(n_ev, spec.L), dtype=np.int32)
        else:
            Xte_arr = np.asarray(Xte, dtype=np.int32)
            Yte_arr = np.asarray(Yte, dtype=np.int32)

        payload["Xtr"] = Xtr_arr
        payload["Ytr"] = Ytr_arr
        payload["OldNLL"] = onll_arr
        payload["RefNLL"] = rnll_arr
        payload["Adv"] = adv_arr
        payload["RlMask"] = rl_m_arr
        payload["SftMask"] = sft_m_arr
        payload["Xte"] = Xte_arr
        payload["Yte"] = Yte_arr
        payload["Clen"] = (
            np.ones((v,), dtype=np.float64)
            if clen is None
            else np.asarray(clen, dtype=np.float64)
        )
    elif variant.name == "dream":
        if spec is None:
            spec = get_rung("tiny")
        if params is not None and "embed0.Em" in params:
            v = int(params["embed0.Em"].shape[0])
        elif Ptr is not None:
            v = int(Ptr.shape[-1])
        elif vocab_size is not None:
            v = int(vocab_size)
        else:
            v = variant.default_vocab_tiny if spec.name == "tiny" else variant.default_vocab_ladder

        for dim_k, dim_v in spec.sel_data_dims(v).items():
            payload[dim_k] = np.asarray(float(dim_v), dtype=np.float64)
        dhg = (
            int(params["ffn0.Wg"].shape[0])
            if (params is not None and "ffn0.Wg" in params)
            else max(8, int(round((2.0 * float(spec.DH)) / 3.0)))
        )
        payload["DHG"] = np.asarray(float(dhg), dtype=np.float64)
        payload["BETA"] = np.asarray(float(grpo_beta), dtype=np.float64)
        payload["ALPHA_SFT"] = np.asarray(float(grpo_alpha_sft), dtype=np.float64)

        rng = np.random.default_rng(0)
        if Xtr is None or Ytr is None:
            n_tr = max(2, int(spec.batch))
            Xtr_arr = rng.integers(0, v, size=(n_tr, spec.L), dtype=np.int32)
            Ytr_arr = rng.integers(0, v, size=(n_tr, spec.L), dtype=np.int32)
        else:
            Xtr_arr = np.asarray(Xtr, dtype=np.int32)
            Ytr_arr = np.asarray(Ytr, dtype=np.int32)

        tr_shape = Xtr_arr.shape
        if Ptr is None:
            raw_p = rng.uniform(0.05, 1.0, size=(tr_shape[0], tr_shape[1], v))
            ptr_arr = (raw_p / raw_p.sum(axis=-1, keepdims=True)).astype(np.float64)
        else:
            ptr_arr = np.asarray(Ptr, dtype=np.float64)

        rnll_arr = (
            rng.uniform(1.0, 4.0, size=tr_shape).astype(np.float64)
            if RefNLL is None
            else np.asarray(RefNLL, dtype=np.float64)
        )
        d_m_arr = (
            np.ones(tr_shape, dtype=np.float64)
            if DMask is None
            else np.asarray(DMask, dtype=np.float64)
        )
        sft_m_arr = (
            np.zeros(tr_shape, dtype=np.float64)
            if SftMask is None
            else np.asarray(SftMask, dtype=np.float64)
        )

        if Xte is None or Yte is None:
            n_ev = max(2, int(eval_windows))
            Xte_arr = rng.integers(0, v, size=(n_ev, spec.L), dtype=np.int32)
            Yte_arr = rng.integers(0, v, size=(n_ev, spec.L), dtype=np.int32)
        else:
            Xte_arr = np.asarray(Xte, dtype=np.int32)
            Yte_arr = np.asarray(Yte, dtype=np.int32)

        payload["Xtr"] = Xtr_arr
        payload["Ytr"] = Ytr_arr
        payload["Ptr"] = ptr_arr
        payload["RefNLL"] = rnll_arr
        payload["DMask"] = d_m_arr
        payload["SftMask"] = sft_m_arr
        payload["Xte"] = Xte_arr
        payload["Yte"] = Yte_arr
        payload["Clen"] = (
            np.ones((v,), dtype=np.float64)
            if clen is None
            else np.asarray(clen, dtype=np.float64)
        )
    else:
        if spec is None:
            spec = get_rung("tiny")
        if params is not None and "embed0.Em" in params:
            v = int(params["embed0.Em"].shape[0])
        elif vocab_size is not None:
            v = int(vocab_size)
        else:
            v = variant.default_vocab_tiny if spec.name == "tiny" else variant.default_vocab_ladder

        for dim_k, dim_v in spec.sel_data_dims(v).items():
            payload[dim_k] = np.asarray(float(dim_v), dtype=np.float64)

        rng = np.random.default_rng(0)
        if stream is None:
            min_len = max(spec.L + spec.batch * 2 + 4, spec.L * 4)
            str_arr = rng.integers(0, v, size=(min_len,), dtype=np.int32)
        else:
            if max_stream_tokens is not None and int(stream.shape[0]) > max_stream_tokens:
                str_arr = np.asarray(stream[:max_stream_tokens])
            else:
                str_arr = np.asarray(stream)
            if str_arr.dtype not in (np.uint8, np.uint16, np.int32, np.int64, np.float32, np.float64):
                str_arr = str_arr.astype(np.int32)

        if Xte is None or Yte is None:
            n_ev = max(2, int(eval_windows))
            Xte_arr = rng.integers(0, v, size=(n_ev, spec.L), dtype=np.int32)
            Yte_arr = rng.integers(0, v, size=(n_ev, spec.L), dtype=np.int32)
        else:
            Xte_arr = np.asarray(Xte, dtype=np.int32)
            Yte_arr = np.asarray(Yte, dtype=np.int32)

        payload["Str"] = str_arr
        payload["Xte"] = Xte_arr
        payload["Yte"] = Yte_arr
        if variant.name == "bpe":
            if clen is None:
                payload["Clen"] = np.ones((v,), dtype=np.float64)
            else:
                payload["Clen"] = np.asarray(clen, dtype=np.float64)

    if params is not None:
        for pname, parr in params.items():
            arr = np.asarray(parr)
            if arr.dtype not in (np.float32, np.float64):
                arr = arr.astype(np.float32)
            payload[f"p::{pname}"] = arr

    if opt_m is not None:
        for pname, marr in opt_m.items():
            arr = np.asarray(marr)
            if arr.dtype not in (np.float32, np.float64):
                arr = arr.astype(np.float64)
            payload[f"opt_m::{pname}"] = arr

    if opt_v is not None:
        for pname, varr in opt_v.items():
            arr = np.asarray(varr)
            if arr.dtype not in (np.float32, np.float64):
                arr = arr.astype(np.float64)
            payload[f"opt_v::{pname}"] = arr

    if opt_step is not None:
        payload["opt::step"] = np.asarray(float(int(opt_step)), dtype=np.float64)
    if opt_horizon_steps is not None:
        payload["opt::horizon_steps"] = np.asarray(float(int(opt_horizon_steps)), dtype=np.float64)
    if opt_min_lr_ratio is not None:
        payload["opt::min_lr_ratio"] = np.asarray(float(opt_min_lr_ratio), dtype=np.float64)
    if opt_weight_decay is not None and float(opt_weight_decay) > 0.0:
        payload["opt::weight_decay"] = np.asarray(float(opt_weight_decay), dtype=np.float64)
    if opt_grad_clip is not None and float(opt_grad_clip) > 0.0:
        payload["opt::grad_clip"] = np.asarray(float(opt_grad_clip), dtype=np.float64)

    return payload


def _save_npz(path: Path, payload: dict[str, np.ndarray], *, compressed: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    comp = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    with zipfile.ZipFile(path, mode="w", compression=comp, allowZip64=True) as zf:
        for key, arr in payload.items():
            arr_np = np.asarray(arr)
            contig = arr_np if arr_np.ndim == 0 else np.ascontiguousarray(arr_np)
            with zf.open(f"{key}.npy", mode="w", force_zip64=True) as entry:
                np.lib.format.write_array(entry, contig)
    return path


def _run_sel2metal(args: list[str], *, binary: str | Path | None = None) -> subprocess.CompletedProcess[str]:
    exe = find_sel2metal(binary)
    proc = subprocess.run(
        [str(exe), *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(
            f"sel2metal failed (exit {proc.returncode}) on {' '.join([exe.name, *args])}:\n{detail}"
        )
    return proc


# ---------------------------------------------------------------- Metal compilation target

def compile_to_metal(
    *,
    model: str = "char",
    rung: str | RungSpec = "tiny",
    target: str | None = None,
    precision: str = "f32",
    out_metal: str | Path,
    corpus=None,
    ckpt_dir: str | Path | None = None,
    params: dict[str, np.ndarray] | None = None,
    vocab_size: int | None = None,
    teach_npz: str | Path | None = None,
    via: str | None = None,
    seed: int = 0,
    eval_windows: int = 32,
    max_stream_tokens: int | None = 16_384,
    emit_ir: bool = True,
    export_data: bool = True,
    binary: str | Path | None = None,
) -> MetalCompileArtifact:
    """Compile `models/{char,bpe,taught}.sel` to a standalone `.metal` compute shader.

    Writes:
      - `<out_metal>`               : standalone Metal Shading Language source (`.metal`)
      - `<stem>.ir.txt`             : pruned Ranked Tensor SSA IR (`emit_ir=True`)
      - `<stem>.data.npz`           : companion `.npz` input/weight bundle (`export_data=True`)
      - `<stem>.manifest.json`      : compilation receipt with kernel counts, hashes & CLI repro
    """
    from .checkpoint import load_checkpoint
    from .corpus import make_eval_windows

    variant = get_model(model)
    prec = precision.strip().lower()
    if prec not in ("f32", "df64"):
        raise ValueError(f"Unsupported Metal precision {precision!r}; expected 'f32' or 'df64'")

    tgt = (target or DEFAULT_COMPILE_TARGET[variant.name]).strip()
    valid_tgts = MODEL_TARGETS[variant.name]
    if tgt not in valid_tgts:
        raise ValueError(
            f"Unknown target {tgt!r} for models/{variant.sel_filename}; "
            f"available targets: {', '.join(valid_tgts)}"
        )

    spec: RungSpec | None
    if variant.name == "taught":
        spec = None
        rung_name = "talk_34k"
    else:
        spec = rung if isinstance(rung, RungSpec) else get_rung(rung)
        rung_name = spec.name

    ckpt_step: int | None = None
    weights_sha: str | None = None
    resolved_params = params
    if ckpt_dir is not None:
        st = load_checkpoint(Path(ckpt_dir))
        resolved_params = st.params
        ckpt_step = st.step
        weights_sha = st.weights_sha256
        if spec is not None and "posenc0.P" in st.params:
            ckpt_L = int(st.params["posenc0.P"].shape[0])
            ckpt_DM = int(st.params["posenc0.P"].shape[1])
            if ckpt_L != spec.L or ckpt_DM != spec.DM:
                raise ValueError(
                    f"Checkpoint {ckpt_dir} has (L={ckpt_L}, DM={ckpt_DM}), "
                    f"which does not match rung {spec.name!r} (L={spec.L}, DM={spec.DM})"
                )
        elif spec is not None and "embed0.Em" in st.params:
            ckpt_DM = int(st.params["embed0.Em"].shape[1])
            if ckpt_DM != spec.DM:
                raise ValueError(
                    f"Checkpoint {ckpt_dir} has DM={ckpt_DM}, "
                    f"which does not match rung {spec.name!r} (DM={spec.DM})"
                )

    stream = None
    Xte = Yte = None
    clen = None
    Xtr = Ytr = Ptr = None

    if variant.name == "taught" and teach_npz is not None:
        with np.load(Path(teach_npz), allow_pickle=False) as z:
            Xtr = np.asarray(z["Xtr"], dtype=np.int32)
            Ytr = np.asarray(z["Ytr"], dtype=np.int32)
            Ptr = np.asarray(z["Ptr"])
            if "Xte" in z and "Yte" in z:
                Xte = np.asarray(z["Xte"], dtype=np.int32)
                Yte = np.asarray(z["Yte"], dtype=np.int32)
            else:
                n_te = max(2, min(eval_windows, len(Xtr) // 4 or len(Xtr)))
                Xte = Xtr[-n_te:]
                Yte = Ytr[-n_te:]

    if corpus is not None and variant.name != "taught":
        assert spec is not None
        if corpus.tokenizer != variant.tokenizer:
            raise ValueError(
                f"Model {variant.name!r} expects {variant.tokenizer!r} shards, "
                f"got {corpus.tokenizer!r}"
            )
        vocab_size = corpus.vocab_size
        clen = corpus.clen_vector
        stream = corpus.open_train()
        Xte, Yte = make_eval_windows(
            corpus.open_hold(), spec.L, max_windows=eval_windows, stride=spec.L2
        )

    eff_via = via
    if eff_via is None and spec is not None and tgt == "fit":
        cpt = corpus.chars_per_token if corpus is not None else variant.default_chars_per_token
        eff_via = build_via_clause(
            spec,
            steps=spec.steps_for(cpt),
            batch=spec.batch,
            warmup_steps=spec.warmup_steps,
            measure_rows=min(1024, len(Xte) if Xte is not None else eval_windows),
        )

    payload = build_sel2metal_data(
        model=variant.name,
        spec=spec,
        vocab_size=vocab_size,
        stream=stream,
        Xte=Xte,
        Yte=Yte,
        clen=clen,
        params=resolved_params,
        Xtr=Xtr,
        Ytr=Ytr,
        Ptr=Ptr,
        max_stream_tokens=max_stream_tokens,
        eval_windows=eval_windows,
    )

    eff_vocab = int(round(float(payload["V"])))
    if variant.name == "taught":
        n_params = taught_param_count(eff_vocab)
    elif variant.name == "grpo":
        from .chat import r2_08_param_count

        n_params = r2_08_param_count(spec, eff_vocab)  # type: ignore[arg-type]
    else:
        n_params = spec.param_count(eff_vocab)  # type: ignore[union-attr]

    metal_path = Path(out_metal)
    if metal_path.suffix != ".metal":
        metal_path = metal_path.with_suffix(".metal")
    metal_path.parent.mkdir(parents=True, exist_ok=True)
    stem_base = metal_path.with_suffix("")
    ir_path = Path(f"{stem_base}.ir.txt") if emit_ir else None
    data_out_path = Path(f"{stem_base}.data.npz") if export_data else None
    manifest_path = Path(f"{stem_base}.manifest.json")

    info = sel2metal_info(binary)
    exe = Path(info["binary"])

    with tempfile.TemporaryDirectory() as td:
        work_npz = data_out_path if data_out_path is not None else (Path(td) / "input.npz")
        _save_npz(work_npz, payload, compressed=(data_out_path is not None))

        common_flags = ["--data", str(work_npz)]
        if eff_via:
            common_flags.extend(["--via", f"{DEFAULT_COMPILE_TARGET[variant.name]} via {eff_via}"
                                 if " via " not in eff_via else eff_via])
        if seed != 0:
            common_flags.extend(["--seed", str(seed)])

        _run_sel2metal(
            [
                "emit",
                str(variant.sel_path),
                tgt,
                "--precision",
                prec,
                "-o",
                str(metal_path),
                *common_flags,
            ],
            binary=exe,
        )

        ir_nodes = 0
        if ir_path is not None:
            ir_proc = _run_sel2metal(
                ["ir", str(variant.sel_path), tgt, *common_flags],
                binary=exe,
            )
            ir_path.write_text(ir_proc.stdout, encoding="utf-8")
            ir_nodes = len(_IR_VALUE_RE.findall(ir_proc.stdout))

    msl_bytes = metal_path.read_bytes()
    msl_text = msl_bytes.decode("utf-8", errors="replace")
    kernel_names = tuple(_KERNEL_RE.findall(msl_text))
    metal_sha = hashlib.sha256(msl_bytes).hexdigest()

    data_flag = f" --data {data_out_path}" if data_out_path is not None else ""
    via_flag = (
        f" --via '{DEFAULT_COMPILE_TARGET[variant.name]} via {eff_via}'"
        if (eff_via and " via " not in eff_via)
        else (f" --via '{eff_via}'" if eff_via else "")
    )
    repro = (
        f"{exe} emit {variant.sel_path} {tgt} --precision {prec}{data_flag}{via_flag} -o {metal_path}",
        f"{exe} run {variant.sel_path} {tgt}{data_flag}{via_flag} --backend {'metal-f32' if prec == 'f32' else 'metal-df64'}",
    )

    artifact = MetalCompileArtifact(
        model=variant.name,
        sel_file=f"models/{variant.sel_filename}",
        rung=rung_name,
        target=tgt,
        precision=prec,
        via=eff_via,
        vocab_size=eff_vocab,
        param_count=n_params,
        kernel_count=len(kernel_names),
        kernel_names=kernel_names,
        ir_node_count=ir_nodes,
        metal_bytes=len(msl_bytes),
        metal_sha256=metal_sha,
        checkpoint_step=ckpt_step,
        weights_sha256=weights_sha,
        sel2metal_binary=str(exe),
        sel2metal_version=info["version"],
        metal_path=metal_path,
        ir_path=ir_path,
        data_path=data_out_path,
        manifest_path=manifest_path,
        repro_commands=repro,
    )
    manifest_path.write_text(json.dumps(artifact.to_dict(), indent=2) + "\n", encoding="utf-8")
    return artifact


# ---------------------------------------------------------------- Native execution & training

def init_params_via_sel2metal(
    spec: RungSpec,
    vocab_size: int,
    seed: int = 0,
    *,
    model: str = "char",
    clen: np.ndarray | None = None,
    binary: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Instantiate `models/{model}.sel` in `sel2metal` and extract its initial parameters."""
    variant = get_model(model)
    if variant.name == "taught":
        expected_shapes = taught_param_shapes(vocab_size)
    elif variant.name == "grpo":
        from .chat import r2_08_param_shapes

        expected_shapes = r2_08_param_shapes(spec, vocab_size)
    else:
        expected_shapes = param_shapes(
            **{k: spec.sel_data_dims(vocab_size)[k] for k in ("V", "L", "DM", "DK", "NH", "DH", "NL")}
        )
    sel_target = DEFAULT_COMPILE_TARGET[variant.name]
    payload = build_sel2metal_data(
        model=variant.name,
        spec=spec,
        vocab_size=vocab_size,
        clen=clen,
        max_stream_tokens=max(spec.L + 2, 16),
        eval_windows=1,
    )
    with tempfile.TemporaryDirectory() as td:
        in_npz = _save_npz(Path(td) / "init_in.npz", payload)
        out_npz = Path(td) / "init_out.npz"
        _run_sel2metal(
            [
                "run",
                str(variant.sel_path),
                sel_target,
                "--data",
                str(in_npz),
                "--via",
                f"{sel_target} via sgd(0.0, 1) batch 1 measure 1",
                "--seed",
                str(seed),
                "--backend",
                "cpu",
                "--out",
                str(out_npz),
            ],
            binary=binary,
        )
        with np.load(out_npz, allow_pickle=False) as z:
            params = {}
            for pname, pshape in expected_shapes.items():
                key = f"{sel_target}.{pname}"
                params[pname] = np.asarray(z[key], dtype=np.float64).reshape(pshape)
            return params


def eval_on_sel2metal(
    *,
    model: str = "char",
    spec: RungSpec | None = None,
    params: dict[str, np.ndarray],
    Xte: np.ndarray,
    Yte: np.ndarray,
    vocab_size: int | None = None,
    clen: np.ndarray | None = None,
    Xtr: np.ndarray | None = None,
    Ytr: np.ndarray | None = None,
    OldNLL: np.ndarray | None = None,
    RefNLL: np.ndarray | None = None,
    Adv: np.ndarray | None = None,
    RlMask: np.ndarray | None = None,
    DMask: np.ndarray | None = None,
    SftMask: np.ndarray | None = None,
    grpo_eps: float = 0.2,
    grpo_beta: float = 0.04,
    grpo_alpha_sft: float = 0.5,
    sel2metal_backend: str = "auto",
    binary: str | Path | None = None,
    params_npz: str | Path | None = None,
) -> dict[str, float]:
    """Evaluate `models/{char,bpe,taught,grpo}.sel` targets directly via `sel2metal run`."""
    import gc
    variant = get_model(model)
    backend_flag = parse_sel2metal_backend_flag(sel2metal_backend)
    eval_tgts = list(EVAL_TARGETS[variant.name])

    def _write_streaming_eval_npz(dst_npz: Path, header_dict: dict[str, np.ndarray]) -> Path:
        import fcntl, sys
        dst_npz.parent.mkdir(parents=True, exist_ok=True)
        with open(dst_npz, "wb") as dst_fh:
            if sys.platform == "darwin":
                try:
                    fcntl.fcntl(dst_fh.fileno(), getattr(fcntl, "F_NOCACHE", 48), 1)
                except Exception:
                    pass
            with zipfile.ZipFile(dst_fh, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
                for hk, hv in header_dict.items():
                    arr_np = np.asarray(hv)
                    contig = arr_np if arr_np.ndim == 0 else np.ascontiguousarray(arr_np)
                    with zf.open(f"{hk}.npy", mode="w", force_zip64=True) as entry:
                        np.lib.format.write_array(entry, contig)
                if params is None and params_npz is not None:
                    assert spec is not None
                    dims_ev = spec.sel_data_dims(vocab_size)
                    sh_ev = param_shapes(**{k: dims_ev[k] for k in ("V", "L", "DM", "DK", "NH", "DH", "NL")})
                    with open(Path(params_npz), "rb") as src_fh:
                        if sys.platform == "darwin":
                            try:
                                fcntl.fcntl(src_fh.fileno(), getattr(fcntl, "F_NOCACHE", 48), 1)
                            except Exception:
                                pass
                        with np.load(src_fh, allow_pickle=False) as zp:
                            zp_files = set(zp.files)
                            for pk in sorted(sh_ev):
                                src_k = f"p::{pk}" if f"p::{pk}" in zp_files else pk
                                parr = np.ascontiguousarray(np.asarray(zp[src_k], dtype=np.float32).reshape(sh_ev[pk]))
                                with zf.open(f"p::{pk}.npy", mode="w", force_zip64=True) as entry:
                                    np.lib.format.write_array(entry, parr)
                                del parr
        return dst_npz

    if variant.name != "taught" and spec is None:
        if "posenc0.P" in params:
            L = int(params["posenc0.P"].shape[0])
            DM = int(params["posenc0.P"].shape[1])
            DH = int(params["ffn0.W1"].shape[0])
        else:
            L = int(np.asarray(Xte).shape[1])
            DM = int(params["embed0.Em"].shape[1])
            dhg_val = int(params["ffn0.Wg"].shape[0])
            DH = int(round(1.5 * float(dhg_val)))
        NH = int(params["attn0.Wq"].shape[0])
        DK = int(params["attn0.Wq"].shape[1])
        NL = sum(1 for k in params if k.endswith(".Wq") and k.startswith("attn"))
        spec = RungSpec(
            name="custom",
            stage="eval",
            L=L,
            DM=DM,
            DK=DK,
            NH=NH,
            DH=DH,
            NL=NL,
            lr=1e-3,
            weight_decay=0.0,
            grad_clip=1.0,
            batch=16,
            passes=1.0,
            target_chars=L * 16,
            warmup_steps=0,
            dtype="f32",
            predicted_nats=0.0,
            gate_rule="",
        )

    # Chunk large long-context evaluation sets (e.g. L=2048, NL=20) so a single Metal dispatch never
    # allocates [N_eval, NH, L, L] across hundreds/thousands of windows at once.
    # For forward-only eval (`Xtr is None`) at `L <= 1024`, 4 windows take <0.75 GB/layer so all 4 windows run in 1 pass instead of writing 4 x 6.9 GB `.npz` files!
    seq_L = int(spec.L) if spec is not None else int(Xte.shape[1])
    attn_floats_per_win = (int(spec.NL) * int(spec.NH) * seq_L * seq_L) if spec is not None else (16 * seq_L * seq_L)
    min_chunk = 4 if (Xtr is None and seq_L <= 1024) else (1 if attn_floats_per_win >= (1 << 28) else 2)
    chunk_cap = max(min_chunk, min(64, (1 << 23) // max(1, seq_L * seq_L), (1 << 29) // max(1, attn_floats_per_win)))
    if variant.name == "bpe" and len(Xte) > chunk_cap and Xtr is None:
        chunk_tgts = tuple(dict.fromkeys((*eval_tgts, "full_chars", "tail_chars")))
        tot_w = 0.0
        tot_full_c = 0.0
        tot_tail_c = 0.0
        sum_full_nll = 0.0
        sum_tail_nll = 0.0
        sum_tok_loss = 0.0
        sum_tok_tail = 0.0
        t0 = time.time()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for off in range(0, len(Xte), chunk_cap):
                x_sub = Xte[off : off + chunk_cap]
                y_sub = Yte[off : off + chunk_cap]
                n_sub = float(len(x_sub))
                sub_payload = build_sel2metal_data(
                    model=variant.name,
                    spec=spec,
                    vocab_size=vocab_size,
                    Xte=x_sub,
                    Yte=y_sub,
                    clen=clen,
                    params=params,
                    max_stream_tokens=(spec.L + 8) if spec is not None else None,
                    eval_windows=len(x_sub),
                )
                in_npz = _write_streaming_eval_npz(td_p / "eval_in.npz", sub_payload)
                del sub_payload
                gc.collect()
                out_npz = td_p / "eval_out.npz"
                _run_sel2metal(
                    [
                        "run",
                        str(variant.sel_path),
                        *chunk_tgts,
                        "--data",
                        str(in_npz),
                        "--backend",
                        backend_flag,
                        "--out",
                        str(out_npz),
                    ],
                    binary=binary,
                )
                in_npz.unlink(missing_ok=True)
                with np.load(out_npz, allow_pickle=False) as z:
                    fc = float(np.asarray(z["full_chars"]).reshape(-1)[0])
                    tc = float(np.asarray(z["tail_chars"]).reshape(-1)[0])
                    tot_w += n_sub
                    tot_full_c += n_sub * fc
                    tot_tail_c += n_sub * tc
                    if "loss" in z:
                        sum_full_nll += n_sub * fc * float(np.asarray(z["loss"]).reshape(-1)[0])
                    if "tail_loss" in z:
                        sum_tail_nll += n_sub * tc * float(np.asarray(z["tail_loss"]).reshape(-1)[0])
                    if "tok_loss" in z:
                        sum_tok_loss += n_sub * float(np.asarray(z["tok_loss"]).reshape(-1)[0])
                    if "tok_tail_loss" in z:
                        sum_tok_tail += n_sub * float(np.asarray(z["tok_tail_loss"]).reshape(-1)[0])
        metrics: dict[str, float] = {"elapsed_s": time.time() - t0}
        if "loss" in eval_tgts:
            metrics["loss"] = sum_full_nll / max(1e-12, tot_full_c)
        if "tail_loss" in eval_tgts:
            metrics["tail_loss"] = sum_tail_nll / max(1e-12, tot_tail_c)
        if "tok_loss" in eval_tgts:
            metrics["tok_loss"] = sum_tok_loss / max(1.0, tot_w)
        if "tok_tail_loss" in eval_tgts:
            metrics["tok_tail_loss"] = sum_tok_tail / max(1.0, tot_w)
        return metrics

    payload = build_sel2metal_data(
        model=variant.name,
        spec=spec,
        vocab_size=vocab_size,
        Xte=Xte,
        Yte=Yte,
        clen=clen,
        params=params,
        Xtr=Xtr,
        Ytr=Ytr,
        OldNLL=OldNLL,
        RefNLL=RefNLL,
        Adv=Adv,
        RlMask=RlMask,
        SftMask=SftMask,
        grpo_eps=grpo_eps,
        grpo_beta=grpo_beta,
        grpo_alpha_sft=grpo_alpha_sft,
        max_stream_tokens=(spec.L + 8) if spec is not None else None,
        eval_windows=len(Xte),
    )

    with tempfile.TemporaryDirectory() as td:
        in_npz = _write_streaming_eval_npz(Path(td) / "eval_in.npz", payload)
        del payload
        gc.collect()
        out_npz = Path(td) / "eval_out.npz"
        t0 = time.time()
        _run_sel2metal(
            [
                "run",
                str(variant.sel_path),
                *eval_tgts,
                "--data",
                str(in_npz),
                "--backend",
                backend_flag,
                "--out",
                str(out_npz),
            ],
            binary=binary,
        )
        elapsed = time.time() - t0
        with np.load(out_npz, allow_pickle=False) as z:
            metrics = {t: float(np.asarray(z[t]).reshape(-1)[0]) for t in eval_tgts}
            metrics["elapsed_s"] = elapsed
            return metrics


def train_taught_on_sel2metal(
    teach_npz: str | Path,
    *,
    Xte: np.ndarray | None = None,
    Yte: np.ndarray | None = None,
    vocab_size: int = 65,
    steps: int = 400,
    lr: float = 0.01,
    batch: int = 64,
    warmup_steps: int = 20,
    start_params: dict[str, np.ndarray] | None = None,
    seed: int = 0,
    sel2metal_backend: str = "auto",
    binary: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Train `models/taught.sel` on soft teacher targets `(Xtr, Ytr, Ptr)` via `sel2metal`."""
    variant = get_model("taught")
    backend_flag = parse_sel2metal_backend_flag(sel2metal_backend)
    with np.load(Path(teach_npz), allow_pickle=False) as z:
        Xtr = np.asarray(z["Xtr"], dtype=np.int32)
        Ytr = np.asarray(z["Ytr"], dtype=np.int32)
        Ptr = np.asarray(z["Ptr"])
        v = int(Ptr.shape[-1]) if Ptr.ndim == 3 else int(vocab_size)
        if Xte is None or Yte is None:
            if "Xte" in z and "Yte" in z:
                Xte = np.asarray(z["Xte"], dtype=np.int32)
                Yte = np.asarray(z["Yte"], dtype=np.int32)
            else:
                n_te = max(2, min(32, len(Xtr)))
                Xte = Xtr[-n_te:]
                Yte = Ytr[-n_te:]

    eff_batch = max(1, min(int(batch), len(Xtr)))
    wu_part = f"warmup {int(warmup_steps)} " if warmup_steps > 0 else ""
    via_spec = f"taught via adam({float(lr):g}, {max(1, int(steps))}) batch {eff_batch} {wu_part}decay cosine"

    payload = build_sel2metal_data(
        model="taught",
        vocab_size=v,
        Xtr=Xtr,
        Ytr=Ytr,
        Ptr=Ptr,
        Xte=Xte,
        Yte=Yte,
        params=start_params,
    )
    shapes = taught_param_shapes(v)

    with tempfile.TemporaryDirectory() as td:
        in_npz = _save_npz(Path(td) / "taught_in.npz", payload)
        out_npz = Path(td) / "taught_out.npz"
        t0 = time.time()
        _run_sel2metal(
            [
                "run",
                str(variant.sel_path),
                "taught",
                "taught_heldout",
                "--data",
                str(in_npz),
                "--via",
                via_spec,
                "--seed",
                str(seed),
                "--backend",
                backend_flag,
                "--out",
                str(out_npz),
            ],
            binary=binary,
        )
        elapsed = time.time() - t0
        with np.load(out_npz, allow_pickle=False) as z:
            solved = {
                pname: np.asarray(z[f"taught.{pname}"], dtype=np.float32).reshape(pshape)
                for pname, pshape in shapes.items()
            }
            held = float(np.asarray(z["taught_heldout"]).reshape(-1)[0])
            return solved, {"taught_heldout": held, "elapsed_s": elapsed}


def export_metal_Params_from_reference(
    spec: RungSpec,
    vocab_size: int,
    *,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Convenience helper returning reference-initialized float32 parameters."""
    return reference.init_params_numpy(spec, vocab_size, seed=seed)
