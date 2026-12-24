"""Core Selection Calculus (`models/grpo.sel`) referee and multi-backend execution
runners for Continual Predictive-Sentiment Group Relative Policy Optimization.

Implements:
  1. Independent `float64`/`float32` NumPy reference evaluator for `models/grpo.sel`
     (`token_nll_r2_08_numpy`, `schulman_kl_from_nll`, `grpo_token_loss_from_nll`,
     `eval_grpo_objective_numpy`) matching `sel2metal` (`cpu`, `metal-f32`,
     `metal-df64`), PyTorch, and JAX to `< 1e-11` in double precision.
  2. Validated `GrpoBatch` container for dual-masked continual RL + SFT anchor
     replay windows `(Xtr, Ytr, OldNLL, RefNLL, Adv, RlMask, SftMask)`.
  3. Multi-backend stateful Adam runners (`_Sel2MetalGrpoRunner`, `_TorchGrpoRunner`,
     `_JaxGrpoRunner`, `make_grpo_runner`) preserving Adam first/second moments
     (`opt_m`, `opt_v`) across online micro-chunks.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .chat import (
    detect_best_backend,
    eval_r2_08_loss_numpy,
    forward_r2_08_numpy,
    r2_08_param_shapes,
    sel2metal_gpu_eval_windows,
    swiglu_hidden_dim,
)
from .metal import (
    build_sel2metal_data,
    find_sel2metal,
    parse_sel2metal_backend_flag,
    sel2metal_info,
)
from .models import get_model
from .rungs import RungSpec


@dataclass(frozen=True)
class GRPOConfig:
    """Hyperparameters for `models/grpo.sel`."""

    eps: float = 0.20
    beta: float = 0.04
    alpha_sft: float = 0.50
    log_ratio_clip: float = 10.0

    def __post_init__(self) -> None:
        if self.eps < 0.0:
            raise ValueError(f"GRPO eps must be >= 0, got {self.eps}")
        if self.beta < 0.0:
            raise ValueError(f"GRPO beta must be >= 0, got {self.beta}")
        if self.alpha_sft < 0.0:
            raise ValueError(f"GRPO alpha_sft must be >= 0, got {self.alpha_sft}")
        if self.log_ratio_clip <= 0.0:
            raise ValueError(f"GRPO log_ratio_clip must be > 0, got {self.log_ratio_clip}")


@dataclass(frozen=True)
class GrpoBatch:
    """Windowed `[N, L]` batch consumed by `models/grpo.sel`."""

    Xtr: np.ndarray
    Ytr: np.ndarray
    OldNLL: np.ndarray
    RefNLL: np.ndarray
    Adv: np.ndarray
    RlMask: np.ndarray
    SftMask: np.ndarray

    def validate(self, expected_L: int | None = None, vocab_size: int | None = None) -> "GrpoBatch":
        x = np.asarray(self.Xtr, dtype=np.int32)
        y = np.asarray(self.Ytr, dtype=np.int32)
        if x.ndim != 2 or y.shape != x.shape:
            raise ValueError(f"Expected 2D matching Xtr/Ytr shapes, got {x.shape} vs {y.shape}")
        n, l = x.shape
        if n < 1 or l < 1:
            raise ValueError(f"GrpoBatch must be non-empty, got shape {x.shape}")
        if expected_L is not None and l != int(expected_L):
            raise ValueError(f"GrpoBatch length L={l} != expected L={expected_L}")
        if vocab_size is not None:
            v = int(vocab_size)
            if int(x.min()) < 0 or int(x.max()) >= v or int(y.min()) < 0 or int(y.max()) >= v:
                raise ValueError(f"Token IDs out of range [0, {v})")

        for name, arr in (
            ("OldNLL", self.OldNLL),
            ("RefNLL", self.RefNLL),
            ("Adv", self.Adv),
            ("RlMask", self.RlMask),
            ("SftMask", self.SftMask),
        ):
            a = np.asarray(arr, dtype=np.float64)
            if a.shape != x.shape:
                raise ValueError(f"{name} shape {a.shape} != Xtr shape {x.shape}")
            if not np.all(np.isfinite(a)):
                raise ValueError(f"{name} contains non-finite values")
        return self

    @property
    def num_rows(self) -> int:
        return int(self.Xtr.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.Xtr.shape[1])


def token_nll_r2_08_numpy(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    *,
    dtype=np.float64,
) -> np.ndarray:
    """Return exact per-position cross-entropy `xent(net(x)[i], y[i])` of shape `[B, L]`."""
    X_i = np.asarray(X, dtype=np.int64)
    Y_i = np.asarray(Y, dtype=np.int64)
    squeeze = X_i.ndim == 1
    if squeeze:
        X_i = X_i[None, :]
        Y_i = Y_i[None, :]
    logits = forward_r2_08_numpy(params, X_i, dtype=dtype)
    mx = np.max(logits, axis=-1, keepdims=True)
    lse = mx[..., 0] + np.log(np.sum(np.exp(logits - mx), axis=-1))
    picked = np.take_along_axis(logits, Y_i[:, :, None], axis=-1)[..., 0]
    nll = lse - picked
    return nll[0] if squeeze else nll


def schulman_kl_from_nll(
    nll: np.ndarray,
    ref_nll: np.ndarray,
    *,
    log_clip: float = 10.0,
) -> np.ndarray:
    """Unbiased non-negative Schulman reverse-KL estimator `pi_ref/pi - log(pi_ref/pi) - 1`.

    Expressed in NLL space (`delta = nll - ref_nll = log(pi_ref / pi)`), matching
    `kl_tok(nll, rnll)` in `models/grpo.sel`.
    """
    delta = np.asarray(nll, dtype=np.float64) - np.asarray(ref_nll, dtype=np.float64)
    clamped = np.clip(delta, -float(log_clip), float(log_clip))
    return np.exp(clamped) - delta - 1.0


def grpo_token_loss_from_nll(
    nll: np.ndarray,
    old_nll: np.ndarray,
    ref_nll: np.ndarray,
    adv: np.ndarray,
    *,
    eps: float = 0.20,
    beta: float = 0.04,
    log_clip: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact token-level `grpo_tok` loss from `models/grpo.sel`.

    Returns `(tok_loss, ratio, kl)` arrays matching the input shape.
    """
    nll_f = np.asarray(nll, dtype=np.float64)
    onll_f = np.asarray(old_nll, dtype=np.float64)
    rnll_f = np.asarray(ref_nll, dtype=np.float64)
    adv_f = np.asarray(adv, dtype=np.float64)

    log_r = np.clip(onll_f - nll_f, -float(log_clip), float(log_clip))
    ratio = np.exp(log_r)
    ratio_c = np.clip(ratio, 1.0 - float(eps), 1.0 + float(eps))
    surr = np.maximum(-ratio * adv_f, -ratio_c * adv_f)
    kl = schulman_kl_from_nll(nll_f, rnll_f, log_clip=log_clip)
    return surr + float(beta) * kl, ratio, kl


def eval_grpo_objective_numpy(
    params: dict[str, np.ndarray],
    batch: GrpoBatch,
    *,
    cfg: GRPOConfig = GRPOConfig(),
    dtype=np.float64,
) -> dict[str, float]:
    """Independent NumPy referee for `grpo_obj` in `models/grpo.sel`."""
    batch.validate()
    nll = token_nll_r2_08_numpy(params, batch.Xtr, batch.Ytr, dtype=dtype).astype(np.float64)
    m_rl = np.asarray(batch.RlMask, dtype=np.float64)
    m_sft = np.asarray(batch.SftMask, dtype=np.float64)

    tok_rl, ratio, kl = grpo_token_loss_from_nll(
        nll,
        batch.OldNLL,
        batch.RefNLL,
        batch.Adv,
        eps=cfg.eps,
        beta=cfg.beta,
        log_clip=cfg.log_ratio_clip,
    )
    rl_part = m_rl * tok_rl
    sft_part = float(cfg.alpha_sft) * m_sft * nll
    row_losses = np.sum(rl_part + sft_part, axis=-1) / float(batch.seq_len)

    rl_denom = max(1e-12, float(np.sum(np.abs(m_rl))))
    sft_denom = max(1e-12, float(np.sum(np.abs(m_sft))))
    clipped = (np.abs(ratio - 1.0) > float(cfg.eps)).astype(np.float64) * (np.abs(m_rl) > 0.0)
    return {
        "grpo_obj": float(np.mean(row_losses)),
        "rl_term": float(np.mean(np.sum(rl_part, axis=-1) / float(batch.seq_len))),
        "sft_term": float(np.mean(np.sum(sft_part, axis=-1) / float(batch.seq_len))),
        "mean_kl": float(np.sum(np.abs(m_rl) * kl) / rl_denom) if np.any(m_rl != 0.0) else 0.0,
        "mean_sft_nll": float(np.sum(np.abs(m_sft) * nll) / sft_denom) if np.any(m_sft != 0.0) else 0.0,
        "clip_fraction": float(np.sum(clipped) / rl_denom) if np.any(m_rl != 0.0) else 0.0,
    }


class _Sel2MetalGrpoRunner:
    """Executes `models/grpo.sel` chunks via `sel2metal` (`metal-f32`, `metal-df64`, or `cpu`)."""

    def __init__(
        self,
        *,
        exe: Path,
        s2m_backend: str,
        spec: RungSpec,
        vocab_size: int,
        clen: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        params: dict[str, np.ndarray],
        opt_m: dict[str, np.ndarray] | None = None,
        opt_v: dict[str, np.ndarray] | None = None,
        cur_step: int = 0,
        cfg: GRPOConfig = GRPOConfig(),
        seed: int = 0,
    ) -> None:
        self.exe = exe
        self.s2m_backend = parse_sel2metal_backend_flag(s2m_backend)
        self.sel_path = get_model("grpo").sel_path
        self.spec = spec
        self.vocab_size = int(vocab_size)
        self.clen = np.asarray(clen, dtype=np.float64)
        self.shapes = r2_08_param_shapes(spec, self.vocab_size)
        self.n_params = int(sum(math.prod(sh) for sh in self.shapes.values()))
        self.cfg = cfg

        X_v = np.asarray(X_val, dtype=np.int32)
        Y_v = np.asarray(Y_val, dtype=np.int32)
        if self.s2m_backend.startswith(("metal", "cuda")):
            ev_cap = sel2metal_gpu_eval_windows(self.n_params, spec.batch, len(X_v))
            if len(X_v) > ev_cap:
                idx = np.linspace(0, len(X_v) - 1, ev_cap, dtype=np.int64)
                X_v = np.ascontiguousarray(X_v[idx])
                Y_v = np.ascontiguousarray(Y_v[idx])
        self.X_val = X_v
        self.Y_val = Y_v

        st_dt = np.float32 if self.s2m_backend in ("metal-f32", "cuda-f32", "cuda-tc") else np.float64
        self.state_dtype = st_dt
        opt_m = opt_m or {}
        opt_v = opt_v or {}
        self.params = {k: np.array(v, dtype=st_dt, copy=True) for k, v in params.items()}
        self.opt_m = {
            k: np.array(opt_m[k], dtype=st_dt, copy=True)
            if k in opt_m
            else np.zeros(sh, dtype=st_dt)
            for k, sh in self.shapes.items()
        }
        self.opt_v = {
            k: np.array(opt_v[k], dtype=st_dt, copy=True)
            if k in opt_v
            else np.zeros(sh, dtype=st_dt)
            for k, sh in self.shapes.items()
        }
        self.cur_step = int(cur_step)
        self.seed = int(seed)
        self.chunk_idx = 0

    def snapshot_state(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], int]:
        return (
            {k: v.copy() for k, v in self.params.items()},
            {k: v.copy() for k, v in self.opt_m.items()},
            {k: v.copy() for k, v in self.opt_v.items()},
            int(self.cur_step),
        )

    def restore_state(
        self,
        snap: tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], int],
    ) -> None:
        p, m, v, st = snap
        st_dt = self.state_dtype
        self.params = {k: np.array(arr, dtype=st_dt, copy=True) for k, arr in p.items()}
        self.opt_m = {k: np.array(arr, dtype=st_dt, copy=True) for k, arr in m.items()}
        self.opt_v = {k: np.array(arr, dtype=st_dt, copy=True) for k, arr in v.items()}
        self.cur_step = int(st)

    def run_grpo_chunk(
        self,
        batch: GrpoBatch,
        *,
        steps: int,
        lr: float,
        minibatch_size: int | None = None,
    ) -> dict[str, float]:
        batch.validate(expected_L=self.spec.L, vocab_size=self.vocab_size)
        steps = max(1, int(steps))
        eff_b = max(1, min(batch.num_rows, int(minibatch_size or self.spec.batch)))
        measure_rows = min(batch.num_rows, max(eff_b, len(self.X_val)))
        via_clause = f"adam({float(lr):.8g}, {steps}) batch {eff_b} measure {measure_rows}"
        eff_opt_step = min(self.cur_step, 36_000)
        chunk_seed = (self.seed * 100_003) + self.chunk_idx + (self.cur_step % 997)
        self.chunk_idx += 1

        payload = build_sel2metal_data(
            model="grpo",
            spec=self.spec,
            vocab_size=self.vocab_size,
            Xte=self.X_val,
            Yte=self.Y_val,
            clen=self.clen,
            params=self.params,
            opt_m=self.opt_m,
            opt_v=self.opt_v,
            opt_step=eff_opt_step,
            Xtr=batch.Xtr,
            Ytr=batch.Ytr,
            OldNLL=batch.OldNLL,
            RefNLL=batch.RefNLL,
            Adv=batch.Adv,
            RlMask=batch.RlMask,
            SftMask=batch.SftMask,
            grpo_eps=self.cfg.eps,
            grpo_beta=self.cfg.beta,
            grpo_alpha_sft=self.cfg.alpha_sft,
            eval_windows=len(self.X_val),
        )
        first_pname = next(iter(self.shapes))
        st_dt = self.state_dtype

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_npz = td_p / "grpo_in.npz"
            out_npz = td_p / "grpo_out.npz"
            np.savez(in_npz, **payload)
            proc = subprocess.run(
                [
                    str(self.exe),
                    "run",
                    str(self.sel_path),
                    "fit",
                    "grpo_obj",
                    "tail_loss",
                    "--data",
                    str(in_npz),
                    "--via",
                    f"fit via {via_clause}",
                    "--seed",
                    str(chunk_seed),
                    "--backend",
                    self.s2m_backend,
                    "--out",
                    str(out_npz),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"sel2metal GRPO chunk failed (exit {proc.returncode}):\n"
                    f"{(proc.stderr or proc.stdout).strip()}"
                )
            with np.load(out_npz, allow_pickle=False) as z:
                self.params = {
                    pname: np.asarray(z[f"fit.{pname}"], dtype=st_dt).reshape(pshape)
                    for pname, pshape in self.shapes.items()
                }
                if f"fit.opt_m.{first_pname}" in z.files:
                    self.opt_m = {
                        pname: np.asarray(z[f"fit.opt_m.{pname}"], dtype=st_dt).reshape(pshape)
                        for pname, pshape in self.shapes.items()
                    }
                    self.opt_v = {
                        pname: np.asarray(z[f"fit.opt_v.{pname}"], dtype=st_dt).reshape(pshape)
                        for pname, pshape in self.shapes.items()
                    }
                grpo_obj = float(np.asarray(z["grpo_obj"]).reshape(-1)[0])
                val_tail = float(np.asarray(z["tail_loss"]).reshape(-1)[0])

        self.cur_step += steps
        return {"grpo_obj": grpo_obj, "val_tail_nats_per_char": val_tail}


class _TorchGrpoRunner:
    """PyTorch (CUDA / MPS / CPU) stateful Adam runner for `models/grpo.sel`."""

    def __init__(
        self,
        *,
        spec: RungSpec,
        vocab_size: int,
        clen: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        params: dict[str, np.ndarray],
        opt_m: dict[str, np.ndarray] | None = None,
        opt_v: dict[str, np.ndarray] | None = None,
        cur_step: int = 0,
        cfg: GRPOConfig = GRPOConfig(),
        seed: int = 0,
        device_hint: str | None = None,
    ) -> None:
        import torch
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.spec = spec
        self.vocab_size = int(vocab_size)
        self.clen = np.asarray(clen, dtype=np.float64)
        self.X_val_np = np.asarray(X_val, dtype=np.int64)
        self.Y_val_np = np.asarray(Y_val, dtype=np.int64)
        self.cfg = cfg
        self.cur_step = int(cur_step)
        self.seed = int(seed)

        if device_hint == "cpu":
            dev_str = "cpu"
        else:
            dev_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(dev_str)
        self.t_params: dict[str, torch.Tensor] = {
            k: torch.tensor(np.asarray(v, dtype=np.float32), device=self.device, requires_grad=True)
            for k, v in params.items()
        }
        self.opt = torch.optim.AdamW(
            [
                {
                    "params": [t for t in self.t_params.values() if t.ndim >= 2],
                    "weight_decay": float(spec.weight_decay),
                },
                {
                    "params": [t for t in self.t_params.values() if t.ndim < 2],
                    "weight_decay": 0.0,
                },
            ],
            lr=float(spec.lr),
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        if opt_m and opt_v and cur_step > 0:
            for k, t in self.t_params.items():
                if k in opt_m and k in opt_v:
                    self.opt.state[t] = {
                        "step": torch.tensor(float(cur_step)),
                        "exp_avg": torch.tensor(np.asarray(opt_m[k], dtype=np.float32), device=self.device),
                        "exp_avg_sq": torch.tensor(np.asarray(opt_v[k], dtype=np.float32), device=self.device),
                    }

        L = spec.L
        slopes = 2.0 ** (-8.0 * (np.arange(spec.NH, dtype=np.float32) + 1.0) / float(spec.NH))
        pos = np.arange(L, dtype=np.float32)
        dist = np.maximum(pos[:, None] - pos[None, :], 0.0)
        future = np.triu(np.ones((L, L), dtype=np.float32), 1)
        bias_np = -slopes[:, None, None] * dist[None, :, :] - 1e9 * future[None, :, :]
        self.attn_bias = torch.tensor(bias_np[None, :, :, :], device=self.device)
        self.inv_sqrt_dk = 1.0 / math.sqrt(float(spec.DK))

    def _forward(self, X_t):
        torch = self.torch
        F = self.F
        p = self.t_params
        h = F.embedding(X_t, p["embed0.Em"])
        for b in range(self.spec.NL):
            n1 = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-5)
            q = torch.einsum("hkd,bid->bhik", p[f"attn{b}.Wq"], n1)
            k = torch.einsum("hkd,bjd->bhjk", p[f"attn{b}.Wk"], n1)
            v = torch.einsum("hkd,bjd->bhjk", p[f"attn{b}.Wv"], n1)
            scores = (torch.einsum("bhik,bhjk->bhij", q, k).float() * self.inv_sqrt_dk) + self.attn_bias
            probs = torch.softmax(scores, dim=-1).to(v.dtype)
            att = torch.einsum("bhij,bhjk->bhik", probs, v)
            h = h + torch.einsum("hdk,bhik->bid", p[f"attn{b}.Wo"], att)

            n2 = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-5)
            ug = F.linear(n2, p[f"ffn{b}.Wg"], p[f"ffn{b}.bg"])
            uu = F.linear(n2, p[f"ffn{b}.Wu"], p[f"ffn{b}.bu"])
            act = F.silu(ug) * uu
            h = h + F.linear(act, p[f"ffn{b}.W2"], p[f"ffn{b}.b2"])
        nf = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-5)
        return F.linear(nf, p["out0.Wo"]).float()

    def _batch_loss(self, xt, yt, onll_t, rnll_t, adv_t, m_rl_t, m_sft_t):
        torch = self.torch
        F = self.F
        logits = self._forward(xt)
        B, L, V = logits.shape
        nll = F.cross_entropy(logits.reshape(B * L, V), yt.reshape(B * L), reduction="none").reshape(B, L)
        c = float(self.cfg.log_ratio_clip)
        r = torch.exp(torch.clamp(onll_t - nll, -c, c))
        rc = torch.clamp(r, 1.0 - float(self.cfg.eps), 1.0 + float(self.cfg.eps))
        surr = torch.maximum(-r * adv_t, -rc * adv_t)
        delta_kl = nll - rnll_t
        kl = torch.exp(torch.clamp(delta_kl, -c, c)) - delta_kl - 1.0
        tok_rl = surr + float(self.cfg.beta) * kl
        row = torch.sum(m_rl_t * tok_rl + float(self.cfg.alpha_sft) * m_sft_t * nll, dim=-1) / float(L)
        return torch.mean(row)

    def snapshot_state(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], int]:
        return (
            {k: v.copy() for k, v in self.params.items()},
            {k: v.copy() for k, v in self.opt_m.items()},
            {k: v.copy() for k, v in self.opt_v.items()},
            int(self.cur_step),
        )

    def restore_state(
        self,
        snap: tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], int],
    ) -> None:
        torch = self.torch
        p, m, v, st = snap
        with torch.no_grad():
            for k, t in self.t_params.items():
                t.copy_(torch.tensor(np.asarray(p[k], dtype=np.float32), device=self.device))
                if k in m and k in v:
                    self.opt.state[t] = {
                        "step": torch.tensor(float(st)),
                        "exp_avg": torch.tensor(np.asarray(m[k], dtype=np.float32), device=self.device),
                        "exp_avg_sq": torch.tensor(np.asarray(v[k], dtype=np.float32), device=self.device),
                    }
                else:
                    self.opt.state.pop(t, None)
        self.cur_step = int(st)

    def run_grpo_chunk(
        self,
        batch: GrpoBatch,
        *,
        steps: int,
        lr: float,
        minibatch_size: int | None = None,
    ) -> dict[str, float]:
        torch = self.torch
        batch.validate(expected_L=self.spec.L, vocab_size=self.vocab_size)
        for pg in self.opt.param_groups:
            pg["lr"] = float(lr)

        n_rows = batch.num_rows
        eff_b = max(1, min(n_rows, int(minibatch_size or self.spec.batch)))
        X_all = torch.tensor(np.asarray(batch.Xtr, dtype=np.int64), dtype=torch.long, device=self.device)
        Y_all = torch.tensor(np.asarray(batch.Ytr, dtype=np.int64), dtype=torch.long, device=self.device)
        O_all = torch.tensor(np.asarray(batch.OldNLL, dtype=np.float32), device=self.device)
        R_all = torch.tensor(np.asarray(batch.RefNLL, dtype=np.float32), device=self.device)
        A_all = torch.tensor(np.asarray(batch.Adv, dtype=np.float32), device=self.device)
        Mrl_all = torch.tensor(np.asarray(batch.RlMask, dtype=np.float32), device=self.device)
        Msft_all = torch.tensor(np.asarray(batch.SftMask, dtype=np.float32), device=self.device)

        rng = np.random.default_rng((self.seed * 1_000_003) + self.cur_step)
        for _ in range(max(1, int(steps))):
            self.cur_step += 1
            if eff_b >= n_rows:
                idx = np.arange(n_rows)
            else:
                idx = rng.choice(n_rows, size=eff_b, replace=False)
            idx_t = torch.tensor(idx, dtype=torch.long, device=self.device)
            self.opt.zero_grad(set_to_none=True)
            loss = self._batch_loss(
                X_all[idx_t],
                Y_all[idx_t],
                O_all[idx_t],
                R_all[idx_t],
                A_all[idx_t],
                Mrl_all[idx_t],
                Msft_all[idx_t],
            )
            loss.backward()
            if self.spec.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(list(self.t_params.values()), float(self.spec.grad_clip))
            self.opt.step()

        with torch.no_grad():
            full_obj = float(
                self._batch_loss(X_all, Y_all, O_all, R_all, A_all, Mrl_all, Msft_all).detach().cpu().item()
            )
        cur_p = self.params
        val_tail = eval_r2_08_loss_numpy(
            cur_p,
            self.X_val_np,
            self.Y_val_np,
            token_char_lengths=self.clen,
            start_pos=self.spec.L2,
            dtype=np.float32,
        )
        return {"grpo_obj": full_obj, "val_tail_nats_per_char": val_tail}

    @property
    def params(self) -> dict[str, np.ndarray]:
        return {k: t.detach().cpu().numpy().astype(np.float32) for k, t in self.t_params.items()}

    @property
    def opt_m(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, t in self.t_params.items():
            st = self.opt.state.get(t, {})
            if "exp_avg" in st:
                out[k] = st["exp_avg"].detach().cpu().numpy().astype(np.float32)
        return out

    @property
    def opt_v(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, t in self.t_params.items():
            st = self.opt.state.get(t, {})
            if "exp_avg_sq" in st:
                out[k] = st["exp_avg_sq"].detach().cpu().numpy().astype(np.float32)
        return out


class _JaxGrpoRunner:
    """Compiled `jax.jit` stateful Adam runner for `models/grpo.sel`."""

    def __init__(
        self,
        *,
        spec: RungSpec,
        vocab_size: int,
        clen: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        params: dict[str, np.ndarray],
        opt_m: dict[str, np.ndarray] | None = None,
        opt_v: dict[str, np.ndarray] | None = None,
        cur_step: int = 0,
        cfg: GRPOConfig = GRPOConfig(),
        seed: int = 0,
    ) -> None:
        import jax
        import jax.numpy as jnp

        self.jax = jax
        self.jnp = jnp
        self.spec = spec
        self.vocab_size = int(vocab_size)
        self.clen = np.asarray(clen, dtype=np.float64)
        self.X_val = np.asarray(X_val, dtype=np.int32)
        self.Y_val = np.asarray(Y_val, dtype=np.int32)
        self.cfg = cfg
        self.cur_step = int(cur_step)
        self.seed = int(seed)

        opt_m = opt_m or {}
        opt_v = opt_v or {}
        self.j_params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()}
        self.j_m = {
            k: jnp.asarray(opt_m[k], dtype=jnp.float32) if k in opt_m else jnp.zeros_like(v)
            for k, v in self.j_params.items()
        }
        self.j_v = {
            k: jnp.asarray(opt_v[k], dtype=jnp.float32) if k in opt_v else jnp.zeros_like(v)
            for k, v in self.j_params.items()
        }

        L = spec.L
        slopes = 2.0 ** (-8.0 * (np.arange(spec.NH, dtype=np.float32) + 1.0) / float(spec.NH))
        pos = np.arange(L, dtype=np.float32)
        dist = np.maximum(pos[:, None] - pos[None, :], 0.0)
        future = np.triu(np.ones((L, L), dtype=np.float32), 1)
        attn_bias = jnp.asarray((-slopes[:, None, None] * dist[None, :, :] - 1e9 * future[None, :, :])[None, ...])
        inv_sqrt_dk = 1.0 / math.sqrt(float(spec.DK))
        decay_mask = {k: (np.ndim(v) >= 2) for k, v in params.items()}
        c_lim = float(cfg.log_ratio_clip)
        eps_f = float(cfg.eps)
        beta_f = float(cfg.beta)
        alpha_f = float(cfg.alpha_sft)

        def fwd(p, X):
            h = p["embed0.Em"][X]
            for b in range(spec.NL):
                n1 = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-5)
                q = jnp.einsum("hkd,bid->bhik", p[f"attn{b}.Wq"], n1)
                k = jnp.einsum("hkd,bjd->bhjk", p[f"attn{b}.Wk"], n1)
                v = jnp.einsum("hkd,bjd->bhjk", p[f"attn{b}.Wv"], n1)
                scores = jnp.einsum("bhik,bhjk->bhij", q, k) * inv_sqrt_dk + attn_bias
                probs = jax.nn.softmax(scores, axis=-1)
                att = jnp.einsum("bhij,bhjk->bhik", probs, v)
                h = h + jnp.einsum("hdk,bhik->bid", p[f"attn{b}.Wo"], att)

                n2 = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-5)
                ug = jnp.einsum("ud,bid->biu", p[f"ffn{b}.Wg"], n2) + p[f"ffn{b}.bg"]
                uu = jnp.einsum("ud,bid->biu", p[f"ffn{b}.Wu"], n2) + p[f"ffn{b}.bu"]
                act = jax.nn.silu(ug) * uu
                h = h + jnp.einsum("du,biu->bid", p[f"ffn{b}.W2"], act) + p[f"ffn{b}.b2"]
            nf = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-5)
            return jnp.einsum("vd,bid->biv", p["out0.Wo"], nf)

        def obj_fn(p, X, Y, O, R, A, Mrl, Msft):
            logits = fwd(p, X)
            logp = jax.nn.log_softmax(logits, axis=-1)
            nll = -jnp.take_along_axis(logp, Y[:, :, None], axis=-1)[..., 0]
            r = jnp.exp(jnp.clip(O - nll, -c_lim, c_lim))
            rc = jnp.clip(r, 1.0 - eps_f, 1.0 + eps_f)
            surr = jnp.maximum(-r * A, -rc * A)
            dkl = nll - R
            kl = jnp.exp(jnp.clip(dkl, -c_lim, c_lim)) - dkl - 1.0
            tok_rl = surr + beta_f * kl
            rows = jnp.sum(Mrl * tok_rl + alpha_f * Msft * nll, axis=-1) / float(L)
            return jnp.mean(rows)

        vg = jax.value_and_grad(obj_fn)

        @jax.jit
        def step_fn(p, m, v, X, Y, O, R, A, Mrl, Msft, step_f, lr_f):
            lv, grads = vg(p, X, Y, O, R, A, Mrl, Msft)
            sq = sum(jnp.sum(g * g) for g in grads.values())
            gnorm = jnp.sqrt(sq)
            scale = jnp.where(spec.grad_clip > 0, jnp.minimum(1.0, spec.grad_clip / (gnorm + 1e-12)), 1.0)
            bc1 = 1.0 - (0.9 ** step_f)
            bc2 = 1.0 - (0.999 ** step_f)
            np_d, nm_d, nv_d = {}, {}, {}
            for k in p:
                g = grads[k] * scale
                mk = 0.9 * m[k] + 0.1 * g
                vk = 0.999 * v[k] + 0.001 * (g * g)
                nm_d[k] = mk
                nv_d[k] = vk
                upd = (mk / bc1) / (jnp.sqrt(vk / bc2) + 1e-8)
                pk = p[k] * (1.0 - lr_f * spec.weight_decay) if (spec.weight_decay > 0 and decay_mask[k]) else p[k]
                np_d[k] = pk - lr_f * upd
            return np_d, nm_d, nv_d, lv

        self._step_fn = step_fn
        self._obj_fn = jax.jit(obj_fn)

    def snapshot_state(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], int]:
        return (
            {k: v.copy() for k, v in self.params.items()},
            {k: v.copy() for k, v in self.opt_m.items()},
            {k: v.copy() for k, v in self.opt_v.items()},
            int(self.cur_step),
        )

    def restore_state(
        self,
        snap: tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], int],
    ) -> None:
        jnp = self.jnp
        p, m, v, st = snap
        self.j_params = {k: jnp.asarray(arr, dtype=jnp.float32) for k, arr in p.items()}
        self.j_m = {k: jnp.asarray(arr, dtype=jnp.float32) for k, arr in m.items()}
        self.j_v = {k: jnp.asarray(arr, dtype=jnp.float32) for k, arr in v.items()}
        self.cur_step = int(st)

    def run_grpo_chunk(
        self,
        batch: GrpoBatch,
        *,
        steps: int,
        lr: float,
        minibatch_size: int | None = None,
    ) -> dict[str, float]:
        jnp = self.jnp
        batch.validate(expected_L=self.spec.L, vocab_size=self.vocab_size)
        n_rows = batch.num_rows
        eff_b = max(1, min(n_rows, int(minibatch_size or self.spec.batch)))
        lr_j = jnp.asarray(float(lr), dtype=jnp.float32)
        X_a = np.asarray(batch.Xtr, dtype=np.int32)
        Y_a = np.asarray(batch.Ytr, dtype=np.int32)
        O_a = np.asarray(batch.OldNLL, dtype=np.float32)
        R_a = np.asarray(batch.RefNLL, dtype=np.float32)
        A_a = np.asarray(batch.Adv, dtype=np.float32)
        Mrl_a = np.asarray(batch.RlMask, dtype=np.float32)
        Msft_a = np.asarray(batch.SftMask, dtype=np.float32)

        rng = np.random.default_rng((self.seed * 1_000_003) + self.cur_step)
        for _ in range(max(1, int(steps))):
            self.cur_step += 1
            idx = np.arange(n_rows) if eff_b >= n_rows else rng.choice(n_rows, size=eff_b, replace=False)
            self.j_params, self.j_m, self.j_v, _ = self._step_fn(
                self.j_params,
                self.j_m,
                self.j_v,
                X_a[idx],
                Y_a[idx],
                O_a[idx],
                R_a[idx],
                A_a[idx],
                Mrl_a[idx],
                Msft_a[idx],
                jnp.asarray(float(self.cur_step), dtype=jnp.float32),
                lr_j,
            )

        full_obj = float(self._obj_fn(self.j_params, X_a, Y_a, O_a, R_a, A_a, Mrl_a, Msft_a))
        cur_p = self.params
        val_tail = eval_r2_08_loss_numpy(
            cur_p,
            self.X_val,
            self.Y_val,
            token_char_lengths=self.clen,
            start_pos=self.spec.L2,
            dtype=np.float32,
        )
        return {"grpo_obj": full_obj, "val_tail_nats_per_char": val_tail}

    @property
    def params(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=np.float32) for k, v in self.j_params.items()}

    @property
    def opt_m(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=np.float32) for k, v in self.j_m.items()}

    @property
    def opt_v(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=np.float32) for k, v in self.j_v.items()}


def make_grpo_runner(
    *,
    spec: RungSpec,
    vocab_size: int,
    clen: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    params: dict[str, np.ndarray],
    opt_m: dict[str, np.ndarray] | None = None,
    opt_v: dict[str, np.ndarray] | None = None,
    cur_step: int = 0,
    cfg: GRPOConfig = GRPOConfig(),
    backend: str = "auto",
    sel2metal_bin: str | None = None,
    seed: int = 0,
):
    """Instantiate the best available stateful GRPO runner + human-readable banner."""
    kind, detail = detect_best_backend(backend, sel2metal_bin)
    if kind == "sel2metal":
        exe = find_sel2metal(sel2metal_bin)
        info = sel2metal_info(exe)
        runner = _Sel2MetalGrpoRunner(
            exe=exe,
            s2m_backend=detail,
            spec=spec,
            vocab_size=vocab_size,
            clen=clen,
            X_val=X_val,
            Y_val=Y_val,
            params=params,
            opt_m=opt_m,
            opt_v=opt_v,
            cur_step=cur_step,
            cfg=cfg,
            seed=seed,
        )
        return runner, f"{detail} ({info['gpu']})"
    if kind == "torch":
        runner = _TorchGrpoRunner(
            spec=spec,
            vocab_size=vocab_size,
            clen=clen,
            X_val=X_val,
            Y_val=Y_val,
            params=params,
            opt_m=opt_m,
            opt_v=opt_v,
            cur_step=cur_step,
            cfg=cfg,
            seed=seed,
            device_hint="cpu" if detail == "cpu" else None,
        )
        return runner, f"torch ({detail})"
    if kind == "jax":
        runner = _JaxGrpoRunner(
            spec=spec,
            vocab_size=vocab_size,
            clen=clen,
            X_val=X_val,
            Y_val=Y_val,
            params=params,
            opt_m=opt_m,
            opt_v=opt_v,
            cur_step=cur_step,
            cfg=cfg,
            seed=seed,
        )
        return runner, f"jax ({detail})"
    raise RuntimeError(
        "GRPO backward updates require sel2metal, PyTorch, or JAX; none were available."
    )


# ------------------------------------------------------------------ Dual-Group Predictive-Sentiment Advantage Engine (PR 2)


def char_weighted_bpe_f1(
    pred_ids: np.ndarray | list[int],
    actual_ids: np.ndarray | list[int],
    clen: np.ndarray,
    *,
    lcs_weight: float = 0.30,
) -> float:
    """Character-weighted BPE token F1 score in `[0.0, 1.0]` using `Clen[token_id]`.

    Blends multiset character-weighted BPE overlap (`1 - lcs_weight`) with
    order-sensitive longest-common-subsequence character F1 (`lcs_weight`),
    preserving `bigbabytalk`'s character-length invariance across BPE vocab sizes.
    """
    p = np.asarray(pred_ids, dtype=np.int64).ravel()
    a = np.asarray(actual_ids, dtype=np.int64).ravel()
    if p.size == 0 and a.size == 0:
        return 1.0
    if p.size == 0 or a.size == 0:
        return 0.0

    cl = np.asarray(clen, dtype=np.float64)
    p_chars = float(np.sum(cl[p]))
    a_chars = float(np.sum(cl[a]))
    denom = p_chars + a_chars
    if denom <= 0.0:
        return 0.0

    # 1. Multiset character-weighted token F1
    p_counts: dict[int, int] = {}
    for tid in p.tolist():
        p_counts[tid] = p_counts.get(tid, 0) + 1
    a_counts: dict[int, int] = {}
    for tid in a.tolist():
        a_counts[tid] = a_counts.get(tid, 0) + 1

    inter_chars = 0.0
    for tid, pc in p_counts.items():
        ac = a_counts.get(tid, 0)
        if ac > 0:
            inter_chars += float(min(pc, ac)) * float(cl[tid])
    multiset_f1 = (2.0 * inter_chars) / denom

    w_lcs = float(np.clip(lcs_weight, 0.0, 1.0))
    if w_lcs <= 0.0:
        return float(np.clip(multiset_f1, 0.0, 1.0))

    # 2. Order-sensitive character-weighted token LCS F1 (capped at 128 tokens for O(1) REPL latency)
    p_cap = p[:128]
    a_cap = a[:128]
    dp = np.zeros((a_cap.size + 1,), dtype=np.float64)
    for pid in p_cap.tolist():
        w_tok = float(cl[pid])
        prev_diag = 0.0
        for j, aid in enumerate(a_cap.tolist(), start=1):
            tmp = dp[j]
            if pid == aid:
                cand = prev_diag + w_tok
                if cand > dp[j]:
                    dp[j] = cand
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev_diag = tmp
    cap_denom = float(np.sum(cl[p_cap]) + np.sum(cl[a_cap]))
    lcs_f1 = (2.0 * float(dp[-1])) / max(1e-12, cap_denom)
    return float(np.clip((1.0 - w_lcs) * multiset_f1 + w_lcs * lcs_f1, 0.0, 1.0))


def _group_zscore(values: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.zeros_like(arr)
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd <= float(eps):
        return np.zeros_like(arr)
    return (arr - mu) / (sd + float(eps))


def compute_user_prediction_advantages(
    predicted_user_ids_group: list[np.ndarray | list[int]],
    predicted_sentiments: np.ndarray | list[float],
    actual_user_ids: np.ndarray | list[int],
    actual_sentiment: float,
    clen: np.ndarray,
    *,
    sentiment_cal_weight: float = 0.35,
    neutral_floor: float = 0.25,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Group A (`\\nUser:` token-prediction) rewards and group-normalized advantages.

    Unsigned world-model calibration: scaled by `neutral_floor + (1 - neutral_floor) * |s|`
    so the model sharpens its Theory-of-Mind prediction on *both* positive and frustrated
    user turns without inverting prediction accuracy when `s < 0`.
    """
    G = len(predicted_user_ids_group)
    if G == 0:
        raise ValueError("predicted_user_ids_group must be non-empty")
    pred_s = np.asarray(predicted_sentiments, dtype=np.float64)
    if pred_s.shape != (G,):
        raise ValueError(f"predicted_sentiments shape {pred_s.shape} != ({G},)")

    s_act = float(np.clip(actual_sentiment, -1.0, 1.0))
    lam = float(max(0.0, sentiment_cal_weight))
    rewards = np.zeros((G,), dtype=np.float64)
    for g, p_ids in enumerate(predicted_user_ids_group):
        f1 = char_weighted_bpe_f1(p_ids, actual_user_ids, clen)
        cal = 1.0 - 0.5 * abs(float(np.clip(pred_s[g], -1.0, 1.0)) - s_act)
        rewards[g] = f1 + lam * cal

    z = _group_zscore(rewards, eps=eps)
    alpha0 = float(np.clip(neutral_floor, 0.0, 1.0))
    salience = alpha0 + (1.0 - alpha0) * abs(s_act)
    return salience * z, rewards


def score_counterfactual_user_loglik_numpy(
    params: dict[str, np.ndarray],
    prompt_ids: np.ndarray | list[int],
    candidate_reply_ids_group: list[np.ndarray | list[int]],
    user_turn_bridge_ids: np.ndarray | list[int],
    actual_user_ids: np.ndarray | list[int],
    clen: np.ndarray,
    *,
    context_limit: int,
    dtype=np.float32,
) -> np.ndarray:
    """Evaluate conditional character log-likelihood `ell_user^(g)` (`-nats/char <= 0`)
    of the actual user tokens `u_{t+1}` conditioned on each candidate reply `a_t^(g)`.
    """
    G = len(candidate_reply_ids_group)
    if G == 0:
        raise ValueError("candidate_reply_ids_group must be non-empty")
    u_ids = np.asarray(actual_user_ids, dtype=np.int64).ravel()
    if u_ids.size == 0:
        return np.zeros((G,), dtype=np.float64)

    p_ids = np.asarray(prompt_ids, dtype=np.int64).ravel()
    b_ids = np.asarray(user_turn_bridge_ids, dtype=np.int64).ravel()
    L = int(context_limit)
    if L < 4:
        raise ValueError(f"context_limit must be >= 4, got {L}")

    # Cap user evaluation tail so at least half the context remains for `[prompt, a_t^(g), \nUser:]`
    u_eval = u_ids[: max(1, min(int(u_ids.size), L // 2))]
    cl = np.asarray(clen, dtype=np.float64)
    u_chars = max(1.0, float(np.sum(cl[u_eval])))

    X_mat = np.zeros((G, L), dtype=np.int32)
    Y_mat = np.zeros((G, L), dtype=np.int32)
    U_mask = np.zeros((G, L), dtype=np.float64)

    for g, cand in enumerate(candidate_reply_ids_group):
        c_ids = np.asarray(cand, dtype=np.int64).ravel()
        full = np.concatenate([p_ids, c_ids, b_ids, u_eval])
        # We need `[x_0..x_{T-2}] -> [x_1..x_{T-1}]` covering all `len(u_eval)` user transitions
        if full.size < 2:
            continue
        if full.size > L + 1:
            full = full[-(L + 1) :]
        t_len = int(full.size) - 1
        u_count = min(int(u_eval.size), t_len)
        X_mat[g, :t_len] = full[:-1]
        Y_mat[g, :t_len] = full[1:]
        U_mask[g, t_len - u_count : t_len] = 1.0

    nll = token_nll_r2_08_numpy(params, X_mat, Y_mat, dtype=dtype).astype(np.float64)
    user_nats = np.sum(nll * U_mask, axis=-1)
    return -(user_nats / u_chars)


def compute_policy_action_advantages(
    user_cond_logliks: np.ndarray | list[float],
    chosen_index: int,
    actual_sentiment: float,
    *,
    deadzone: float = 0.15,
    direct_credit_weight: float = 0.35,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute Group B (`Baby:` reply) sentiment-signed group advantages.

    Crucial ordering invariant:
      1. Structural counterfactual likelihood `ell_user^(g)` and centered direct
         action indicator `I[g == g*] - 1/G` are normalized across the group *first*.
      2. Deadzoned sentiment `g(s)` (`0` when `|s| < deadzone`, else `s`) multiplies
         *outside* the z-score so neutral turns never amplify small noise to unit variance,
         and negative sentiment (`s < 0`) cleanly inverts advantage away from replies
         that predictably triggered user frustration.
    """
    ell = np.asarray(user_cond_logliks, dtype=np.float64).ravel()
    G = int(ell.size)
    if G == 0:
        raise ValueError("user_cond_logliks must be non-empty")
    if not (0 <= int(chosen_index) < G):
        raise ValueError(f"chosen_index {chosen_index} out of bounds [0, {G})")

    s = float(np.clip(actual_sentiment, -1.0, 1.0))
    if abs(s) < float(max(0.0, deadzone)) or G == 1:
        return np.zeros((G,), dtype=np.float64)

    gamma = float(np.clip(direct_credit_weight, 0.0, 1.0))
    z_ell = _group_zscore(ell, eps=eps)
    direct = np.full((G,), -1.0 / float(G), dtype=np.float64)
    direct[int(chosen_index)] += 1.0

    structural = gamma * direct + (1.0 - gamma) * z_ell
    # Re-center to exact machine-zero sum across the G candidates
    structural = structural - float(np.mean(structural))
    return s * structural


def pack_span_grpo_window(
    prefix_ids: np.ndarray | list[int],
    span_ids: np.ndarray | list[int],
    params_old: dict[str, np.ndarray],
    params_ref: dict[str, np.ndarray],
    advantage: float,
    *,
    seq_len: int,
    pad_token_id: int = 0,
    dtype=np.float32,
) -> dict[str, np.ndarray] | None:
    """Pack `(prefix_ids, target_span_ids)` into a single length-`L` GRPO window row.

    Guarantees `RlMask[i] == 1.0` strictly at positions `i` whose target `Y[i]` belongs
    to `span_ids`, and `0.0` on all historical prompt-prefix and right-padding slots.
    Returns `None` if `span_ids` is empty or `prefix_ids` is empty.
    """
    pref = np.asarray(prefix_ids, dtype=np.int64).ravel()
    span = np.asarray(span_ids, dtype=np.int64).ravel()
    L = int(seq_len)
    if pref.size == 0 or span.size == 0 or L < 2:
        return None

    # Reserve room for target span (trimming oldest prompt history if needed)
    if span.size > L:
        span = span[:L]
    keep_pref = max(1, (L + 1) - int(span.size))
    if pref.size > keep_pref:
        pref = pref[-keep_pref:]

    full = np.concatenate([pref, span])
    t_len = int(full.size) - 1
    span_count = int(span.size)
    span_start = t_len - span_count

    x = np.full((L,), int(pad_token_id), dtype=np.int32)
    y = np.full((L,), int(pad_token_id), dtype=np.int32)
    rl_mask = np.zeros((L,), dtype=np.float64)
    sft_mask = np.zeros((L,), dtype=np.float64)
    adv_vec = np.zeros((L,), dtype=np.float64)

    x[:t_len] = full[:-1]
    y[:t_len] = full[1:]
    rl_mask[span_start:t_len] = 1.0
    adv_vec[span_start:t_len] = float(advantage)

    old_nll = token_nll_r2_08_numpy(params_old, x, y, dtype=dtype).astype(np.float64)
    ref_nll = token_nll_r2_08_numpy(params_ref, x, y, dtype=dtype).astype(np.float64)
    return {
        "X": x,
        "Y": y,
        "OldNLL": old_nll,
        "RefNLL": ref_nll,
        "Adv": adv_vec,
        "RlMask": rl_mask,
        "SftMask": sft_mask,
    }

