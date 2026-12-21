#!/usr/bin/env python3
"""Fast Apple Silicon Metal (`sel2metal`) convergence & learning-rate experiment suite
for `bigbabytalk`.

Why this script drives `sel2metal` directly in single unchunked runs:
  `bigbabytalk train --backend sel2metal-f32` splits runs into `eval_every` (100-step)
  subprocesses, which resets Adam's (m, v) moments and cosine-decays LR to 0 at every
  chunk boundary. Running each experiment as a single contiguous `sel2metal run`
  keeps tensors on the Metal GPU, compiles MSL once per variant, and preserves true
  Adam momentum and LR schedule dynamics across the full trajectory.

All variants are scored on the exact same held-out universal character yardstick:
  - `held_loss` (`nats/char`, full window)
  - `tail_loss` (`nats/char`, strided tail i in L/2..L-1) and `tail_bpc` (`bits/char`)
  - Optional independent float64 NumPy parity check (`--verify-numpy`)

Usage examples:
  python3 experiments/sweep_sel2metal.py --list
  python3 experiments/sweep_sel2metal.py --suite quick
  python3 experiments/sweep_sel2metal.py --suite all
  python3 experiments/sweep_sel2metal.py --only 01_baseline_lr3e3,03_lr6e3,08_depth_scaled_init,09_relu2_primer,10_silu_ffn,12_combined_qknorm_silu
  python3 experiments/sweep_sel2metal.py --rung A0 --shards artifacts/ts_bpe --steps 2000 --suite quick
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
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


# ------------------------------------------------------------------ Declarative .sel model variants

def render_sel_variant(model: str, arch: str) -> str:
    """Return a 1-page Selection Calculus transformer program for `model` ('bpe' or 'char')
    and architecture variant `arch`:
      - 'baseline'     : exact `models/{bpe,char}.sel` (Pre-LN + ReLU)
      - 'relu2'        : Primer Squared-ReLU FFN (`relu(u)^2`, zero extra parameters)
      - 'silu'         : Smooth SiLU / Swish FFN (`u * sigmoid(u)`, zero extra parameters)
      - 'qknorm'       : QK-Norm causal attention with learnable per-head scale `g[nh]` + ReLU
      - 'qknorm_silu'  : QK-Norm causal attention + SiLU FFN
      - 'qknorm_relu2' : QK-Norm causal attention + Squared-ReLU FFN
    """
    if arch == "baseline":
        return (REPO_ROOT / "models" / f"{model}.sel").read_text(encoding="utf-8")

    use_qknorm = arch in ("qknorm", "qknorm_silu", "qknorm_relu2")
    if arch in ("relu2", "qknorm_relu2"):
        ffn_block = (
            "ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = "
            "map(\\x. x + W2 (relu(W1 norm(x) + b1) ^ 2) + b2)"
        )
    elif arch in ("silu", "qknorm_silu"):
        ffn_block = (
            "silu(u) = u * sigmoid(u)\n"
            "ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = "
            "map(\\x. x + W2 silu(W1 norm(x) + b1) + b2)"
        )
    elif arch == "qknorm":
        ffn_block = (
            "ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = "
            "map(\\x. x + W2 relu(W1 norm(x) + b1) + b2)"
        )
    else:
        raise ValueError(f"Unknown architecture variant: {arch!r}")

    if use_qknorm:
        attn_block = (
            "attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk], g[nh] = \\xs. y\n"
            "  where q[h, i] = norm(Wq[h] norm(xs[i])),\n"
            "        k[h, j] = norm(Wk[h] norm(xs[j])),\n"
            "        v[h, j] = Wv[h] norm(xs[j]),\n"
            "        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - g[h] * (q[h, i] . k[h, j]))] v[h, j]"
        )
    else:
        attn_block = (
            "attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \\xs. y\n"
            "  where q[h, i] = Wq[h] norm(xs[i]),\n"
            "        k[h, j] = Wk[h] norm(xs[j]),\n"
            "        v[h, j] = Wv[h] norm(xs[j]),\n"
            "        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])] v[h, j]"
        )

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
        f"pos = linspace(0, L - 1, L)\n"
        f"M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)\n\n"
        f"embed(v, d)  ? Em[v, d] = \\x. Em[x]\n"
        f"posenc(n, d) ? P[n, d]  = \\xs. xs + P\n\n"
        f"{attn_block}\n\n"
        f"{ffn_block}\n"
        f"out(dm, v)  ? Wo[v, dm] = map(\\x. Wo norm(x))\n\n"
        f"block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)\n"
        f"net = embed(V, DM) >> posenc(L, DM) >> (block(DM, DK, NH, DH) ** NL) >> out(DM, V)\n\n"
        f"fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L\n"
        f"fit via adam(0.001, 1000) batch 64 warmup 100 decay cosine measure 1024\n\n"
        f"{eval_tail}"
    )


def variant_param_shapes(spec: RungSpec, vocab_size: int, arch: str) -> dict[str, tuple[int, ...]]:
    shapes = param_shapes(
        V=vocab_size, L=spec.L, DM=spec.DM, DK=spec.DK,
        NH=spec.NH, DH=spec.DH, NL=spec.NL,
    )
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
    """Build float32 initial weights for `sel2metal`:
      - 'fan_in'      : standard 1 / sqrt(fan_in) matching `bigbabytalk/reference.py`
      - 'depth_mup'   : sigma=0.02 embeddings/posenc, 1/sqrt(2*NL*fan_in) on residual
                        projections (`attn*.Wo`, `ffn*.W2`), and 0.25/sqrt(DM) on
                        `out0.Wo` so step-0 logits start near uniform entropy ln(V)
    """
    params = reference.init_params_numpy(spec, vocab_size, seed=seed)
    rng = np.random.default_rng(seed + 991)

    if init_mode == "depth_mup":
        res_scale = 1.0 / math.sqrt(2.0 * max(1, spec.NL))
        params["embed0.Em"] = rng.standard_normal(params["embed0.Em"].shape) * 0.02
        params["posenc0.P"] = rng.standard_normal(params["posenc0.P"].shape) * 0.02
        for b in range(spec.NL):
            params[f"attn{b}.Wo"] = params[f"attn{b}.Wo"] * res_scale
            params[f"ffn{b}.W2"] = params[f"ffn{b}.W2"] * res_scale
        params["out0.Wo"] = params["out0.Wo"] * 0.25
    elif init_mode != "fan_in":
        raise ValueError(f"Unknown init_mode: {init_mode!r}")

    if arch in ("qknorm", "qknorm_silu", "qknorm_relu2"):
        for b in range(spec.NL):
            params[f"attn{b}.g"] = np.full((spec.NH,), 2.5, dtype=np.float32)

    return {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}


# ------------------------------------------------------------------ Experiment Matrix

@dataclass(frozen=True)
class ExperimentSpec:
    id: str
    suite: str             # "quick" or "extended"
    description: str
    arch: str = "baseline"
    init_mode: str = "fan_in"
    lr: float = 3e-3
    lr_stage2: float | None = None
    stage1_frac: float = 0.76
    warmup_frac: float = 0.024   # ~20 steps at 850 total steps
    cosine_decay: bool = True
    batch_override: int | None = None
    scale_steps_with_batch: bool = True

    def build_via(self, total_steps: int, base_batch: int, measure_rows: int) -> tuple[str, int, int]:
        eff_batch = self.batch_override if self.batch_override is not None else base_batch
        if self.scale_steps_with_batch and eff_batch != base_batch:
            eff_steps = max(10, int(round(total_steps * (base_batch / float(eff_batch)))))
        else:
            eff_steps = total_steps

        wu = max(0, int(round(eff_steps * self.warmup_frac)))
        if self.lr_stage2 is not None:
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


EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        id="01_baseline_lr3e3",
        suite="quick",
        description="Baseline (ReLU, fan-in init, lr=3e-3, warmup=2.4%, cosine)",
        arch="baseline", init_mode="fan_in", lr=3e-3, warmup_frac=20 / 850,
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
    print(f"[setup] preparing {model} shards from {PARENT_BABYTALK_CORPUS} -> {default_dir}")
    return prepare_sharded_corpus(
        PARENT_BABYTALK_CORPUS,
        default_dir,
        hold_chars=25_555,
        excluded_hashes=set(),
        tokenizer=model,
        bpe_vocab_size=bpe_vocab,
    )


def run_one_experiment(
    exp: ExperimentSpec,
    *,
    exe: Path,
    model: str,
    spec: RungSpec,
    corpus: ShardedCorpus,
    Xte: np.ndarray,
    Yte: np.ndarray,
    steps: int,
    batch: int,
    seed: int,
    s2m_backend: str,
    out_dir: Path,
    dry_run: bool,
    verify_numpy: bool,
) -> dict:
    sel_text = render_sel_variant(model, exp.arch)
    exp_dir = out_dir / exp.id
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
        max_stream_tokens=16_000_000,
        eval_windows=len(Xte),
    )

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
            return {
                "id": exp.id,
                "description": exp.description,
                "arch": exp.arch,
                "init_mode": exp.init_mode,
                "via": via_clause,
                "params": n_params,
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
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - t0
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
            pname: np.asarray(z[f"fit.{pname}"], dtype=np.float32).reshape(pshape)
            for pname, pshape in shapes.items()
        }

    held_loss = metrics["loss"]
    tail_loss = metrics["tail_loss"]
    tok_loss = metrics.get("tok_loss", held_loss * corpus.chars_per_token)
    tok_tail_loss = metrics.get("tok_tail_loss", tail_loss * corpus.chars_per_token)
    train_tok_obj = float(m_obj.group(1)) if m_obj else float("nan")
    tokens_seen = eff_steps * eff_batch * eff_spec.L
    chars_seen = int(round(tokens_seen * corpus.chars_per_token))

    numpy_diff = None
    if verify_numpy and exp.arch == "baseline":
        ref_tail = reference.char_tail_loss(
            solved_params,
            Xte,
            Yte,
            token_char_lengths=(clen if model == "bpe" else None),
            L2=eff_spec.L2,
        )
        numpy_diff = abs(ref_tail - tail_loss)

    rec = {
        "id": exp.id,
        "description": exp.description,
        "arch": exp.arch,
        "init_mode": exp.init_mode,
        "via": via_clause,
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
        "elapsed_s": elapsed,
        "steps_per_sec": eff_steps / max(1e-6, elapsed),
        "ms_per_step": 1000.0 * elapsed / max(1, eff_steps),
        "numpy_tail_diff": numpy_diff,
        "out_npz": str(out_npz),
    }
    (exp_dir / "metrics.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="Sweep bigbabytalk convergence variations on sel2metal")
    ap.add_argument("--model", choices=("bpe", "char"), default="bpe", help="Model family (default: bpe)")
    ap.add_argument("--rung", default="tiny", help="Ladder A rung name (default: tiny; e.g. tiny, A0)")
    ap.add_argument("--shards", default=None, help="Prepared shard directory (auto-detected if omitted)")
    ap.add_argument("--bpe-vocab", type=int, default=512, help="BPE vocab if auto-preparing local shards")
    ap.add_argument("--steps", type=int, default=850, help="Base optimizer steps (default: 850)")
    ap.add_argument("--batch", type=int, default=24, help="Base minibatch size (default: 24)")
    ap.add_argument("--eval-windows", type=int, default=128, help="Held-out strided eval windows (default: 128)")
    ap.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    ap.add_argument(
        "--backend",
        default="metal-f32",
        help="sel2metal backend: metal-f32 (default, fastest GPU), metal-df64, auto, or cpu",
    )
    ap.add_argument(
        "--suite",
        choices=("quick", "all"),
        default="quick",
        help="'quick' runs the 7 highest-signal experiments; 'all' runs all 13",
    )
    ap.add_argument("--only", default=None, help="Comma-separated experiment IDs or substrings to run")
    ap.add_argument("--out", default="artifacts/sweeps/sel2metal_latest", help="Output directory for results")
    ap.add_argument("--sel2metal", default=None, help="Explicit path to sel2metal binary")
    ap.add_argument("--verify-numpy", action="store_true", help="Cross-check baseline-arch losses in float64 NumPy")
    ap.add_argument("--dry-run", action="store_true", help="Compile all selected .sel variants to .metal without running training")
    ap.add_argument("--list", action="store_true", help="List available experiments and exit")
    args = ap.parse_args()

    if args.list:
        print(f"{'ID':<28} {'SUITE':<9} {'ARCH':<13} {'INIT':<10} DESCRIPTION")
        for e in EXPERIMENTS:
            print(f"{e.id:<28} {e.suite:<9} {e.arch:<13} {e.init_mode:<10} {e.description}")
        return 0

    if args.only:
        tokens = [t.strip() for t in args.only.split(",") if t.strip()]
        selected = [e for e in EXPERIMENTS if any(tok in e.id for tok in tokens)]
        if not selected:
            raise SystemExit(f"No experiments matched --only={args.only!r}")
    elif args.suite == "quick":
        selected = [e for e in EXPERIMENTS if e.suite == "quick"]
    else:
        selected = list(EXPERIMENTS)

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
    Xte, Yte = make_eval_windows(
        corpus.open_hold(), spec.L, max_windows=args.eval_windows, stride=spec.L2
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"sel2metal : {info['binary']} ({info['version']})")
    print(f"GPU       : {info['gpu']}")
    print(f"Backend   : {s2m_backend}{' (dry-run shader emit)' if args.dry_run else ''}")
    print(
        f"Workload  : model={args.model} (V={corpus.vocab_size}, {corpus.chars_per_token:.2f} chars/tok), "
        f"rung={spec.name} (L={spec.L}, DM={spec.DM}, NL={spec.NL}), "
        f"base_steps={args.steps}, base_batch={args.batch}, eval_windows={len(Xte)}"
    )
    print(f"Running {len(selected)} experiment(s) -> {out_dir}\n")

    results: list[dict] = []
    baseline_tail: float | None = None

    for idx, exp in enumerate(selected, start=1):
        print(f"[{idx}/{len(selected)}] {exp.id} — {exp.description}", flush=True)
        rec = run_one_experiment(
            exp,
            exe=exe,
            model=args.model,
            spec=spec,
            corpus=corpus,
            Xte=Xte,
            Yte=Yte,
            steps=args.steps,
            batch=args.batch,
            seed=args.seed,
            s2m_backend=s2m_backend,
            out_dir=out_dir,
            dry_run=args.dry_run,
            verify_numpy=args.verify_numpy,
        )
        results.append(rec)
        if args.dry_run:
            print(
                f"      compiled {rec['metal_bytes']:,} B .metal ({rec['params']:,} params) "
                f"in {rec['compile_s']:.2f}s | via: {rec['via']}"
            )
            continue

        if baseline_tail is None and exp.id.startswith("01_"):
            baseline_tail = rec["tail_nats_per_char"]
        delta_str = ""
        if baseline_tail is not None:
            d = rec["tail_nats_per_char"] - baseline_tail
            delta_str = f" (delta {d:+.4f})"
        print(
            f"      tail={rec['tail_nats_per_char']:.4f} nats/char{delta_str} | "
            f"bpc={rec['tail_bpc']:.4f} | held={rec['held_nats_per_char']:.4f} | "
            f"{rec['elapsed_s']:.2f}s ({rec['ms_per_step']:.1f} ms/step)"
        )

    summary_path = out_dir / "summary.json"
    summary_payload = {
        "model": args.model,
        "rung": spec.name,
        "vocab_size": corpus.vocab_size,
        "chars_per_token": corpus.chars_per_token,
        "base_steps": args.steps,
        "base_batch": args.batch,
        "seed": args.seed,
        "backend": s2m_backend,
        "dry_run": args.dry_run,
        "results": results,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    if not args.dry_run and results:
        ranked = sorted(results, key=lambda r: r["tail_nats_per_char"])
        best_base = baseline_tail if baseline_tail is not None else ranked[-1]["tail_nats_per_char"]
        print("\nLeaderboard (sorted by held-out strided tail_loss in nats/char, lower is better):")
        print(
            f"{'RANK':<5} {'EXPERIMENT':<28} {'TAIL (nats/c)':>14} {'DELTA':>9} "
            f"{'TAIL (bpc)':>11} {'HELD':>10} {'TIME':>8} {'MS/STEP':>9}"
        )
        for rank, r in enumerate(ranked, start=1):
            delta = r["tail_nats_per_char"] - best_base
            print(
                f"{rank:<5} {r['id']:<28} {r['tail_nats_per_char']:>14.4f} {delta:>+9.4f} "
                f"{r['tail_bpc']:>11.4f} {r['held_nats_per_char']:>10.4f} "
                f"{r['elapsed_s']:>7.1f}s {r['ms_per_step']:>8.1f}"
            )
        print(f"\nSaved full leaderboard & per-run weights to: {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
