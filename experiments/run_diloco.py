"""CLI driver for Phase 1 DiLoCo simulated arms and `H` sweeps (`docs/DILOCO.md`).

Verifies the locked holdout SHA-256 hashes from `configs/diloco_lock.json` before
any run on `artifacts/ts_bpe_full`, then executes any named arm (`B0`, `B1`, `B2`,
`D2-sim`, `D2-avg`, `D1-outer`, `D4-sim`, `D8-sim`) or `H` sweep (`50, 100, 250, 500`).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_SIBLING_S2M = REPO_ROOT.parent / "sel2metal-cuda" / "build" / "sel2metal"
if "SEL2METAL" not in os.environ and _SIBLING_S2M.is_file():
    os.environ["SEL2METAL"] = str(_SIBLING_S2M)

from bigbabytalk.corpus import ShardedCorpus, load_sharded_corpus, make_eval_windows
from bigbabytalk.diloco import compute_file_sha256, load_params_from_npz, run_simulated_diloco
from bigbabytalk.engine import train_rung
from bigbabytalk.metal import eval_on_sel2metal, parse_sel2metal_backend_flag
from bigbabytalk.rungs import get_rung, param_shapes


def _to_train_rung_backend(backend: str) -> str:
    b = backend.strip().lower()
    if b in ("numpy", "jax", "sel") or b.startswith("sel2metal"):
        return backend
    s2m = parse_sel2metal_backend_flag(b)
    return {
        "metal-f32": "sel2metal-f32",
        "metal-df64": "sel2metal-df64",
        "cuda-f32": "sel2metal-cuda-f32",
        "cuda-tc": "sel2metal-cuda-tc",
        "cuda-df64": "sel2metal-cuda-df64",
        "cuda-f64": "sel2metal-cuda-f64",
        "cpu": "sel2metal-cpu",
        "auto": "sel2metal",
    }[s2m]

ARM_CONFIGS: dict[str, dict[str, Any]] = {
    "B0": {"kind": "direct", "batch_mult": 1},
    "B1": {"kind": "diloco", "num_workers": 1, "eta": 1.0, "mu": 0.0},
    "B2": {"kind": "direct", "batch_mult": 2},
    "D2-sim": {"kind": "diloco", "num_workers": 2, "eta": 0.7, "mu": 0.9},
    "D2-avg": {"kind": "diloco", "num_workers": 2, "eta": 1.0, "mu": 0.0},
    "D1-outer": {"kind": "diloco", "num_workers": 1, "eta": 0.7, "mu": 0.9},
    "D4-sim": {"kind": "diloco", "num_workers": 4, "eta": 0.7, "mu": 0.9},
    "D8-sim": {"kind": "diloco", "num_workers": 8, "eta": 0.7, "mu": 0.9},
}


def verify_locked_holdout(corpus: ShardedCorpus, shards_dir: Path, lock_path: Path) -> dict[str, Any]:
    """Verify every locked holdout SHA-256 hash in `configs/diloco_lock.json` before running."""
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lh = lock["locked_holdout_set"]

    checks = [
        ("hold.u16.bin", compute_file_sha256(shards_dir / "hold.u16.bin"), lh["hold_u16_bin_sha256"]),
        ("bpe.json", compute_file_sha256(shards_dir / "bpe.json"), lh["bpe_json_sha256"]),
        ("corpus.meta.json", compute_file_sha256(shards_dir / "corpus.meta.json"), lh["corpus_meta_json_sha256"]),
    ]
    for label, actual, expected in checks:
        if actual != expected:
            raise ValueError(f"Locked holdout hash mismatch on {label}: expected {expected}, got {actual}")

    L = int(lh["context_L"])
    stride = int(lh["eval_stride"])
    Xte, Yte = make_eval_windows(corpus.open_hold(), L, max_windows=None, stride=stride)
    if len(Xte) != int(lh["eval_windows_count"]):
        raise ValueError(f"Holdout window count {len(Xte)} != locked {lh['eval_windows_count']}")

    hw = hashlib.sha256()
    hw.update(np.ascontiguousarray(Xte, dtype="<i4").tobytes())
    hw.update(np.ascontiguousarray(Yte, dtype="<i4").tobytes())
    if hw.hexdigest() != lh["eval_windows_L128_stride64_i32_sha256"]:
        raise ValueError("Holdout eval_windows SHA-256 does not match configs/diloco_lock.json")

    hcl = hashlib.sha256(np.ascontiguousarray(corpus.clen_vector, dtype="<f8").tobytes()).hexdigest()
    if hcl != lh["clen_f64_sha256"]:
        raise ValueError("Holdout Clen SHA-256 does not match configs/diloco_lock.json")

    return lock


def run_single_arm(
    arm: str,
    *,
    rung_name: str,
    corpus: ShardedCorpus,
    out_root: Path,
    H: int = 250,
    steps_override: int | None = None,
    wire_dtype: str = "float32",
    backend: str = "metal-f32",
    seed: int = 0,
    eval_every_rounds: int = 4,
    init_npz: Path | None = None,
) -> dict[str, Any]:
    if arm not in ARM_CONFIGS:
        raise KeyError(f"Unknown arm {arm!r}; choose from {sorted(ARM_CONFIGS)}")
    cfg = ARM_CONFIGS[arm]
    base_spec = get_rung(rung_name)
    full_1pass_steps = (
        int(steps_override)
        if steps_override is not None
        else base_spec.steps_for(corpus.chars_per_token)
    )
    arm_dir = out_root / f"{rung_name}_{arm}_H{H}_seed{seed}_{wire_dtype}"
    arm_dir.mkdir(parents=True, exist_ok=True)

    Xte, Yte = make_eval_windows(corpus.open_hold(), base_spec.L, max_windows=None, stride=base_spec.L2)
    clen = corpus.clen_vector
    full_cpt = float(clen[Yte].mean())
    tail_cpt = float(clen[Yte[:, base_spec.L2 :]].mean())

    if cfg["kind"] == "direct":
        b_mult = int(cfg["batch_mult"])
        eff_steps = max(1, full_1pass_steps // b_mult)
        eff_warmup = max(0, base_spec.warmup_steps // b_mult)
        # Scale target_chars to match eff_steps at batch * b_mult
        target_tokens = eff_steps * (base_spec.batch * b_mult) * base_spec.L
        spec_run = replace(
            base_spec,
            batch=base_spec.batch * b_mult,
            warmup_steps=eff_warmup,
            target_chars=int(round(target_tokens * corpus.chars_per_token)),
        )
        t0 = time.perf_counter()
        res = train_rung(
            spec_run,
            corpus,
            model="bpe",
            ckpt_dir=arm_dir / "ckpt",
            eval_every=max(1, H * eval_every_rounds // b_mult),
            ckpt_every=max(1, H),
            backend=_to_train_rung_backend(backend),
            seed=seed,
            resume=True,
            verbose=True,
        )
        dt = time.perf_counter() - t0
        ev_f64 = eval_on_sel2metal(
            model="bpe",
            spec=base_spec,
            params=res.params,
            Xte=Xte,
            Yte=Yte,
            vocab_size=corpus.vocab_size,
            clen=clen,
            sel2metal_backend="cpu",
        )
        summary = {
            "arm": arm,
            "rung": rung_name,
            "seed": seed,
            "backend": backend,
            "steps": res.step,
            "batch": spec_run.batch,
            "tokens_seen": res.tokens_seen,
            "chars_seen": res.chars_seen,
            "full_nats_per_char": ev_f64["loss"],
            "strided_tail_nats_per_char": ev_f64["tail_loss"],
            "wall_s": round(dt, 2),
            "weights_sha256": res.weights_sha256,
            "history": res.history,
        }
    else:
        dims = base_spec.sel_data_dims(corpus.vocab_size)
        shapes = param_shapes(**{k: dims[k] for k in ("V", "L", "DM", "DK", "NH", "DH", "NL")})
        init_p = load_params_from_npz(init_npz, shapes) if init_npz is not None else None
        sim = run_simulated_diloco(
            base_spec,
            corpus,
            arm=arm,
            work_dir=arm_dir,
            num_workers=int(cfg["num_workers"]),
            inner_steps_H=H,
            total_steps_single_worker=full_1pass_steps,
            eta=float(cfg["eta"]),
            mu=float(cfg["mu"]),
            wire_dtype=wire_dtype,
            backend=backend,
            model_name="bpe",
            seed=seed,
            init_params=init_p,
            eval_every_rounds=eval_every_rounds,
            verbose=True,
        )
        summary = {
            "arm": arm,
            "rung": rung_name,
            "seed": seed,
            "backend": backend,
            "num_workers": sim.num_workers,
            "inner_steps_H": sim.inner_steps_H,
            "rounds_completed": sim.rounds_completed,
            "eta": sim.eta,
            "mu": sim.mu,
            "wire_dtype": sim.wire_dtype,
            "tokens_seen": sim.total_tokens_seen,
            "chars_seen": sim.total_chars_seen,
            "full_nats_per_char": sim.final_full_nats_per_char,
            "strided_tail_nats_per_char": sim.final_tail_nats_per_char,
            "wall_s": round(sim.wall_s, 2),
            "theta_f64_sha256": sim.theta_f64_sha256,
            "history": sim.history,
        }

    (arm_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run DiLoCo Phase 1 simulated arms and H sweeps")
    ap.add_argument("--shards", default=str(Path("/Users/jamescouch/dev/bigbabytalk/artifacts/ts_bpe_full")))
    ap.add_argument("--lock", default=str(REPO_ROOT / "configs" / "diloco_lock.json"))
    ap.add_argument("--out-root", default=str(Path("/Users/jamescouch/dev/bigbabytalk/checkpoints/diloco_phase1")))
    ap.add_argument("--rung", default="A2_1M4")
    ap.add_argument("--arms", default="B0,B1,D2-sim", help="Comma-separated arm names")
    ap.add_argument("--H", type=int, default=250)
    ap.add_argument("--steps", type=int, default=None, help="Optional single-worker step budget override")
    ap.add_argument("--wire-dtype", default="float32", choices=["float16", "float32", "float64"])
    ap.add_argument("--backend", default="metal-f32")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every-rounds", type=int, default=4)
    ap.add_argument("--init-npz", default=None, help="Optional warm checkpoint .npz to initialize Round 0")
    ap.add_argument("--skip-lock-check", action="store_true")
    args = ap.parse_args(argv)

    shards_dir = Path(args.shards)
    corp = load_sharded_corpus(shards_dir)
    if not args.skip_lock_check:
        verify_locked_holdout(corp, shards_dir, Path(args.lock))
        print(f"[LOCK OK] Verified TinyStories holdout SHA-256 against {args.lock}", flush=True)

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        print(f"\n=== Running {arm} on {args.rung} (H={args.H}, wire={args.wire_dtype}, seed={args.seed}) ===", flush=True)
        results[arm] = run_single_arm(
            arm,
            rung_name=args.rung,
            corpus=corp,
            out_root=out_root,
            H=args.H,
            steps_override=args.steps,
            wire_dtype=args.wire_dtype,
            backend=args.backend,
            seed=args.seed,
            eval_every_rounds=args.eval_every_rounds,
            init_npz=Path(args.init_npz) if args.init_npz else None,
        )
        print(
            f"[DONE {arm}] tail={results[arm]['strided_tail_nats_per_char']:.6f} nats/char | "
            f"wall={results[arm]['wall_s']:.1f}s",
            flush=True,
        )

    agg_path = out_root / f"phase1_{args.rung}_H{args.H}_seed{args.seed}.json"
    agg_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
