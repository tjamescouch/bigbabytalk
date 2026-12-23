"""Resumable Ladder A Rung A3 (`N* = 40M`, 4 passes) & Rung A4 (`2 N* = 80M`, 4 passes) runner.

Executes the pre-registered Rung `A3_40M` (`44,634,240` params with `V = 4,096` BPE) and
Rung `A4_80M` (`84,288,768` params, matching `A2_80M` geometry) multi-pass scaling study
(`docs/PLAN.md` & `docs/PREDICTIONS.md` §4) directly from `bigbabytalk.rungs.LADDER_A`
at `L = A1_SELECTED_CONTEXT_L = 128` (`4.0` passes = `8.80B` characters = `136,232` steps
at `B = 128, L = 128`), verifying full `2,081`-window `float64` NumPy strided-tail loss +
95% moving-block bootstrap CI (`char_tail_loss_with_ci`), `2.19B`-character anti-parrot LCS,
and `bigbabytalk.scaling.judge_a3_a4`.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk import reference
from bigbabytalk.checkpoint import load_checkpoint
from bigbabytalk.corpus import load_sharded_corpus, make_eval_windows
from bigbabytalk.engine import train_rung
from bigbabytalk.memorization import audit_samples
from bigbabytalk.rungs import A1_SELECTED_CONTEXT_L, get_rung, nats_to_bpc
from bigbabytalk.scaling import judge_a3_a4


# ~136,232 total steps per 4-pass rung:
#   - A3_40M (~800 ms/step): 4,258 steps/chunk (~57 min/chunk, 32 chunks = 8 per pass)
#   - A4_80M (~1,375 ms/step): 2,839 steps/chunk (~65 min/chunk, 48 chunks = 12 per pass)
DEFAULT_A3_A4_PLAN: tuple[tuple[str, int], ...] = (
    ("A3_40M", 4258),
    ("A4_80M", 2839),
)


def _resolve_a2_rec_loss(ckpt_root: Path, n_params_a3: int) -> tuple[float, str]:
    """Read the 1-pass `A2` reference loss at `N*` (`A3_40M` params) from `A2_bpe_summary.json`."""
    a2_p = ckpt_root / "A2_bpe_summary.json"
    if a2_p.exists():
        try:
            a2_obj = json.loads(a2_p.read_text(encoding="utf-8"))
            fit = a2_obj.get("fit", {})
            if all(k in fit for k in ("e_inf_nats", "coeff_a", "alpha")):
                e_inf = float(fit["e_inf_nats"])
                coeff_a = float(fit["coeff_a"])
                alpha = float(fit["alpha"])
                pred_1pass = float(e_inf + coeff_a * (float(n_params_a3) ** (-alpha)))
                return pred_1pass, "A2_4pt_fit_at_A3_40M"
            rungs = a2_obj.get("rungs", {})
            if "A2_80M" in rungs:
                return float(rungs["A2_80M"]["strided_tail_nats_per_char"]), "A2_80M_1pass"
        except Exception:
            pass
    return 0.306545, "pre_registered_A2_fit_at_A3_40M"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run or resume Ladder A Rungs A3 (40M, 4 passes) & A4 (80M, 4 passes)")
    ap.add_argument("--shards", default=str(REPO_ROOT / "artifacts" / "ts_bpe_full"))
    ap.add_argument("--ckpt-root", default=str(REPO_ROOT / "checkpoints"))
    ap.add_argument("--model", default="bpe", choices=["char", "bpe"])
    ap.add_argument(
        "--context",
        type=int,
        default=None,
        help=f"Optional context window L override (default: rung spec L = {A1_SELECTED_CONTEXT_L})",
    )
    ap.add_argument("--backend", default="sel2metal-f32")
    ap.add_argument("--only", default=None, help="Comma-separated subset of rungs (e.g. A3_40M or A4_80M)")
    ap.add_argument("--max-steps", type=int, default=None, help="Optional step cap for smoke/chunk checks")
    args = ap.parse_args(argv)

    if args.context is not None and (args.context < 2 or (args.context % 2) != 0):
        raise ValueError(f"--context L must be an even integer >= 2, got {args.context}")

    corp = load_sharded_corpus(Path(args.shards))
    hold_mm = corp.open_hold()
    tr_chars = corp.open_train_chars()
    clen = corp.clen_vector

    ckpt_root = Path(args.ckpt_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    chosen_L = int(args.context) if args.context is not None else int(get_rung("A3_40M").L)
    L2 = chosen_L // 2
    Xte, Yte = make_eval_windows(hold_mm, chosen_L, max_windows=None, stride=L2)

    suffix = f"_{args.model}" if chosen_L == A1_SELECTED_CONTEXT_L else f"_{args.model}_L{chosen_L}"
    out_json = ckpt_root / f"A3_A4{suffix}_summary.json"
    summary: dict = {
        "chosen_L": chosen_L,
        "a1_selected_L": A1_SELECTED_CONTEXT_L,
        "effective_char_context": int(round(chosen_L * corp.chars_per_token)),
        "passes": 4.0,
        "rungs": {},
    }
    if out_json.exists():
        try:
            summary = json.loads(out_json.read_text(encoding="utf-8"))
        except Exception:
            pass

    only_set = (
        {s.strip() for s in args.only.split(",") if s.strip()}
        if args.only
        else {rn for rn, _ in DEFAULT_A3_A4_PLAN}
    )

    for rname, chunk_steps in DEFAULT_A3_A4_PLAN:
        if rname not in only_set:
            continue
        base_spec = get_rung(rname)
        spec = replace(base_spec, L=chosen_L) if args.context is not None else base_spec
        if spec.L != chosen_L:
            raise ValueError(f"Rung {rname} has L={spec.L}, expected chosen_L={chosen_L}")
        n_params = spec.param_count(corp.vocab_size)
        total_steps = int(args.max_steps) if args.max_steps is not None else spec.steps_for(corp.chars_per_token)
        eff_chunk = min(chunk_steps, total_steps)
        ckpt_dir = ckpt_root / f"{rname}{suffix}"

        print(
            f"=== Starting {rname} ({args.model}, L={spec.L} [{int(round(spec.L * corp.chars_per_token))} chars], "
            f"params={n_params:,}, passes={spec.passes:.1f}, batch={spec.batch}, steps={total_steps:,}, "
            f"chunk={eff_chunk:,}) ===",
            flush=True,
        )
        t0 = time.perf_counter()
        res = train_rung(
            spec,
            corp,
            model=args.model,
            ckpt_dir=ckpt_dir,
            max_steps=args.max_steps,
            eval_every=eff_chunk,
            ckpt_every=eff_chunk,
            backend=args.backend,
            resume=True,
            verbose=True,
        )
        dt_train = time.perf_counter() - t0

        st = load_checkpoint(ckpt_dir)
        t_ev = time.perf_counter()
        full_ci = reference.char_tail_loss_with_ci(
            st.params, Xte, Yte, clen, L2=0, n_boot=2000, seed=0
        )
        tail_ci = reference.char_tail_loss_with_ci(
            st.params, Xte, Yte, clen, L2=L2, n_boot=2000, seed=0
        )
        full_l = float(full_ci["nats_per_char"])
        tail_l = float(tail_ci["nats_per_char"])
        dt_ev = time.perf_counter() - t_ev

        prompt = "Once upon a time, "
        p_ids = corp.encode(prompt, fallback=" ")
        cont = reference.sample_until_chars(
            st.params, p_ids, 220, corp.decode, np.random.default_rng(0), temperature=0.8
        )
        story = corp.decode(p_ids) + cont
        rep = audit_samples(
            [story],
            lambda s: corp.encode_chars(s, fallback=" "),
            corp.decode_chars,
            tr_chars,
        )[0]

        summary["rungs"][rname] = {
            "L": spec.L,
            "DM": spec.DM,
            "DK": spec.DK,
            "NH": spec.NH,
            "DH": spec.DH,
            "NL": spec.NL,
            "passes": spec.passes,
            "params": n_params,
            "steps": res.step,
            "tokens_seen": res.tokens_seen,
            "chars_seen": res.chars_seen,
            "tokens_per_param": round(float(res.tokens_seen) / max(1, n_params), 4),
            "sha256": res.weights_sha256,
            "train_wall_s": round(dt_train, 2),
            "eval_windows": int(len(Xte)),
            "full_nats_per_char": full_l,
            "full_ci_95": [float(full_ci["ci_lo"]), float(full_ci["ci_hi"])],
            "strided_tail_nats_per_char": tail_l,
            "strided_tail_ci_95": [float(tail_ci["ci_lo"]), float(tail_ci["ci_hi"])],
            "strided_tail_bpc": nats_to_bpc(tail_l),
            "eval_wall_s": round(dt_ev, 2),
            "longest_shared_char_lcs": int(rep.longest_shared_run),
            "novel_16gram_fraction": float(rep.novel_16gram_fraction),
            "is_parrot": bool(rep.is_parrot),
            "sample": story[:240],
        }

        if "A3_40M" in summary["rungs"] and "A4_80M" in summary["rungs"]:
            a3_rec = summary["rungs"]["A3_40M"]
            a4_rec = summary["rungs"]["A4_80M"]
            a2_ref_l, a2_ref_src = _resolve_a2_rec_loss(ckpt_root, int(a3_rec["params"]))
            verdict = judge_a3_a4(
                a2_rec_loss=a2_ref_l,
                a3_loss=float(a3_rec["strided_tail_nats_per_char"]),
                a4_loss=float(a4_rec["strided_tail_nats_per_char"]),
                ceiling_tol=0.01,
            )
            summary["a2_reference"] = {"source": a2_ref_src, "nats_per_char": a2_ref_l}
            summary["verdict"] = verdict.to_dict()
            print(f"[VERDICT A3/A4] {verdict.summary}", flush=True)

        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"[DONE {rname}{suffix}] train={dt_train:.1f}s | full={full_l:.6f} "
            f"[{full_ci['ci_lo']:.4f}, {full_ci['ci_hi']:.4f}] | "
            f"strided_tail={tail_l:.6f} [{tail_ci['ci_lo']:.4f}, {tail_ci['ci_hi']:.4f}] nats/char "
            f"({nats_to_bpc(tail_l):.4f} bpc) | LCS={rep.longest_shared_run} (parrot={rep.is_parrot}) | "
            f"sha256={res.weights_sha256[:16]}...",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
