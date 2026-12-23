"""Resumable Ladder A Rung A2 size-scaling sweep runner (`A2_1M4`..`A2_80M`).

Trains each `LADDER_A` Rung `A2` size directly from `bigbabytalk.rungs.get_rung`
(`L = A1_SELECTED_CONTEXT_L = 128`, selected by `judge_a1` in Rung `A1`) for 1 full
pass (`2.20B` characters = `34,058` steps at `B = 128, L = 128`) on `models/bpe.sel`,
verifies full-holdout `float64` NumPy strided-tail loss + `2.19B`-char anti-parrot LCS,
and updates `checkpoints/A2_bpe_summary.json`.

Pass `--context L` only when running an explicit context-window control ablation;
by default every `A2`..`A4` rung uses `get_rung(name).L` (`128`) with zero hidden overrides.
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
from bigbabytalk.scaling import judge_a2


DEFAULT_A2_PLAN: tuple[tuple[str, int], ...] = (
    ("A2_1M4", 4258),
    ("A2_5M", 4258),
    ("A2_20M", 2839),
    ("A2_80M", 1420),
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run or resume Ladder A Rung A2 size sweep")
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
    ap.add_argument("--only", default=None, help="Comma-separated subset of A2 rungs to run")
    args = ap.parse_args(argv)

    if args.context is not None and (args.context < 2 or (args.context % 2) != 0):
        raise ValueError(f"--context L must be an even integer >= 2, got {args.context}")

    corp = load_sharded_corpus(Path(args.shards))
    hold_mm = corp.open_hold()
    tr_chars = corp.open_train_chars()
    clen = corp.clen_vector

    ckpt_root = Path(args.ckpt_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    chosen_L = int(args.context) if args.context is not None else int(get_rung("A2_1M4").L)
    L2 = chosen_L // 2
    Xte, Yte = make_eval_windows(hold_mm, chosen_L, max_windows=None, stride=L2)
    full_cpt = float(clen[Yte].mean())
    tail_cpt = float(clen[Yte[:, L2:]].mean())

    suffix = f"_{args.model}" if chosen_L == A1_SELECTED_CONTEXT_L else f"_{args.model}_L{chosen_L}"
    out_json = ckpt_root / f"A2{suffix}_summary.json"
    summary: dict = {
        "chosen_L": chosen_L,
        "a1_selected_L": A1_SELECTED_CONTEXT_L,
        "effective_char_context": int(round(chosen_L * corp.chars_per_token)),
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
        else {rn for rn, _ in DEFAULT_A2_PLAN}
    )

    for rname, chunk_steps in DEFAULT_A2_PLAN:
        if rname not in only_set:
            continue
        base_spec = get_rung(rname)
        spec = replace(base_spec, L=chosen_L) if args.context is not None else base_spec
        if spec.L != chosen_L:
            raise ValueError(f"Rung {rname} has L={spec.L}, expected chosen_L={chosen_L}")
        n_params = spec.param_count(corp.vocab_size)
        total_steps = spec.steps_for(corp.chars_per_token)
        ckpt_dir = ckpt_root / f"{rname}{suffix}"

        print(
            f"=== Starting {rname} ({args.model}, L={spec.L} [{int(round(spec.L * corp.chars_per_token))} chars], "
            f"params={n_params:,}, batch={spec.batch}, steps={total_steps:,}) ===",
            flush=True,
        )
        t0 = time.perf_counter()
        res = train_rung(
            spec,
            corp,
            model=args.model,
            ckpt_dir=ckpt_dir,
            eval_every=chunk_steps,
            ckpt_every=chunk_steps,
            backend=args.backend,
            resume=True,
            verbose=True,
        )
        dt_train = time.perf_counter() - t0

        st = load_checkpoint(ckpt_dir)
        t_ev = time.perf_counter()
        tok_full, tok_tail = reference.both_losses(st.params, Xte, Yte, L2=L2)
        full_l = tok_full / max(1e-12, full_cpt)
        tail_l = tok_tail / max(1e-12, tail_cpt)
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
            "params": n_params,
            "steps": res.step,
            "tokens_seen": res.tokens_seen,
            "chars_seen": res.chars_seen,
            "sha256": res.weights_sha256,
            "train_wall_s": round(dt_train, 2),
            "eval_windows": int(len(Xte)),
            "full_nats_per_char": full_l,
            "strided_tail_nats_per_char": tail_l,
            "strided_tail_bpc": nats_to_bpc(tail_l),
            "eval_wall_s": round(dt_ev, 2),
            "longest_shared_char_lcs": int(rep.longest_shared_run),
            "novel_16gram_fraction": float(rep.novel_16gram_fraction),
            "is_parrot": bool(rep.is_parrot),
            "sample": story[:240],
        }

        done_names = [rn for rn, _ in DEFAULT_A2_PLAN if rn in summary["rungs"]]
        if len(done_names) >= 3:
            p_list = [int(summary["rungs"][rn]["params"]) for rn in done_names]
            l_list = [float(summary["rungs"][rn]["strided_tail_nats_per_char"]) for rn in done_names]
            verdict, fit = judge_a2(p_list, l_list)
            summary["verdict"] = verdict.to_dict()
            summary["fit"] = fit.to_dict()
            print(f"[FIT {len(done_names)}-pt] {verdict.summary}", flush=True)

        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"[DONE {rname}{suffix}] train={dt_train:.1f}s | full={full_l:.6f} | "
            f"strided_tail={tail_l:.6f} nats/char ({nats_to_bpc(tail_l):.4f} bpc) | "
            f"LCS={rep.longest_shared_run} (parrot={rep.is_parrot}) | sha256={res.weights_sha256[:16]}...",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
