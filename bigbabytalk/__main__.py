"""Command-line interface for bigbabytalk.

Usage examples:
    python -m bigbabytalk plan
    python -m bigbabytalk freeze-exclusions
    python -m bigbabytalk prepare --input /path/to/TinyStoriesV2-GPT4-train.txt --out artifacts/shards
    python -m bigbabytalk train --rung A0 --shards artifacts/shards --ckpt checkpoints/A0
    python -m bigbabytalk verify --ckpt checkpoints/A0 --shards artifacts/shards
    python -m bigbabytalk blind-sheet --ckpts A0=checkpoints/A0 A2_20M=checkpoints/A2_20M --shards artifacts/shards --out artifacts/blind
    python -m bigbabytalk simulate-ladder --out artifacts/sim
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .checkpoint import load_checkpoint
from .corpus import (
    DEFAULT_HASH_FILE,
    PACKAGE_ROOT,
    PARENT_BABYTALK_CORPUS,
    freeze_babytalk_exclusions,
    load_sharded_corpus,
    make_eval_windows,
    prepare_sharded_corpus,
)
from .engine import bench_no_hidden_tax, train_rung
from .memorization import audit_samples
from .plots import draw_ceiling_curve, draw_training_progress
from . import reference
from .rungs import LADDER_A, get_rung, nats_to_bpc
from .scaling import fit_size_scaling_law, judge_a1, judge_a2, judge_a3_a4


def cmd_plan(args) -> int:
    v = args.vocab_size
    print(f"{'rung':<9} {'stage':<6} {'L':>4} {'DM':>4} {'NL':>3} {'NH':>3} {'params':>12} "
          f"{'steps':>8} {'H100 hr':>8} {'H100 $':>8} {'pred nats':>10} {'pred bpc':>9}")
    for name, spec in LADDER_A.items():
        info = spec.to_dict(v)
        print(
            f"{name:<9} {spec.stage:<6} {spec.L:>4} {spec.DM:>4} {spec.NL:>3} {spec.NH:>3} "
            f"{info['params']:>12,} {info['steps']:>8,} {info['h100_hours']:>8.2f} "
            f"${info['h100_usd']:>7.2f} {spec.predicted_nats:>10.3f} "
            f"{nats_to_bpc(spec.predicted_nats):>9.3f}"
        )
    return 0


def cmd_freeze(args) -> int:
    src = Path(args.corpus)
    out = Path(args.out)
    hashes = freeze_babytalk_exclusions(src, out)
    print(f"Froze {len(hashes)} unique babytalk story SHA-256 hashes -> {out}")
    return 0


def cmd_prepare(args) -> int:
    shards = prepare_sharded_corpus(
        [Path(p) for p in args.input],
        Path(args.out),
        hold_chars=args.hold_chars,
    )
    print(
        f"Prepared shards in {args.out}: train={shards.train_chars:,} chars, "
        f"hold={shards.hold_chars:,} chars, vocab={shards.vocab_size}, "
        f"kept_stories={shards.kept_stories:,}, dropped_babytalk_leaks={shards.dropped_stories:,}"
    )
    return 0


def cmd_train(args) -> int:
    spec = get_rung(args.rung)
    corpus = load_sharded_corpus(Path(args.shards))
    res = train_rung(
        spec,
        corpus,
        ckpt_dir=Path(args.ckpt) if args.ckpt else None,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        ckpt_every=args.ckpt_every,
        seed=args.seed,
        backend=args.backend,
        resume=not args.no_resume,
        verbose=True,
    )
    print(f"Completed {res.rung} on {res.backend}: step={res.step}, sha256={res.weights_sha256}")
    return 0


def cmd_verify(args) -> int:
    st = load_checkpoint(Path(args.ckpt), expected_sha256=args.sha256)
    L = int(st.params["posenc0.P"].shape[0])
    L2 = L // 2
    corpus = load_sharded_corpus(Path(args.shards))
    tr_mm = corpus.open_train()
    ho_mm = corpus.open_hold()
    Xte, Yte = make_eval_windows(ho_mm, L, max_windows=args.eval_windows, stride=L2)

    full_l = reference.loss(st.params, Xte, Yte, start_pos=0)
    tail_l = reference.tail_loss(st.params, Xte, Yte, L2=L2)
    print(f"Checkpoint {st.rung} @ step {st.step} (L={L}, sha256={st.weights_sha256[:16]}...)")
    print(f"  NumPy independent full loss: {full_l:.6f} nats/char ({nats_to_bpc(full_l):.4f} bpc)")
    print(f"  NumPy independent tail loss: {tail_l:.6f} nats/char ({nats_to_bpc(tail_l):.4f} bpc)")

    marks = {}
    for order in (1, 2, 3, 4):
        marks[order] = reference.ngram_loss(tr_mm, ho_mm, order, corpus.vocab_size)
        print(f"  {order}-gram smoothed count baseline: {marks[order]:.6f} nats/char")

    rng = np.random.default_rng(0)
    prompt = "Once upon a time, "
    p_ids = corpus.encode(prompt, fallback=" ")
    gen_ids = reference.sample(st.params, p_ids, args.sample_chars, rng, temperature=0.8)
    story = corpus.decode(p_ids) + corpus.decode(gen_ids)
    rep = audit_samples([story], lambda s: corpus.encode(s, fallback=" "), corpus.decode, tr_mm)[0]
    print(
        f"  Anti-parrot check: longest shared run = {rep.longest_shared_run} chars "
        f"(novel 16-grams = {rep.novel_16gram_fraction:.1%}, parrot={rep.is_parrot})"
    )
    print(f"  Sample: {story[:180]!r}")
    return 0


def cmd_blind_sheet(args) -> int:
    """Generate a randomized blind human-reading markdown sheet + sealed key JSON
    over `prompts/blind_50.txt` (docs/PLAN.md Risk #2)."""
    corpus = load_sharded_corpus(Path(args.shards))
    prompts_path = Path(args.prompts)
    prompts = [
        ln.strip() for ln in prompts_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ][:args.limit]

    models = {}
    for item in args.ckpts:
        label, _, path_s = item.partition("=")
        if not path_s:
            raise ValueError(f"Expected LABEL=PATH in --ckpts, got {item!r}")
        models[label] = load_checkpoint(Path(path_s)).params

    rng = np.random.default_rng(args.seed)
    labels = sorted(models)
    md_lines = ["# Blind Story Continuation Sheet\n"]
    key_records = []

    for p_idx, prompt in enumerate(prompts, 1):
        order = list(labels)
        rng.shuffle(order)
        md_lines.append(f"## Prompt {p_idx}: `{prompt}`\n")
        mapping = {}
        for opt_i, lbl in enumerate(order):
            code = chr(ord("A") + opt_i)
            mapping[code] = lbl
            p_ids = corpus.encode(prompt, fallback=" ")
            out_ids = reference.sample(
                models[lbl], p_ids, args.sample_chars,
                np.random.default_rng(args.seed * 1000 + p_idx * 17 + opt_i),
                temperature=0.8,
            )
            continuation = corpus.decode(out_ids).replace("\n", " ")
            md_lines.append(f"- **Sample {code}:** {prompt}{continuation}\n")
        md_lines.append("")
        key_records.append({"prompt_index": p_idx, "prompt": prompt, "key": mapping})

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / "blind_sheet.md"
    key_path = out_dir / "blind_key.sealed.json"
    sheet_path.write_text("\n".join(md_lines), encoding="utf-8")
    key_path.write_text(json.dumps(key_records, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote blind reading sheet ({len(prompts)} prompts x {len(labels)} models) -> {sheet_path}")
    print(f"Wrote sealed answer key -> {key_path}")
    return 0


def cmd_bench(args) -> int:
    spec = get_rung(args.rung)
    res = bench_no_hidden_tax(spec, steps=args.steps)
    print(json.dumps(res, indent=2))
    return 0


def cmd_simulate_ladder(args) -> int:
    """End-to-end miniature simulation of the entire Ladder A software stack:
      1. Freezes babytalk's 297 story hashes & verifies 100% leak removal.
      2. Builds uint8 memmap shards on a synthetic/local story corpus.
      3. Trains `tiny` for 6 steps with a simulated crash & checkpoint resume at step 3.
      4. Runs independent float64 NumPy verification, 1..4-gram baselines, and
         anti-parrot longest-common-substring audit.
      5. Exercises A1 context selection, A2 power-law entropy-floor fit, A4
         ceiling gate, and draws both figures (`progress.png`, `ceiling.png`).
    """
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if PARENT_BABYTALK_CORPUS.exists():
        hashes = freeze_babytalk_exclusions(PARENT_BABYTALK_CORPUS, DEFAULT_HASH_FILE)
        raw_bt = PARENT_BABYTALK_CORPUS.read_text(encoding="utf-8")
        # Build a clean synthetic training corpus from novel recombinations so
        # zero babytalk validation stories appear in the shards.
        novel_stories = [
            f"Once upon a time, there was a brave little fox named Pip-{i}. "
            f"Pip loved counting shiny pebbles by the quiet river every morning. "
            f"On day {i + 1}, Pip shared three warm berries with his friend Owl, "
            f"and together they built a sturdy wooden bridge across the brook."
            for i in range(180)
        ]
        mixed_input = out_dir / "mixed_raw.txt"
        # Intentionally append 5 real babytalk stories to prove the filter drops them!
        bt_sample = "\n\n".join(raw_bt.split("\n\n")[:5])
        mixed_input.write_text("\n\n".join(novel_stories) + "\n\n" + bt_sample, encoding="utf-8")
        shards = prepare_sharded_corpus(mixed_input, out_dir / "shards", hold_chars=4096, excluded_hashes=hashes)
        assert shards.dropped_stories == 5, f"Expected 5 leaked stories dropped, got {shards.dropped_stories}"
    else:
        hashes = set()
        novel_stories = [
            f"Once upon a time, a curious squirrel named Hazel-{i} planted acorns under the oak tree."
            for i in range(200)
        ]
        mixed_input = out_dir / "mixed_raw.txt"
        mixed_input.write_text("\n\n".join(novel_stories), encoding="utf-8")
        shards = prepare_sharded_corpus(mixed_input, out_dir / "shards", hold_chars=2048, excluded_hashes=hashes)

    print(f"[1/5] Shards ready: train={shards.train_chars:,} chars, dropped_leaks={shards.dropped_stories}")

    from dataclasses import replace
    sim_spec = replace(
        get_rung("tiny"),
        L=32, DM=32, DK=8, NH=4, DH=64, NL=2,
        batch=8, warmup_steps=2, target_chars=32 * 8 * 8,
    )
    ckpt_dir = out_dir / "ckpt_sim"
    # Train first 4 steps, then simulate kill & resume to step 8
    _ = train_rung(
        sim_spec, shards, ckpt_dir=ckpt_dir, max_steps=4,
        eval_every=2, ckpt_every=2, eval_windows=16, backend=args.backend, resume=False, verbose=False,
    )
    res = train_rung(
        sim_spec, shards, ckpt_dir=ckpt_dir, max_steps=8,
        eval_every=2, ckpt_every=2, eval_windows=16, backend=args.backend, resume=True, verbose=False,
    )
    print(f"[2/5] Crash-resume training complete ({res.backend}): loss {res.history[0]['held_loss']:.3f} -> {res.history[-1]['held_loss']:.3f} nats")

    tr_mm = shards.open_train()
    ho_mm = shards.open_hold()
    marks = {o: reference.ngram_loss(tr_mm, ho_mm, o, shards.vocab_size) for o in (1, 2, 3, 4)}
    p_ids = shards.encode("Once upon a time, ")
    sample_ids = reference.sample(res.params, p_ids, 96, np.random.default_rng(0), temperature=0.8)
    sample_txt = "Once upon a time, " + shards.decode(sample_ids)
    parrot_rep = audit_samples([sample_txt], shards.encode, shards.decode, tr_mm)[0]
    print(f"[3/5] Anti-parrot audit: longest_shared_run={parrot_rep.longest_shared_run} chars, novel_16grams={parrot_rep.novel_16gram_fraction:.1%}")

    # Exercise Ladder A gate judges on pre-registered scaling trajectory
    v_a1 = judge_a1({128: 0.861, 256: 0.808, 512: 0.768, 1024: 0.761})
    a2_sizes = [1_365_696, 5_040_384, 19_608_064, 80_093_952]
    a2_losses = [0.732, 0.638, 0.561, 0.511]
    v_a2, fit = judge_a2(a2_sizes, a2_losses)
    v_a4 = judge_a3_a4(a2_rec_loss=0.511, a3_loss=0.472, a4_loss=0.466)
    print(f"[4/5] Gate judges:\n      {v_a1.summary}\n      {v_a2.summary}\n      {v_a4.summary}")

    prog_png = draw_training_progress(
        res.history, marks,
        [(h["chars_seen"], sample_txt) for h in res.history[:3]],
        out_dir / "sim_progress.png",
    )
    ceil_png = draw_ceiling_curve(
        a2_sizes, a2_losses, fit, out_dir / "sim_ceiling.png",
        a3_point=(80_093_952, 0.472), a4_point=(161_000_000, 0.466),
    )
    print(f"[5/5] Figures rendered: {prog_png} and {ceil_png}")
    return 0


def cmd_local_receipt(args) -> int:
    """Train and verify a real multi-layer pre-norm `src/big.sel` (`tiny` rung)
    receipt on the local TinyStories-297 90/10 character split (zero overlap with
    the 25,555-char held-out tail), capturing progressive samples across
    checkpoints, n-gram yardsticks, anti-parrot LCS audit, and figures."""
    from dataclasses import replace
    from .corpus import filter_excluded_stories, load_excluded_hashes

    src_corpus = Path(args.corpus)
    if not src_corpus.exists():
        raise FileNotFoundError(f"Corpus not found: {src_corpus}")

    # 1. Verify default leak filter drops 100% of frozen babytalk stories
    frozen = load_excluded_hashes()
    _, kept_leak_test, dropped_leak_test = filter_excluded_stories(
        src_corpus.read_text(encoding="utf-8"), frozen
    )
    assert kept_leak_test == 0 and dropped_leak_test == 297, (
        f"Expected 297/297 frozen babytalk stories filtered, got dropped={dropped_leak_test}, kept={kept_leak_test}"
    )

    # 2. Prepare exact 90/10 contiguous character split matching babytalk (229,855 / 25,555)
    shards_dir = Path(args.shards)
    if (shards_dir / "corpus.meta.json").exists():
        shards = load_sharded_corpus(shards_dir)
    else:
        shards = prepare_sharded_corpus(
            src_corpus, shards_dir, hold_chars=25555, excluded_hashes=set()
        )

    spec = replace(
        get_rung("tiny"),
        lr=float(args.lr),
        batch=int(args.batch),
        grad_clip=3.0,
        weight_decay=0.01,
        warmup_steps=30,
        target_chars=64 * int(args.batch) * int(args.schedule_steps),
    )

    ckpt_dir = Path(args.ckpt)
    fig_dir = Path(args.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)

    target_steps = int(args.steps)
    sched_steps = max(int(args.schedule_steps), target_steps)
    prompt = "Once upon a time, there was a little "
    p_ids = shards.encode(prompt, fallback=" ")

    # Train in 3 milestones (or resume cleanly) so we capture genuine evolving samples
    milestones = sorted({
        m for m in (max(1, sched_steps // 10), max(2, sched_steps // 2), target_steps)
        if m <= target_steps
    })
    samples_path = shards_dir / "progressive_samples.json"
    saved_samples: dict[str, str] = {}
    if samples_path.exists():
        saved_samples = json.loads(samples_path.read_text(encoding="utf-8"))

    res = None
    for m_step in milestones:
        res = train_rung(
            spec,
            shards,
            ckpt_dir=ckpt_dir,
            max_steps=m_step,
            schedule_steps=sched_steps,
            eval_every=max(25, sched_steps // 16),
            ckpt_every=max(50, sched_steps // 8),
            eval_windows=96,
            seed=0,
            backend=args.backend,
            resume=True,
            verbose=True,
        )
        ck_key = str(res.chars_seen)
        if ck_key not in saved_samples and res.step == m_step:
            s_ids = reference.sample(res.params, p_ids, 170, np.random.default_rng(7), temperature=0.75)
            saved_samples[ck_key] = prompt + shards.decode(s_ids)
            samples_path.write_text(json.dumps(saved_samples, indent=2) + "\n", encoding="utf-8")

    assert res is not None
    tr_mm = shards.open_train()
    ho_mm = shards.open_hold()
    Xte_all, Yte_all = make_eval_windows(ho_mm, spec.L, max_windows=None, stride=spec.L2)
    exact_full = reference.loss(res.params, Xte_all, Yte_all, start_pos=0)
    exact_tail = reference.tail_loss(res.params, Xte_all, Yte_all, L2=spec.L2)
    marks = {o: reference.ngram_loss(tr_mm, ho_mm, o, shards.vocab_size) for o in (1, 2, 3, 4)}

    # Audit 4 diverse generated continuations against the 229,855-char training shard
    audit_prompts = [
        "Once upon a time, there was a little ",
        "Lily and Tom went to the park to ",
        "One sunny morning, Mom said, \"",
        "The little dog found a shiny ",
    ]
    gen_stories = []
    for idx_p, pr in enumerate(audit_prompts):
        pids = shards.encode(pr, fallback=" ")
        gids = reference.sample(res.params, pids, 200, np.random.default_rng(100 + idx_p), temperature=0.75)
        gen_stories.append(pr + shards.decode(gids))
    audits = audit_samples(gen_stories, lambda s: shards.encode(s, fallback=" "), shards.decode, tr_mm)

    ordered_samples = sorted((int(k), v) for k, v in saved_samples.items())[-3:]
    prog_png = draw_training_progress(
        res.history,
        marks,
        ordered_samples,
        fig_dir / "smoke_progress.png",
        title=(
            f"bigbabytalk tiny ({spec.param_count(shards.vocab_size):,} params, NL={spec.NL}, L={spec.L}): "
            f"real TinyStories-297 90/10 receipt"
        ),
    )

    a2_specs = [LADDER_A["A2_1M4"], LADDER_A["A2_5M"], LADDER_A["A2_20M"], LADDER_A["A2_80M"]]
    a2_sizes = [s.param_count(96) for s in a2_specs]
    a2_preds = [s.predicted_nats for s in a2_specs]
    _, plan_fit = judge_a2(a2_sizes, a2_preds)
    plan_png = draw_ceiling_curve(
        a2_sizes,
        a2_preds,
        plan_fit,
        fig_dir / "ladder_a_plan.png",
        a3_point=(LADDER_A["A3"].param_count(96), LADDER_A["A3"].predicted_nats),
        a4_point=(LADDER_A["A4"].param_count(96), LADDER_A["A4"].predicted_nats),
    )

    receipt = {
        "rung": spec.name,
        "params": spec.param_count(shards.vocab_size),
        "vocab_size": shards.vocab_size,
        "train_chars": shards.train_chars,
        "hold_chars": shards.hold_chars,
        "leak_filter_verified_dropped": dropped_leak_test,
        "steps": res.step,
        "chars_seen": res.chars_seen,
        "weights_sha256": res.weights_sha256,
        "held_full_nats": exact_full,
        "held_full_bpc": nats_to_bpc(exact_full),
        "held_tail_nats": exact_tail,
        "held_tail_bpc": nats_to_bpc(exact_tail),
        "ngram_nats": {str(k): v for k, v in marks.items()},
        "max_longest_shared_run": max(a.longest_shared_run for a in audits),
        "mean_novel_16gram_fraction": float(np.mean([a.novel_16gram_fraction for a in audits])),
        "any_parrot": any(a.is_parrot for a in audits),
        "sample": gen_stories[0],
        "figures": [str(prog_png), str(plan_png)],
    }
    (shards_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bigbabytalk", description="Ladder A runner & verification harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Print Ladder A parameter, FLOP, cost, and predicted-loss table")
    p_plan.add_argument("--vocab-size", type=int, default=96)
    p_plan.set_defaults(func=cmd_plan)

    p_frz = sub.add_parser("freeze-exclusions", help="Freeze babytalk's 297 story SHA-256 hashes")
    p_frz.add_argument("--corpus", default=str(PARENT_BABYTALK_CORPUS))
    p_frz.add_argument("--out", default=str(DEFAULT_HASH_FILE))
    p_frz.set_defaults(func=cmd_freeze)

    p_prep = sub.add_parser("prepare", help="Normalize, deduplicate 297 leaks, and write uint8 memmap shards")
    p_prep.add_argument("--input", nargs="+", required=True)
    p_prep.add_argument("--out", required=True)
    p_prep.add_argument("--hold-chars", type=int, default=524_288)
    p_prep.set_defaults(func=cmd_prepare)

    p_tr = sub.add_parser("train", help="Train or resume a Ladder A rung")
    p_tr.add_argument("--rung", required=True, choices=list(LADDER_A))
    p_tr.add_argument("--shards", required=True)
    p_tr.add_argument("--ckpt", default=None)
    p_tr.add_argument("--max-steps", type=int, default=None)
    p_tr.add_argument("--eval-every", type=int, default=100)
    p_tr.add_argument("--ckpt-every", type=int, default=250)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--backend", default="auto", choices=["auto", "jax", "sel", "numpy"])
    p_tr.add_argument("--no-resume", action="store_true")
    p_tr.set_defaults(func=cmd_train)

    p_ver = sub.add_parser("verify", help="Verify a checkpoint by hash against NumPy forward, n-grams, and parrot LCS")
    p_ver.add_argument("--ckpt", required=True)
    p_ver.add_argument("--shards", required=True)
    p_ver.add_argument("--sha256", default=None)
    p_ver.add_argument("--eval-windows", type=int, default=128)
    p_ver.add_argument("--sample-chars", type=int, default=240)
    p_ver.set_defaults(func=cmd_verify)

    p_bl = sub.add_parser("blind-sheet", help="Generate anonymized blind human-evaluation sheet over blind_50.txt")
    p_bl.add_argument("--ckpts", nargs="+", required=True, help="LABEL=PATH pairs")
    p_bl.add_argument("--shards", required=True)
    p_bl.add_argument("--prompts", default=str(PACKAGE_ROOT / "prompts" / "blind_50.txt"))
    p_bl.add_argument("--out", required=True)
    p_bl.add_argument("--limit", type=int, default=50)
    p_bl.add_argument("--sample-chars", type=int, default=220)
    p_bl.add_argument("--seed", type=int, default=42)
    p_bl.set_defaults(func=cmd_blind_sheet)

    p_bn = sub.add_parser("bench", help="Run 'No hidden tax' SEL vs JAX forward parity and step-time check")
    p_bn.add_argument("--rung", default="tiny", choices=list(LADDER_A))
    p_bn.add_argument("--steps", type=int, default=10)
    p_bn.set_defaults(func=cmd_bench)

    p_sim = sub.add_parser("simulate-ladder", help="Run fast end-to-end simulation of the full bigbabytalk pipeline")
    p_sim.add_argument("--out", default=str(PACKAGE_ROOT / "artifacts" / "sim"))
    p_sim.add_argument("--backend", default="auto", choices=["auto", "jax", "numpy"])
    p_sim.set_defaults(func=cmd_simulate_ladder)

    p_rec = sub.add_parser("local-receipt", help="Train and verify the local TinyStories-297 empirical smoke receipt and figures")
    p_rec.add_argument("--corpus", default=str(PARENT_BABYTALK_CORPUS))
    p_rec.add_argument("--shards", default=str(PACKAGE_ROOT / "artifacts" / "local_ts297"))
    p_rec.add_argument("--ckpt", default=str(PACKAGE_ROOT / "checkpoints" / "tiny_local"))
    p_rec.add_argument("--figures", default=str(PACKAGE_ROOT / "figures"))
    p_rec.add_argument("--steps", type=int, default=500)
    p_rec.add_argument("--schedule-steps", type=int, default=500)
    p_rec.add_argument("--batch", type=int, default=16)
    p_rec.add_argument("--lr", type=float, default=6e-3)
    p_rec.add_argument("--backend", default="auto", choices=["auto", "jax", "numpy"])
    p_rec.set_defaults(func=cmd_local_receipt)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
