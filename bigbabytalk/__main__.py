"""Command-line interface for the bigbabytalk model family (`models/char.sel`,
`models/bpe.sel`, `models/taught.sel`).

Usage examples:
    python -m bigbabytalk models
    python -m bigbabytalk plan --model all
    python -m bigbabytalk prepare --model bpe --vocab-size 4096 --input /path/to/TinyStories.txt --out artifacts/ts_bpe
    python -m bigbabytalk train --model bpe --rung A0 --shards artifacts/ts_bpe --ckpt checkpoints/A0_bpe
    python -m bigbabytalk compile-metal --model bpe --rung tiny --shards artifacts/local_ts297_bpe --ckpt checkpoints/tiny_local_bpe --out artifacts/metal/bpe_tiny.metal
    python -m bigbabytalk verify --ckpt checkpoints/A0_bpe --shards artifacts/ts_bpe --sel2metal
    python -m bigbabytalk bench --model bpe --rung tiny
    python -m bigbabytalk simulate-ladder --model both --out artifacts/sim
    python -m bigbabytalk family-receipt --steps 850 --schedule-steps 850 --batch 24 --bpe-vocab 512
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from .checkpoint import load_checkpoint
from .corpus import (
    DEFAULT_HASH_FILE,
    PACKAGE_ROOT,
    PARENT_BABYTALK_CORPUS,
    filter_excluded_stories,
    freeze_babytalk_exclusions,
    load_excluded_hashes,
    load_sharded_corpus,
    make_eval_windows,
    prepare_sharded_corpus,
)
from .engine import bench_no_hidden_tax, train_rung
from .memorization import audit_samples
from .metal import DEFAULT_COMPILE_TARGET, compile_to_metal, eval_on_sel2metal
from .models import MODEL_FAMILY, TRAINABLE_MODELS, get_model
from .plots import draw_ceiling_curve, draw_family_comparison, draw_training_progress
from . import reference
from .rungs import LADDER_A, get_rung, nats_to_bpc
from .scaling import judge_a1, judge_a2, judge_a3_a4


def cmd_models(_args) -> int:
    print(f"{'model':<8} {'file':<18} {'shard':<8} {'tiny V':>7} {'ladder V':>9} {'ch/tok':>7}  summary")
    for name, m in MODEL_FAMILY.items():
        print(
            f"{name:<8} {'models/' + m.sel_filename:<18} {m.shard_dtype:<8} "
            f"{m.default_vocab_tiny:>7} {m.default_vocab_ladder:>9} "
            f"{m.default_chars_per_token:>7.2f}  {m.summary}"
        )
    return 0


def _print_plan_for_model(model_name: str, vocab_override: int | None, cpt_override: float | None) -> None:
    variant = get_model(model_name)
    v = int(vocab_override) if vocab_override is not None else variant.default_vocab_ladder
    cpt = float(cpt_override) if cpt_override is not None else variant.default_chars_per_token
    print(
        f"=== models/{variant.sel_filename} (V={v:,}, ~{cpt:.2f} chars/token, {variant.shard_dtype} shards) ==="
    )
    print(
        f"{'rung':<9} {'stage':<6} {'L tok':>6} {'eff ch':>7} {'DM':>4} {'NL':>3} {'NH':>3} "
        f"{'params':>12} {'steps':>8} {'H100 hr':>8} {'H100 $':>8} {'pred nats':>10} {'pred bpc':>9}"
    )
    for name, spec in LADDER_A.items():
        v_eff = (variant.default_vocab_tiny if (name == "tiny" and vocab_override is None) else v)
        info = spec.to_dict(v_eff, chars_per_token=cpt)
        print(
            f"{name:<9} {spec.stage:<6} {spec.L:>6} {info['effective_char_context']:>7} "
            f"{spec.DM:>4} {spec.NL:>3} {spec.NH:>3} {info['params']:>12,} "
            f"{info['steps']:>8,} {info['h100_hours']:>8.2f} ${info['h100_usd']:>7.2f} "
            f"{spec.predicted_nats:>10.3f} {nats_to_bpc(spec.predicted_nats):>9.3f}"
        )


def cmd_plan(args) -> int:
    models = list(TRAINABLE_MODELS) if args.model == "all" else [args.model]
    for idx, m in enumerate(models):
        if idx > 0:
            print()
        _print_plan_for_model(m, args.vocab_size, args.chars_per_token)
    return 0


def cmd_freeze(args) -> int:
    src = Path(args.corpus)
    out = Path(args.out)
    hashes = freeze_babytalk_exclusions(src, out)
    print(f"Froze {len(hashes)} unique babytalk story SHA-256 hashes -> {out}")
    return 0


def cmd_prepare(args) -> int:
    variant = get_model(args.model)
    v_bpe = int(args.vocab_size) if args.vocab_size is not None else variant.default_vocab_ladder
    shards = prepare_sharded_corpus(
        [Path(p) for p in args.input],
        Path(args.out),
        hold_chars=args.hold_chars,
        tokenizer=variant.tokenizer,
        bpe_vocab_size=v_bpe,
    )
    print(
        f"Prepared {shards.tokenizer} ({shards.token_dtype}) shards in {args.out}: "
        f"train={shards.train_chars:,} chars ({shards.train_tokens:,} tokens, "
        f"{shards.chars_per_token:.2f} chars/tok), hold={shards.hold_chars:,} chars "
        f"({shards.hold_tokens:,} tokens), vocab={shards.vocab_size}, "
        f"kept_stories={shards.kept_stories:,}, dropped_babytalk_leaks={shards.dropped_stories:,}"
    )
    return 0


def cmd_train(args) -> int:
    spec = get_rung(args.rung)
    if args.context is not None:
        if args.context < 2 or (args.context % 2) != 0:
            raise ValueError(f"--context L must be an even integer >= 2, got {args.context}")
        spec = replace(spec, L=int(args.context))
    corpus = load_sharded_corpus(Path(args.shards))
    res = train_rung(
        spec,
        corpus,
        model=args.model,
        ckpt_dir=Path(args.ckpt) if args.ckpt else None,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        ckpt_every=args.ckpt_every,
        seed=args.seed,
        backend=args.backend,
        resume=not args.no_resume,
        verbose=True,
    )
    print(
        f"Completed {res.model}/{res.rung} on {res.backend}: step={res.step}, "
        f"tokens_seen={res.tokens_seen:,}, chars_seen={res.chars_seen:,}, sha256={res.weights_sha256}"
    )
    return 0


def cmd_verify(args) -> int:
    st = load_checkpoint(Path(args.ckpt), expected_sha256=args.sha256)
    L = int(st.params["posenc0.P"].shape[0])
    L2 = L // 2
    corpus = load_sharded_corpus(Path(args.shards))
    ho_mm = corpus.open_hold()
    Xte, Yte = make_eval_windows(ho_mm, L, max_windows=args.eval_windows, stride=L2)
    clen = corpus.clen_vector

    tok_full, tok_tail = reference.both_losses(st.params, Xte, Yte, L2=L2)
    full_c_per_tok = float(clen[Yte].mean())
    tail_c_per_tok = float(clen[Yte[:, L2:]].mean())
    full_l = tok_full / max(1e-12, full_c_per_tok)
    tail_l = tok_tail / max(1e-12, tail_c_per_tok)

    print(
        f"Checkpoint {st.rung} ({corpus.tokenizer}, V={corpus.vocab_size}, "
        f"{corpus.chars_per_token:.2f} ch/tok) @ step {st.step} "
        f"(L={L}, sha256={st.weights_sha256[:16]}...)"
    )
    if corpus.tokenizer == "bpe":
        print(f"  NumPy independent token loss: full={tok_full:.6f}, tail={tok_tail:.6f} nats/token")
    print(f"  NumPy independent full loss: {full_l:.6f} nats/char ({nats_to_bpc(full_l):.4f} bpc)")
    print(f"  NumPy independent tail loss: {tail_l:.6f} nats/char ({nats_to_bpc(tail_l):.4f} bpc)")

    if getattr(args, "sel2metal", False):
        s2m = eval_on_sel2metal(
            model=corpus.tokenizer,
            params=st.params,
            Xte=Xte,
            Yte=Yte,
            vocab_size=corpus.vocab_size,
            clen=clen,
            sel2metal_backend=args.sel2metal_backend,
            binary=args.sel2metal_bin,
        )
        print(
            f"  sel2metal ({args.sel2metal_backend}) full={s2m['loss']:.6f} "
            f"(|diff|={abs(s2m['loss'] - full_l):.2e}), "
            f"tail={s2m['tail_loss']:.6f} (|diff|={abs(s2m['tail_loss'] - tail_l):.2e}) nats/char"
        )

    tr_chars = corpus.open_train_chars()
    ho_chars = corpus.open_hold_chars()
    ngram_cache_path = Path(args.shards) / "ngrams_hold.json"
    cached_ngrams: dict[str, float] | None = None
    if ngram_cache_path.exists():
        try:
            ng_obj = json.loads(ngram_cache_path.read_text(encoding="utf-8"))
            if (
                int(ng_obj.get("train_chars", -1)) == corpus.train_chars
                and int(ng_obj.get("hold_chars", -1)) == corpus.hold_chars
                and int(ng_obj.get("char_vocab_size", -1)) == corpus.char_vocab_size
            ):
                cached_ngrams = {str(k): float(v) for k, v in ng_obj["ngrams"].items()}
        except Exception:
            cached_ngrams = None
    if cached_ngrams is None:
        cached_ngrams = {}
        for order in (1, 2, 3, 4):
            cached_ngrams[str(order)] = reference.ngram_loss(
                tr_chars, ho_chars, order, corpus.char_vocab_size
            )
        try:
            ngram_cache_path.write_text(
                json.dumps(
                    {
                        "train_chars": corpus.train_chars,
                        "hold_chars": corpus.hold_chars,
                        "char_vocab_size": corpus.char_vocab_size,
                        "ngrams": cached_ngrams,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass
    for order in (1, 2, 3, 4):
        m_val = cached_ngrams[str(order)]
        print(f"  {order}-gram smoothed char baseline: {m_val:.6f} nats/char")

    rng = np.random.default_rng(0)
    prompt = "Once upon a time, "
    p_ids = corpus.encode(prompt, fallback=" ")
    cont = reference.sample_until_chars(
        st.params, p_ids, args.sample_chars, corpus.decode, rng, temperature=0.8
    )
    story = corpus.decode(p_ids) + cont
    rep = audit_samples(
        [story],
        lambda s: corpus.encode_chars(s, fallback=" "),
        corpus.decode_chars,
        tr_chars,
    )[0]
    print(
        f"  Anti-parrot check (char LCS): longest shared run = {rep.longest_shared_run} chars "
        f"(novel char 16-grams = {rep.novel_16gram_fraction:.1%}, parrot={rep.is_parrot})"
    )
    print(f"  Sample: {story[:180]!r}")
    return 0


def cmd_blind_sheet(args) -> int:
    """Generate a randomized blind human-reading markdown sheet + sealed key JSON."""
    default_shards = Path(args.shards) if args.shards else None
    prompts_path = Path(args.prompts)
    prompts = [
        ln.strip() for ln in prompts_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ][:args.limit]

    # Each entry may be LABEL=CKPT_PATH (uses --shards) or LABEL=CKPT_PATH:SHARDS_PATH
    # so char and bpe models can compete blind on the exact same sheet!
    models = {}
    corpora = {}
    for item in args.ckpts:
        label, _, rest = item.partition("=")
        if not rest:
            raise ValueError(f"Expected LABEL=CKPT[:SHARDS] in --ckpts, got {item!r}")
        ckpt_s, sep, shard_s = rest.partition(":")
        sh_path = Path(shard_s) if sep else default_shards
        if sh_path is None:
            raise ValueError(f"Provide --shards or LABEL=CKPT:SHARDS for {label!r}")
        models[label] = load_checkpoint(Path(ckpt_s)).params
        corpora[label] = load_sharded_corpus(sh_path)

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
            corp = corpora[lbl]
            p_ids = corp.encode(prompt, fallback=" ")
            continuation = reference.sample_until_chars(
                models[lbl], p_ids, args.sample_chars, corp.decode,
                np.random.default_rng(args.seed * 1000 + p_idx * 17 + opt_i),
                temperature=0.8,
            ).replace("\n", " ")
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
    if args.context is not None:
        if args.context < 2 or (args.context % 2) != 0:
            raise ValueError(f"--context L must be an even integer >= 2, got {args.context}")
        spec = replace(spec, L=int(args.context))
    res = bench_no_hidden_tax(spec, vocab_size=args.vocab_size, steps=args.steps, model=args.model)
    print(json.dumps(res, indent=2))
    return 0


def cmd_compile_metal(args) -> int:
    variant = get_model(args.model)
    tgt = args.target or DEFAULT_COMPILE_TARGET[variant.name]
    rung_arg: str | object = args.rung
    if args.context is not None:
        if args.context < 2 or (args.context % 2) != 0:
            raise ValueError(f"--context L must be an even integer >= 2, got {args.context}")
        rung_arg = replace(get_rung(args.rung), L=int(args.context))
    rung_label = (
        "talk_34k"
        if variant.name == "taught"
        else (f"{args.rung}_L{args.context}" if args.context is not None else args.rung)
    )
    out_path = (
        Path(args.out)
        if args.out
        else (PACKAGE_ROOT / "artifacts" / "metal" / f"{variant.name}_{rung_label}_{tgt}_{args.precision}.metal")
    )
    corpus = load_sharded_corpus(Path(args.shards)) if args.shards else None
    art = compile_to_metal(
        model=variant.name,
        rung=rung_arg,
        target=tgt,
        precision=args.precision,
        out_metal=out_path,
        corpus=corpus,
        ckpt_dir=Path(args.ckpt) if args.ckpt else None,
        vocab_size=args.vocab_size,
        teach_npz=Path(args.teach_npz) if args.teach_npz else None,
        via=args.via,
        seed=args.seed,
        eval_windows=args.eval_windows,
        emit_ir=not args.no_ir,
        export_data=not args.no_data,
        binary=args.sel2metal,
    )
    print(
        f"Compiled {art.sel_file} [{art.target}, {art.precision}] ({art.rung}, "
        f"V={art.vocab_size:,}, params={art.param_count:,}):\n"
        f"  shader:   {art.metal_path} ({art.metal_bytes:,} bytes, {art.kernel_count} Metal kernels, "
        f"sha256={art.metal_sha256[:16]}...)\n"
        + (f"  SSA IR:   {art.ir_path} ({art.ir_node_count:,} IR values)\n" if art.ir_path else "")
        + (f"  data npz: {art.data_path}\n" if art.data_path else "")
        + f"  manifest: {art.manifest_path}"
    )
    return 0


def _simulate_single_model(model_name: str, mixed_input: Path, hashes: set[str], out_dir: Path, backend: str) -> dict:
    variant = get_model(model_name)
    sh_dir = out_dir / f"shards_{model_name}"
    shards = prepare_sharded_corpus(
        mixed_input, sh_dir, hold_chars=2048, excluded_hashes=hashes,
        tokenizer=variant.tokenizer, bpe_vocab_size=320,
    )
    sim_spec = replace(
        get_rung("tiny"),
        L=24, DM=32, DK=8, NH=4, DH=64, NL=2,
        batch=8, warmup_steps=2, target_chars=24 * 8 * 8,
    )
    ckpt_dir = out_dir / f"ckpt_{model_name}"
    _ = train_rung(
        sim_spec, shards, model=model_name, ckpt_dir=ckpt_dir, max_steps=4,
        eval_every=2, ckpt_every=2, eval_windows=12, backend=backend, resume=False, verbose=False,
    )
    res = train_rung(
        sim_spec, shards, model=model_name, ckpt_dir=ckpt_dir, max_steps=8,
        eval_every=2, ckpt_every=2, eval_windows=12, backend=backend, resume=True, verbose=False,
    )
    tr_chars = shards.open_train_chars()
    ho_chars = shards.open_hold_chars()
    marks = {o: reference.ngram_loss(tr_chars, ho_chars, o, shards.char_vocab_size) for o in (1, 2, 3, 4)}
    p_ids = shards.encode("Once upon a time, ", fallback=" ")
    cont = reference.sample_until_chars(res.params, p_ids, 96, shards.decode, np.random.default_rng(0), temperature=0.8)
    sample_txt = "Once upon a time, " + cont
    parrot_rep = audit_samples(
        [sample_txt],
        lambda s: shards.encode_chars(s, fallback=" "),
        shards.decode_chars,
        tr_chars,
    )[0]
    return {
        "shards": shards,
        "res": res,
        "marks": marks,
        "sample_txt": sample_txt,
        "parrot": parrot_rep,
    }


def cmd_simulate_ladder(args) -> int:
    """End-to-end miniature simulation of the Ladder A software stack across
    `models/char.sel` and/or `models/bpe.sel`."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if PARENT_BABYTALK_CORPUS.exists():
        hashes = freeze_babytalk_exclusions(PARENT_BABYTALK_CORPUS, DEFAULT_HASH_FILE)
        raw_bt = PARENT_BABYTALK_CORPUS.read_text(encoding="utf-8")
        novel_stories = [
            f"Once upon a time, there was a brave little fox named Pip-{i}. "
            f"Pip loved counting shiny pebbles by the quiet river every morning. "
            f"On day {i + 1}, Pip shared three warm berries with his friend Owl, "
            f"and together they built a sturdy wooden bridge across the brook."
            for i in range(180)
        ]
        mixed_input = out_dir / "mixed_raw.txt"
        bt_sample = "\n\n".join(raw_bt.split("\n\n")[:5])
        mixed_input.write_text("\n\n".join(novel_stories) + "\n\n" + bt_sample, encoding="utf-8")
        expected_drops = 5
    else:
        hashes = set()
        novel_stories = [
            f"Once upon a time, a curious squirrel named Hazel-{i} planted acorns under the oak tree."
            for i in range(200)
        ]
        mixed_input = out_dir / "mixed_raw.txt"
        mixed_input.write_text("\n\n".join(novel_stories), encoding="utf-8")
        expected_drops = 0

    to_run = ["char", "bpe"] if args.model == "both" else [args.model]
    runs = {}
    for m_name in to_run:
        info = _simulate_single_model(m_name, mixed_input, hashes, out_dir, args.backend)
        if expected_drops:
            assert info["shards"].dropped_stories == expected_drops
        runs[m_name] = info
        res = info["res"]
        sh = info["shards"]
        print(
            f"[sim:{m_name}] V={sh.vocab_size} ({sh.chars_per_token:.2f} ch/tok), "
            f"dropped_leaks={sh.dropped_stories}, loss {res.history[0]['tail_loss']:.3f} -> "
            f"{res.history[-1]['tail_loss']:.3f} nats/char, "
            f"char_LCS={info['parrot'].longest_shared_run}"
        )

    primary = runs[to_run[-1]]
    v_a1 = judge_a1({128: 0.861, 256: 0.808, 512: 0.768, 1024: 0.761})
    a2_sizes = [1_365_696, 5_040_384, 19_608_064, 80_093_952]
    a2_losses = [0.732, 0.638, 0.561, 0.511]
    v_a2, fit = judge_a2(a2_sizes, a2_losses)
    v_a4 = judge_a3_a4(a2_rec_loss=0.511, a3_loss=0.472, a4_loss=0.466)
    print(f"[gates]\n  {v_a1.summary}\n  {v_a2.summary}\n  {v_a4.summary}")

    prog_png = draw_training_progress(
        primary["res"].history,
        primary["marks"],
        [(h["chars_seen"], primary["sample_txt"]) for h in primary["res"].history[:3]],
        out_dir / "sim_progress.png",
    )
    ceil_png = draw_ceiling_curve(
        a2_sizes, a2_losses, fit, out_dir / "sim_ceiling.png",
        a3_point=(80_093_952, 0.472), a4_point=(161_000_000, 0.466),
    )
    if "char" in runs and "bpe" in runs:
        bpe_sh = runs["bpe"]["shards"]
        fam_png = draw_family_comparison(
            runs["char"]["res"].history,
            runs["bpe"]["res"].history,
            runs["char"]["marks"],
            char_exact_tail=runs["char"]["res"].history[-1]["tail_loss"],
            bpe_exact_tail=runs["bpe"]["res"].history[-1]["tail_loss"],
            chars_per_token=bpe_sh.chars_per_token,
            bpe_vocab_size=bpe_sh.vocab_size,
            top_merges=bpe_sh.bpe.top_merged_tokens(14) if bpe_sh.bpe else [],
            char_sample=runs["char"]["sample_txt"],
            bpe_sample=runs["bpe"]["sample_txt"],
            out_png=out_dir / "sim_family.png",
        )
        print(f"[figures] {prog_png}, {ceil_png}, {fam_png}")
    else:
        print(f"[figures] {prog_png}, {ceil_png}")
    return 0


def _run_local_model_receipt(
    *,
    model_name: str,
    src_corpus: Path,
    shards_dir: Path,
    ckpt_dir: Path,
    steps: int,
    sched_steps: int,
    batch: int,
    lr: float,
    bpe_vocab: int,
    backend: str,
) -> dict:
    variant = get_model(model_name)
    if (shards_dir / "corpus.meta.json").exists():
        shards = load_sharded_corpus(shards_dir)
    else:
        shards = prepare_sharded_corpus(
            src_corpus,
            shards_dir,
            hold_chars=25555,
            excluded_hashes=set(),
            tokenizer=variant.tokenizer,
            bpe_vocab_size=bpe_vocab,
        )

    spec = replace(
        get_rung("tiny"),
        lr=float(lr),
        batch=int(batch),
        grad_clip=3.0,
        weight_decay=0.01,
        warmup_steps=30,
        target_chars=int(round(64 * int(batch) * int(sched_steps) * shards.chars_per_token)),
    )

    prompt = "Once upon a time, there was a little "
    p_ids = shards.encode(prompt, fallback=" ")
    milestones = sorted({
        m for m in (max(1, sched_steps // 10), max(2, sched_steps // 2), steps)
        if m <= steps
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
            model=model_name,
            ckpt_dir=ckpt_dir,
            max_steps=m_step,
            schedule_steps=sched_steps,
            eval_every=max(25, sched_steps // 16),
            ckpt_every=max(50, sched_steps // 8),
            eval_windows=96,
            seed=0,
            backend=backend,
            resume=True,
            verbose=True,
        )
        ck_key = str(res.chars_seen)
        if ck_key not in saved_samples and res.step == m_step:
            cont = reference.sample_until_chars(
                res.params, p_ids, 170, shards.decode, np.random.default_rng(7), temperature=0.75
            )
            saved_samples[ck_key] = prompt + cont
            samples_path.write_text(json.dumps(saved_samples, indent=2) + "\n", encoding="utf-8")

    assert res is not None
    ho_mm = shards.open_hold()
    Xte_all, Yte_all = make_eval_windows(ho_mm, spec.L, max_windows=None, stride=spec.L2)
    clen = shards.clen_vector
    tok_full = reference.loss(res.params, Xte_all, Yte_all, start_pos=0)
    tok_tail = reference.tail_loss(res.params, Xte_all, Yte_all, L2=spec.L2)
    exact_full = reference.char_loss(res.params, Xte_all, Yte_all, token_char_lengths=clen, start_pos=0)
    exact_tail = reference.char_tail_loss(res.params, Xte_all, Yte_all, token_char_lengths=clen, L2=spec.L2)

    tr_chars = shards.open_train_chars()
    ho_chars = shards.open_hold_chars()
    marks = {o: reference.ngram_loss(tr_chars, ho_chars, o, shards.char_vocab_size) for o in (1, 2, 3, 4)}

    audit_prompts = [
        "Once upon a time, there was a little ",
        "Lily and Tom went to the park to ",
        "One sunny morning, Mom said, \"",
        "The little dog found a shiny ",
    ]
    gen_stories = []
    for idx_p, pr in enumerate(audit_prompts):
        pids = shards.encode(pr, fallback=" ")
        cont = reference.sample_until_chars(
            res.params, pids, 200, shards.decode, np.random.default_rng(100 + idx_p), temperature=0.75
        )
        gen_stories.append(pr + cont)
    audits = audit_samples(
        gen_stories,
        lambda s: shards.encode_chars(s, fallback=" "),
        shards.decode_chars,
        tr_chars,
    )
    return {
        "model": model_name,
        "spec": spec,
        "shards": shards,
        "res": res,
        "saved_samples": saved_samples,
        "tok_full": tok_full,
        "tok_tail": tok_tail,
        "exact_full": exact_full,
        "exact_tail": exact_tail,
        "marks": marks,
        "gen_stories": gen_stories,
        "audits": audits,
    }


def cmd_local_receipt(args) -> int:
    src_corpus = Path(args.corpus)
    if not src_corpus.exists():
        raise FileNotFoundError(f"Corpus not found: {src_corpus}")

    frozen = load_excluded_hashes()
    _, kept_leak_test, dropped_leak_test = filter_excluded_stories(
        src_corpus.read_text(encoding="utf-8"), frozen
    )
    assert kept_leak_test == 0 and dropped_leak_test == 297, (
        f"Expected 297/297 frozen babytalk stories filtered, got dropped={dropped_leak_test}, kept={kept_leak_test}"
    )

    out = _run_local_model_receipt(
        model_name=args.model,
        src_corpus=src_corpus,
        shards_dir=Path(args.shards),
        ckpt_dir=Path(args.ckpt),
        steps=int(args.steps),
        sched_steps=max(int(args.schedule_steps), int(args.steps)),
        batch=int(args.batch),
        lr=float(args.lr),
        bpe_vocab=int(args.bpe_vocab),
        backend=args.backend,
    )
    spec = out["spec"]
    shards = out["shards"]
    res = out["res"]
    fig_dir = Path(args.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ordered_samples = sorted((int(k), v) for k, v in out["saved_samples"].items())[-3:]
    prog_name = "smoke_progress.png" if args.model == "char" else f"smoke_progress_{args.model}.png"
    prog_png = draw_training_progress(
        res.history,
        out["marks"],
        ordered_samples,
        fig_dir / prog_name,
        title=(
            f"bigbabytalk models/{args.model}.sel ({spec.param_count(shards.vocab_size):,} params, "
            f"V={shards.vocab_size}, {shards.chars_per_token:.2f} ch/tok): TinyStories-297 90/10 receipt"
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
        "model": args.model,
        "sel_file": f"models/{get_model(args.model).sel_filename}",
        "rung": spec.name,
        "params": spec.param_count(shards.vocab_size),
        "vocab_size": shards.vocab_size,
        "chars_per_token": shards.chars_per_token,
        "train_chars": shards.train_chars,
        "hold_chars": shards.hold_chars,
        "train_tokens": shards.train_tokens,
        "hold_tokens": shards.hold_tokens,
        "leak_filter_verified_dropped": dropped_leak_test,
        "steps": res.step,
        "tokens_seen": res.tokens_seen,
        "chars_seen": res.chars_seen,
        "weights_sha256": res.weights_sha256,
        "held_tok_full_nats": out["tok_full"],
        "held_tok_tail_nats": out["tok_tail"],
        "held_full_nats": out["exact_full"],
        "held_full_bpc": nats_to_bpc(out["exact_full"]),
        "held_tail_nats": out["exact_tail"],
        "held_tail_bpc": nats_to_bpc(out["exact_tail"]),
        "ngram_nats": {str(k): v for k, v in out["marks"].items()},
        "max_longest_shared_run": max(a.longest_shared_run for a in out["audits"]),
        "mean_novel_16gram_fraction": float(np.mean([a.novel_16gram_fraction for a in out["audits"]])),
        "any_parrot": any(a.is_parrot for a in out["audits"]),
        "sample": out["gen_stories"][0],
        "figures": [str(prog_png), str(plan_png)],
    }
    (Path(args.shards) / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


def cmd_family_receipt(args) -> int:
    """Head-to-head empirical comparison of `models/char.sel` and `models/bpe.sel`
    on the exact same TinyStories-297 90/10 split at matched optimizer steps."""
    src_corpus = Path(args.corpus)
    if not src_corpus.exists():
        raise FileNotFoundError(f"Corpus not found: {src_corpus}")

    steps = int(args.steps)
    sched = max(int(args.schedule_steps), steps)

    char_out = _run_local_model_receipt(
        model_name="char",
        src_corpus=src_corpus,
        shards_dir=Path(args.char_shards),
        ckpt_dir=Path(args.char_ckpt),
        steps=steps,
        sched_steps=sched,
        batch=int(args.batch),
        lr=float(args.lr),
        bpe_vocab=int(args.bpe_vocab),
        backend=args.backend,
    )
    bpe_out = _run_local_model_receipt(
        model_name="bpe",
        src_corpus=src_corpus,
        shards_dir=Path(args.bpe_shards),
        ckpt_dir=Path(args.bpe_ckpt),
        steps=steps,
        sched_steps=sched,
        batch=int(args.batch),
        lr=float(args.bpe_lr),
        bpe_vocab=int(args.bpe_vocab),
        backend=args.backend,
    )

    fig_dir = Path(args.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)
    bpe_sh = bpe_out["shards"]
    fam_png = draw_family_comparison(
        char_out["res"].history,
        bpe_out["res"].history,
        char_out["marks"],
        char_exact_tail=char_out["exact_tail"],
        bpe_exact_tail=bpe_out["exact_tail"],
        chars_per_token=bpe_sh.chars_per_token,
        bpe_vocab_size=bpe_sh.vocab_size,
        top_merges=bpe_sh.bpe.top_merged_tokens(16) if bpe_sh.bpe else [],
        char_sample=char_out["gen_stories"][0],
        bpe_sample=bpe_out["gen_stories"][0],
        out_png=fig_dir / "family_char_vs_bpe.png",
    )

    summary = {
        "steps": steps,
        "batch": int(args.batch),
        "window_L_tokens": 64,
        "char": {
            "sel_file": "models/char.sel",
            "vocab_size": char_out["shards"].vocab_size,
            "params": char_out["spec"].param_count(char_out["shards"].vocab_size),
            "chars_per_token": 1.0,
            "effective_context_chars": 64,
            "tokens_seen": char_out["res"].tokens_seen,
            "chars_seen": char_out["res"].chars_seen,
            "weights_sha256": char_out["res"].weights_sha256,
            "held_full_nats_per_char": char_out["exact_full"],
            "held_tail_nats_per_char": char_out["exact_tail"],
            "held_tail_bpc": nats_to_bpc(char_out["exact_tail"]),
            "max_longest_shared_char_run": max(a.longest_shared_run for a in char_out["audits"]),
            "mean_novel_char_16gram_fraction": float(np.mean([a.novel_16gram_fraction for a in char_out["audits"]])),
            "any_parrot": any(a.is_parrot for a in char_out["audits"]),
            "sample": char_out["gen_stories"][0],
        },
        "bpe": {
            "sel_file": "models/bpe.sel",
            "vocab_size": bpe_sh.vocab_size,
            "params": bpe_out["spec"].param_count(bpe_sh.vocab_size),
            "chars_per_token": bpe_sh.chars_per_token,
            "effective_context_chars": round(64 * bpe_sh.chars_per_token, 1),
            "train_tokens": bpe_sh.train_tokens,
            "hold_tokens": bpe_sh.hold_tokens,
            "tokens_seen": bpe_out["res"].tokens_seen,
            "chars_seen": bpe_out["res"].chars_seen,
            "weights_sha256": bpe_out["res"].weights_sha256,
            "held_tok_full_nats": bpe_out["tok_full"],
            "held_tok_tail_nats": bpe_out["tok_tail"],
            "held_full_nats_per_char": bpe_out["exact_full"],
            "held_tail_nats_per_char": bpe_out["exact_tail"],
            "held_tail_bpc": nats_to_bpc(bpe_out["exact_tail"]),
            "max_longest_shared_char_run": max(a.longest_shared_run for a in bpe_out["audits"]),
            "mean_novel_char_16gram_fraction": float(np.mean([a.novel_16gram_fraction for a in bpe_out["audits"]])),
            "any_parrot": any(a.is_parrot for a in bpe_out["audits"]),
            "top_merges": [tok for _, tok in (bpe_sh.bpe.top_merged_tokens(16) if bpe_sh.bpe else [])],
            "sample": bpe_out["gen_stories"][0],
        },
        "tail_gain_bpe_over_char_nats": char_out["exact_tail"] - bpe_out["exact_tail"],
        "tail_gain_bpe_over_char_bpc": nats_to_bpc(char_out["exact_tail"] - bpe_out["exact_tail"]),
        "figure": str(fam_png),
    }
    out_json = Path(args.bpe_shards) / "family_receipt.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bigbabytalk", description="Ladder A model family & verification harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mod = sub.add_parser("models", help="List the Selection Calculus model family in models/")
    p_mod.set_defaults(func=cmd_models)

    p_plan = sub.add_parser("plan", help="Print Ladder A parameter, FLOP, cost, and predicted-loss table")
    p_plan.add_argument("--model", default="all", choices=["char", "bpe", "all"])
    p_plan.add_argument("--vocab-size", type=int, default=None)
    p_plan.add_argument("--chars-per-token", type=float, default=None)
    p_plan.set_defaults(func=cmd_plan)

    p_frz = sub.add_parser("freeze-exclusions", help="Freeze babytalk's 297 story SHA-256 hashes")
    p_frz.add_argument("--corpus", default=str(PARENT_BABYTALK_CORPUS))
    p_frz.add_argument("--out", default=str(DEFAULT_HASH_FILE))
    p_frz.set_defaults(func=cmd_freeze)

    p_prep = sub.add_parser("prepare", help="Normalize, deduplicate 297 leaks, and write char (u8) or bpe (u16) shards")
    p_prep.add_argument("--model", default="char", choices=list(TRAINABLE_MODELS))
    p_prep.add_argument("--vocab-size", "--bpe-vocab", dest="vocab_size", type=int, default=None, help="Target BPE vocabulary size (default 4096)")
    p_prep.add_argument("--input", "--corpus", dest="input", nargs="+", required=True)
    p_prep.add_argument("--out", required=True)
    p_prep.add_argument("--hold-chars", type=int, default=524_288)
    p_prep.set_defaults(func=cmd_prepare)

    p_tr = sub.add_parser("train", help="Train or resume a Ladder A rung (models/char.sel or models/bpe.sel)")
    p_tr.add_argument("--model", default=None, choices=list(TRAINABLE_MODELS), help="Defaults to shard tokenizer")
    p_tr.add_argument("--rung", required=True, choices=list(LADDER_A))
    p_tr.add_argument("--shards", required=True)
    p_tr.add_argument("--ckpt", "--out", dest="ckpt", default=None)
    p_tr.add_argument("--context", type=int, default=None, help="Explicit context window L override (default: rung's L)")
    p_tr.add_argument("--max-steps", type=int, default=None)
    backend_choices = [
        "auto",
        "jax",
        "sel2metal",
        "sel2metal-f32",
        "sel2metal-df64",
        "sel2metal-cuda-tc",
        "sel2metal-cuda-f32",
        "sel2metal-cuda-df64",
        "sel2metal-cuda-f64",
        "sel2metal-cpu",
        "sel",
        "numpy",
    ]
    p_tr.add_argument("--eval-every", type=int, default=100)
    p_tr.add_argument("--ckpt-every", type=int, default=250)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--backend", default="auto", choices=backend_choices)
    p_tr.add_argument("--no-resume", action="store_true")
    p_tr.set_defaults(func=cmd_train)

    p_cm = sub.add_parser(
        "compile-metal",
        help="Compile models/{char,bpe,taught}.sel to standalone Apple Silicon Metal (.metal) + SSA IR",
    )
    p_cm.add_argument("--model", default="char", choices=list(MODEL_FAMILY))
    p_cm.add_argument("--rung", default="tiny", choices=list(LADDER_A))
    p_cm.add_argument("--context", type=int, default=None, help="Explicit context window L override (default: rung's L)")
    p_cm.add_argument("--target", default=None, help="SEL target (default: fit for char/bpe, taught for taught)")
    p_cm.add_argument("--precision", default="f32", choices=["f32", "df64"])
    p_cm.add_argument("--shards", default=None, help="Optional sharded corpus directory")
    p_cm.add_argument("--ckpt", default=None, help="Optional checkpoint directory to bake/warm-start weights")
    p_cm.add_argument("--teach-npz", default=None, help="Optional teacher soft-targets .npz for taught.sel")
    p_cm.add_argument("--vocab-size", type=int, default=None)
    p_cm.add_argument("--via", default=None, help="Optional SEL strategy override")
    p_cm.add_argument("--seed", type=int, default=0)
    p_cm.add_argument("--eval-windows", type=int, default=32)
    p_cm.add_argument("-o", "--out", default=None, help="Output .metal shader path")
    p_cm.add_argument("--no-ir", action="store_true", help="Skip writing companion .ir.txt")
    p_cm.add_argument("--no-data", action="store_true", help="Skip writing companion .data.npz")
    p_cm.add_argument("--sel2metal", default=None, help="Explicit path to sel2metal binary or repo")
    p_cm.set_defaults(func=cmd_compile_metal)

    p_ver = sub.add_parser("verify", help="Verify a char or bpe checkpoint by hash against NumPy, sel2metal, n-grams, and parrot LCS")
    p_ver.add_argument("--ckpt", required=True)
    p_ver.add_argument("--shards", required=True)
    p_ver.add_argument("--sha256", default=None)
    p_ver.add_argument("--eval-windows", type=int, default=128)
    p_ver.add_argument("--sample-chars", type=int, default=240)
    p_ver.add_argument("--sel2metal", action="store_true", help="Cross-verify checkpoint loss via native sel2metal")
    p_ver.add_argument(
        "--sel2metal-backend",
        default="auto",
        choices=["auto", "metal-f32", "metal-df64", "cuda-tc", "cuda-f32", "cuda-df64", "cuda-f64", "cpu"],
    )
    p_ver.add_argument("--sel2metal-bin", default=None)
    p_ver.set_defaults(func=cmd_verify)

    p_bl = sub.add_parser("blind-sheet", help="Generate anonymized blind human-evaluation sheet over blind_50.txt")
    p_bl.add_argument("--ckpts", nargs="+", required=True, help="LABEL=CKPT or LABEL=CKPT:SHARDS pairs")
    p_bl.add_argument("--shards", default=None)
    p_bl.add_argument("--prompts", default=str(PACKAGE_ROOT / "prompts" / "blind_50.txt"))
    p_bl.add_argument("--out", required=True)
    p_bl.add_argument("--limit", type=int, default=50)
    p_bl.add_argument("--sample-chars", type=int, default=220)
    p_bl.add_argument("--seed", type=int, default=42)
    p_bl.set_defaults(func=cmd_blind_sheet)

    p_bn = sub.add_parser("bench", help="Run 'No hidden tax' sel2metal / SEL / JAX / NumPy parity check for char or bpe")
    p_bn.add_argument("--model", default="char", choices=list(TRAINABLE_MODELS))
    p_bn.add_argument("--rung", default="tiny", choices=list(LADDER_A))
    p_bn.add_argument("--context", type=int, default=None, help="Explicit context window L override (default: rung's L)")
    p_bn.add_argument("--vocab-size", type=int, default=None)
    p_bn.add_argument("--steps", type=int, default=10)
    p_bn.set_defaults(func=cmd_bench)

    sim_backends = [
        "auto",
        "jax",
        "sel2metal",
        "sel2metal-f32",
        "sel2metal-df64",
        "sel2metal-cuda-tc",
        "sel2metal-cuda-f32",
        "sel2metal-cuda-df64",
        "sel2metal-cuda-f64",
        "sel2metal-cpu",
        "numpy",
    ]
    p_sim = sub.add_parser("simulate-ladder", help="Run fast end-to-end simulation across char and/or bpe babies")
    p_sim.add_argument("--model", default="both", choices=["char", "bpe", "both"])
    p_sim.add_argument("--out", default=str(PACKAGE_ROOT / "artifacts" / "sim"))
    p_sim.add_argument("--backend", default="auto", choices=sim_backends)
    p_sim.set_defaults(func=cmd_simulate_ladder)

    p_rec = sub.add_parser("local-receipt", help="Train and verify a local TinyStories-297 empirical smoke receipt")
    p_rec.add_argument("--model", default="char", choices=list(TRAINABLE_MODELS))
    p_rec.add_argument("--bpe-vocab", type=int, default=512)
    p_rec.add_argument("--corpus", default=str(PARENT_BABYTALK_CORPUS))
    p_rec.add_argument("--shards", default=str(PACKAGE_ROOT / "artifacts" / "local_ts297"))
    p_rec.add_argument("--ckpt", default=str(PACKAGE_ROOT / "checkpoints" / "tiny_local"))
    p_rec.add_argument("--figures", default=str(PACKAGE_ROOT / "figures"))
    p_rec.add_argument("--steps", type=int, default=850)
    p_rec.add_argument("--schedule-steps", type=int, default=850)
    p_rec.add_argument("--batch", type=int, default=24)
    p_rec.add_argument("--lr", type=float, default=8e-3)
    p_rec.add_argument("--backend", default="auto", choices=sim_backends)
    p_rec.set_defaults(func=cmd_local_receipt)

    p_fam = sub.add_parser("family-receipt", help="Head-to-head empirical receipt comparing models/char.sel vs models/bpe.sel")
    p_fam.add_argument("--corpus", default=str(PARENT_BABYTALK_CORPUS))
    p_fam.add_argument("--char-shards", default=str(PACKAGE_ROOT / "artifacts" / "local_ts297"))
    p_fam.add_argument("--char-ckpt", default=str(PACKAGE_ROOT / "checkpoints" / "tiny_local"))
    p_fam.add_argument("--bpe-shards", default=str(PACKAGE_ROOT / "artifacts" / "local_ts297_bpe"))
    p_fam.add_argument("--bpe-ckpt", default=str(PACKAGE_ROOT / "checkpoints" / "tiny_local_bpe"))
    p_fam.add_argument("--figures", default=str(PACKAGE_ROOT / "figures"))
    p_fam.add_argument("--bpe-vocab", type=int, default=512)
    p_fam.add_argument("--steps", type=int, default=850)
    p_fam.add_argument("--schedule-steps", type=int, default=850)
    p_fam.add_argument("--batch", type=int, default=24)
    p_fam.add_argument("--lr", type=float, default=8e-3)
    p_fam.add_argument("--bpe-lr", type=float, default=6e-3)
    p_fam.add_argument("--backend", default="auto", choices=sim_backends)
    p_fam.set_defaults(func=cmd_family_receipt)

    from .chat import (
        CHAT_PRESETS,
        load_chat_bundle,
        normalize_corpus_tier,
        run_chat_repl,
        train_r2_08_for_chat,
    )

    def _cmd_chat(args) -> int:
        if args.ckpt is not None:
            ckpt_dir = Path(args.ckpt)
        elif normalize_corpus_tier(args.corpus) == "train":
            ckpt_dir = PACKAGE_ROOT / "checkpoints" / "chat_r2_08_train"
        else:
            ckpt_dir = PACKAGE_ROOT / "checkpoints" / "chat_r2_08"

        prefer_best = not bool(getattr(args, "use_latest", False))
        if args.chat_only:
            params, bpe, meta = load_chat_bundle(
                ckpt_dir,
                bpe_override=Path(args.bpe) if args.bpe else None,
                prefer_best=prefer_best,
            )
            ctx = int(args.context) if args.context else int(meta.get("L", 192))
            run_chat_repl(
                params,
                bpe,
                context_tokens=ctx,
                meta=meta,
                temperature=args.temp,
                top_p=args.top_p,
                repetition_penalty=args.rep_penalty,
                max_new_tokens=args.max_tokens,
            )
            return 0
        summary, ws, spec, params = train_r2_08_for_chat(
            preset_name=args.preset,
            minutes=args.minutes,
            max_steps=args.steps,
            ckpt_dir=ckpt_dir,
            work_dir=Path(args.work_dir),
            explicit_input=args.input,
            corpus_tier=args.corpus,
            max_mb=args.max_mb,
            backend=args.backend,
            sel2metal_bin=args.sel2metal,
            vocab_override=args.vocab_size,
            batch_override=args.batch,
            lr_override=args.lr,
            context_override=args.context,
            sample_every_chunks=args.sample_every,
            resume=not args.no_resume,
            prefer_best=prefer_best,
            seed=args.seed,
        )
        if not args.no_chat:
            run_chat_repl(
                params,
                ws.bpe,
                context_tokens=spec.L,
                meta={
                    "step": summary.step,
                    "test_tail_nats_per_char": summary.test_tail_nats_per_char,
                    "test_tail_bpc": summary.test_tail_bpc,
                    "L": spec.L,
                },
                temperature=args.temp,
                top_p=args.top_p,
                repetition_penalty=args.rep_penalty,
                max_new_tokens=args.max_tokens,
            )
        return 0

    p_ch = sub.add_parser(
        "chat",
        help="Train top variant r2_08 (ALiBi + RMSNorm + SwiGLU) for --minutes 60 and chat interactively",
    )
    p_ch.add_argument("--preset", choices=tuple(CHAT_PRESETS.keys()), default="medium")
    p_ch.add_argument(
        "--corpus",
        choices=(
            "valid",
            "train",
            "full",
            "oasst2",
            "simplewiki",
            "instruct",
            "standard_ebooks",
            "plays",
            "drama",
            "standard_ebooks_all",
            "plays_all",
        ),
        default="valid",
    )
    p_ch.add_argument("--max-mb", type=float, default=None)
    p_ch.add_argument("--minutes", type=float, default=60.0)
    p_ch.add_argument("--steps", type=int, default=None)
    p_ch.add_argument("--backend", default="auto")
    p_ch.add_argument("--input", default=None)
    p_ch.add_argument("--work-dir", default=str(PACKAGE_ROOT / "artifacts" / "chat_r2_08"))
    p_ch.add_argument("--ckpt", default=None)
    p_ch.add_argument("--vocab-size", type=int, default=None)
    p_ch.add_argument("--context", type=int, default=None)
    p_ch.add_argument("--batch", type=int, default=None)
    p_ch.add_argument("--lr", type=float, default=None)
    p_ch.add_argument("--seed", type=int, default=0)
    p_ch.add_argument("--sel2metal", default=None)
    p_ch.add_argument("--no-resume", action="store_true")
    p_ch.add_argument("--use-latest", action="store_true")
    p_ch.add_argument("--chat-only", action="store_true")
    p_ch.add_argument("--no-chat", action="store_true")
    p_ch.add_argument("--bpe", default=None)
    p_ch.add_argument("--temp", type=float, default=0.72)
    p_ch.add_argument("--top-p", type=float, default=0.90)
    p_ch.add_argument("--rep-penalty", type=float, default=1.12)
    p_ch.add_argument("--max-tokens", type=int, default=220)
    p_ch.add_argument("--sample-every", type=int, default=3)
    p_ch.set_defaults(func=_cmd_chat)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
