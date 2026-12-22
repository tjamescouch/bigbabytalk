#!/usr/bin/env python3
"""Train `bigbabytalk`'s #1 prototyping variant (`r2_08`: ALiBi + RMSNorm + SwiGLU)
for a wall-clock budget (`--minutes 60` default) and drop directly into an
interactive streaming chat REPL.

Corpus scale options:
  - `--corpus valid` (default): 22.5 MB `TinyStoriesV2-GPT4-valid.txt` (~27.6k stories)
  - `--corpus train --max-mb 400`: streams first 400 MB of `TinyStoriesV2-GPT4-train.txt`
    (~490k stories, ~2.5-3 passes in 1 hour on M3 Ultra Metal)
  - `--corpus train` (or `--corpus full`): full 2.23 GB `TinyStoriesV2-GPT4-train.txt`
    (~2.7M stories, strictly < 1 single pass in 1 hour)
  - `--input /path/to/text.txt`: any custom local text corpus

Examples:
  python3 experiments/train_and_chat.py --minutes 60
  python3 experiments/train_and_chat.py --corpus train --max-mb 400 --minutes 60
  python3 experiments/train_and_chat.py --corpus full --minutes 60
  python3 experiments/train_and_chat.py --chat-only --ckpt checkpoints/chat_r2_08
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk.chat import (  # noqa: E402
    CHAT_PRESETS,
    load_chat_bundle,
    normalize_corpus_tier,
    run_chat_repl,
    train_r2_08_for_chat,
)


def build_chat_argparser(prog: str | None = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Train r2_08 (ALiBi + RMSNorm + SwiGLU) for an hour and chat interactively",
    )
    ap.add_argument(
        "--preset",
        choices=tuple(CHAT_PRESETS.keys()),
        default="medium",
        help=(
            "Model size preset: medium (default, 2.17M, L=192), a0 (1.72M, L=128), "
            "large (4.20M, L=256), xlarge (12.2M, L=256), xxlarge (29.4M, L=256, V=4096), "
            "ultra (54.4M, L=256, V=4096), max (70.0M, L=256, V=4096, ~47 GB Metal peak), or tiny (165K)"
        ),
    )
    ap.add_argument(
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
        help=(
            "Corpus: 'valid' (22.5 MB TinyStories), 'train'/'full' (2.23 GB TinyStories), "
            "'plays'/'drama'/'standard_ebooks' (100%% human CC0-1.0 Standard Ebooks prose plays), "
            "'plays_all'/'standard_ebooks_all' (CC0-1.0 prose + verse plays), "
            "'oasst2' (human multi-turn Q&A, Apache-2.0), or 'simplewiki'/'instruct' (CC-BY-SA + Apache-2.0)"
        ),
    )
    ap.add_argument(
        "--max-mb",
        type=float,
        default=None,
        help="Optional size cap in MB (e.g. '--corpus train --max-mb 400' streams 400 MB via HTTP Range for ~3 passes/hr)",
    )
    ap.add_argument(
        "--minutes",
        type=float,
        default=60.0,
        help="Total training wall-clock time in minutes (default: 60.0; 80%% pretrain + 20%% native chat SFT on dialogue corpora, or 100%% pretrain + cosine cooldown on raw prose)",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional explicit step budget override (if omitted, steps auto-calibrate to --minutes)",
    )
    ap.add_argument(
        "--backend",
        default="auto",
        help="Compute backend: auto (default: metal-f32 on Apple GPU, CUDA/JAX on Linux GPU), metal-f32, torch, jax, or cpu",
    )
    ap.add_argument(
        "--input",
        default=None,
        help="Optional path to custom local text corpus (overrides --corpus)",
    )
    ap.add_argument(
        "--work-dir",
        default=str(REPO_ROOT / "artifacts" / "chat_r2_08"),
        help="Directory for cached BPE & pretrain/chat-SFT token shards",
    )
    ap.add_argument(
        "--ckpt",
        default=None,
        help="Checkpoint directory (defaults to checkpoints/chat_r2_08 for valid, checkpoints/chat_r2_08_train for train/full)",
    )
    ap.add_argument("--vocab-size", type=int, default=None, help="Override BPE vocabulary size")
    ap.add_argument("--context", type=int, default=None, help="Override context window L (in BPE tokens)")
    ap.add_argument("--batch", type=int, default=None, help="Override minibatch size")
    ap.add_argument("--lr", type=float, default=None, help="Override peak learning rate")
    ap.add_argument(
        "--max-ram-frac",
        type=float,
        default=0.55,
        help="Max fraction of physical RAM allowed for sel2metal Metal buffers (default: 0.55; auto-clamps batch to prevent macOS IOGPU freezes)",
    )
    ap.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    ap.add_argument("--sel2metal", default=None, help="Explicit path to sel2metal binary")
    ap.add_argument("--no-resume", action="store_true", help="Train from scratch even if --ckpt exists")
    ap.add_argument(
        "--use-latest",
        action="store_true",
        help="Evaluate and open the REPL on the final step instead of the lowest-val best checkpoint",
    )
    ap.add_argument(
        "--chat-only",
        action="store_true",
        help="Skip training and open the interactive streaming chat REPL directly from --ckpt",
    )
    ap.add_argument(
        "--no-chat",
        action="store_true",
        help="Run training & test evaluation without entering the interactive REPL afterward",
    )
    ap.add_argument("--bpe", default=None, help="Optional explicit path to bpe.json for --chat-only")
    ap.add_argument("--temp", type=float, default=0.72, help="Initial chat sampling temperature (default: 0.72)")
    ap.add_argument("--top-p", type=float, default=0.90, help="Initial chat nucleus top_p (default: 0.90)")
    ap.add_argument("--rep-penalty", type=float, default=1.12, help="Repetition penalty (default: 1.12)")
    ap.add_argument("--max-tokens", type=int, default=220, help="Max generated tokens per reply (default: 220)")
    ap.add_argument(
        "--sample-every",
        type=int,
        default=3,
        help="Print a live Baby sample reply every N chunks during training (default: 3; 0 to disable)",
    )
    ap.add_argument(
        "--continual-rl",
        action="store_true",
        help="Enable continual Predictive-Sentiment GRPO (models/grpo.sel) during interactive dialogue chat",
    )
    ap.add_argument(
        "--rl-group-size",
        type=int,
        default=6,
        help="GRPO rollout group size G for Baby replies and predicted User continuations (default: 6)",
    )
    ap.add_argument(
        "--rl-lr",
        type=float,
        default=8.0e-5,
        help="Online continual GRPO Adam learning rate (default: 8e-5)",
    )
    ap.add_argument(
        "--rl-steps",
        type=int,
        default=4,
        help="Adam steps per online continual GRPO micro-chunk update (default: 4)",
    )
    ap.add_argument(
        "--rl-update-every",
        type=int,
        default=2,
        help="Run an online GRPO micro-chunk every N scored dialogue turns (default: 2)",
    )
    ap.add_argument(
        "--rl-kl-beta",
        type=float,
        default=0.04,
        help="Schulman reverse-KL penalty coefficient against frozen base checkpoint (default: 0.04)",
    )
    ap.add_argument(
        "--rl-sft-alpha",
        type=float,
        default=0.50,
        help="Human-dialogue SFT anchor replay weight in models/grpo.sel (default: 0.50)",
    )
    ap.add_argument(
        "--rl-max-val-drop",
        type=float,
        default=0.035,
        help="Max allowed held-out validation degradation (nats/char) before automatic rollback (default: 0.035)",
    )
    ap.add_argument(
        "--rl-deadzone",
        type=float,
        default=0.15,
        help="Neutral sentiment deadzone |s| < tau where policy advantages are zeroed (default: 0.15)",
    )
    ap.add_argument(
        "--rl-ema-alpha",
        type=float,
        default=0.22,
        help="Per-user adaptive sentiment EMA smoothing factor (default: 0.22; 0 to disable)",
    )
    ap.add_argument(
        "--rl-no-ema",
        action="store_true",
        help="Disable per-user adaptive sentiment EMA baseline centering",
    )
    return ap


def resolve_default_ckpt(ckpt_arg: str | None, corpus_arg: str) -> Path:
    if ckpt_arg is not None:
        return Path(ckpt_arg)
    tier = normalize_corpus_tier(corpus_arg)
    if tier == "valid":
        return REPO_ROOT / "checkpoints" / "chat_r2_08"
    return REPO_ROOT / "checkpoints" / f"chat_r2_08_{tier}"


def _build_rl_cfg_from_args(args: argparse.Namespace):
    if not getattr(args, "continual_rl", False):
        return None
    from bigbabytalk.continual_rl import ContinualRLConfig
    from bigbabytalk.grpo import GRPOConfig

    return ContinualRLConfig(
        group_size=int(args.rl_group_size),
        lr=float(args.rl_lr),
        steps_per_update=int(args.rl_steps),
        update_every_turns=int(args.rl_update_every),
        max_val_degradation_nats=float(args.rl_max_val_drop),
        sentiment_deadzone=float(args.rl_deadzone),
        enable_sentiment_ema=(not bool(args.rl_no_ema)) and float(args.rl_ema_alpha) > 0.0,
        sentiment_ema_alpha=float(args.rl_ema_alpha),
        grpo=GRPOConfig(
            eps=0.20,
            beta=float(args.rl_kl_beta),
            alpha_sft=float(args.rl_sft_alpha),
        ),
    )


def run_from_args(args: argparse.Namespace) -> int:
    ckpt_dir = resolve_default_ckpt(args.ckpt, args.corpus)
    rl_cfg = _build_rl_cfg_from_args(args)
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
            continual_rl=bool(args.continual_rl),
            continual_rl_cfg=rl_cfg,
            ckpt_dir=ckpt_dir,
            rl_backend=args.backend,
            sel2metal_bin=args.sel2metal,
            seed=args.seed,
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
        max_ram_fraction=args.max_ram_frac,
        sample_every_chunks=args.sample_every,
        resume=not args.no_resume,
        prefer_best=prefer_best,
        seed=args.seed,
    )

    if args.no_chat:
        return 0

    meta = {
        "step": summary.step,
        "test_tail_nats_per_char": summary.test_tail_nats_per_char,
        "test_tail_bpc": summary.test_tail_bpc,
        "L": spec.L,
        "has_chat_sft": ws.has_chat_sft,
        "shards_dir": str(ws.work_dir),
    }
    run_chat_repl(
        params,
        ws.bpe,
        context_tokens=spec.L,
        meta=meta,
        temperature=args.temp,
        top_p=args.top_p,
        repetition_penalty=args.rep_penalty,
        max_new_tokens=args.max_tokens,
        continual_rl=bool(args.continual_rl),
        continual_rl_cfg=rl_cfg,
        ckpt_dir=ckpt_dir,
        rl_backend=args.backend,
        sel2metal_bin=args.sel2metal,
        seed=args.seed,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = build_chat_argparser()
    args = ap.parse_args(argv)
    return run_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
