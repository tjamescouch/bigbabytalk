#!/usr/bin/env python3
"""Fetch and pre-shard larger TinyStories corpora (`TinyStoriesV2-GPT4-train.txt`,
up to the full 2.23 GB / ~2.7M-story split) for low-epoch or strictly single-pass
`bigbabytalk` training runs.

Safe to run concurrently while another `train_and_chat.py` session is active:
writes to collision-free cache files (`~/.cache/sel/tinystories_train*.txt`) and
separate shard directories (`artifacts/chat_r2_08/shards_train*_v1024/`).

Examples:
  python3 experiments/fetch_tinystories.py --max-mb 400
  python3 experiments/fetch_tinystories.py --full
  python3 experiments/fetch_tinystories.py --full --ladder-shards artifacts/ts_bpe_full
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk.chat import (  # noqa: E402
    ensure_tinystories_file,
    prepare_chat_workspace,
)
from bigbabytalk.corpus import prepare_sharded_corpus  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Download and pre-shard TinyStoriesV2-GPT4-train.txt (slice or full 2.23 GB)"
    )
    ap.add_argument(
        "--corpus",
        choices=(
            "train",
            "full",
            "valid",
            "oasst2",
            "simplewiki",
            "instruct",
            "standard_ebooks",
            "plays",
            "drama",
            "standard_ebooks_all",
            "plays_all",
        ),
        default="train",
        help=(
            "Corpus to fetch into ~/.cache/sel: 'train'/'full' (2.23 GB TinyStories), 'valid' (22.5 MB), "
            "'plays'/'drama'/'standard_ebooks' (CC0-1.0 Standard Ebooks prose plays), "
            "'plays_all'/'standard_ebooks_all' (CC0-1.0 prose + verse plays), "
            "'oasst2' (Apache-2.0), or 'simplewiki'/'instruct' (SimpleWiki + OASST2 + Dolly-15k)"
        ),
    )
    ap.add_argument(
        "--max-mb",
        type=float,
        default=400.0,
        help="Size cap in MB for fast HTTP Range download & sharding (default: 400 MB ~= 490k stories, ~2.5 passes/hr on M3 Ultra; pass --full for all 2,228 MB)",
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help="Download and verify the entire 2.23 GB TinyStoriesV2-GPT4-train.txt (SHA-256 verified, < 1 pass/hr)",
    )
    ap.add_argument(
        "--input",
        default=None,
        help="Optional existing local text file to shard instead of downloading",
    )
    ap.add_argument(
        "--vocab-size",
        type=int,
        default=1024,
        help="BPE vocabulary size for chat shards (default: 1024; use 2048 for --preset large/xlarge)",
    )
    ap.add_argument(
        "--work-dir",
        default=str(REPO_ROOT / "artifacts" / "chat_r2_08"),
        help="Chat workspace directory where shards_train*_v<V>/ will be cached",
    )
    ap.add_argument(
        "--download-only",
        action="store_true",
        help="Only download/verify the raw text file in ~/.cache/sel without building BPE shards yet",
    )
    ap.add_argument(
        "--ladder-shards",
        default=None,
        help="Optional output directory to also build standard Ladder A shards (for `python -m bigbabytalk train`)",
    )
    ap.add_argument(
        "--ladder-model",
        choices=("bpe", "char"),
        default="bpe",
        help="Tokenizer mode if --ladder-shards is requested (default: bpe)",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from bigbabytalk.instruct_corpora import ensure_instruct_raw_files, is_instruct_corpus_tier

    is_inst = (args.input is None) and is_instruct_corpus_tier(args.corpus)
    if is_inst:
        no_cap_tiers = ("oasst2", "standard_ebooks", "plays", "drama", "standard_ebooks_all", "plays_all")
        eff_max_mb = None if (args.full or args.corpus in no_cap_tiers) else args.max_mb
        raw_map = ensure_instruct_raw_files(args.corpus, max_mb=eff_max_mb)
        for k, rp in raw_map.items():
            print(f"[fetch] {k} ready in cache (not in git): {rp} ({rp.stat().st_size / 1e6:,.1f} MB)", flush=True)
        raw_path = next(iter(raw_map.values()))
    else:
        eff_max_mb = None if (args.full or args.corpus == "valid") else args.max_mb
        raw_path = ensure_tinystories_file(
            args.input,
            corpus_tier=args.corpus,
            max_mb=eff_max_mb,
        )
        size_mb = raw_path.stat().st_size / 1e6
        print(f"[fetch] raw text ready: {raw_path} ({size_mb:,.1f} MB)", flush=True)

    if args.download_only:
        return 0

    ws = prepare_chat_workspace(
        work_dir=Path(args.work_dir),
        vocab_size=args.vocab_size,
        explicit_input=args.input,
        corpus_tier=args.corpus,
        max_mb=eff_max_mb,
        seed=args.seed,
    )

    # Estimate passes for a 60-minute M3 Ultra medium run (~1.1B chars/hr at ~55 ms/step)
    est_hour_chars = 1_100_000_000.0
    est_passes = est_hour_chars / max(1.0, float(ws.train_chars))
    print(
        f"\n[ready] {ws.kept_stories:,} stories sharded -> {ws.work_dir}\n"
        f"        train={ws.train_chars / 1e6:,.1f} MB ({ws.train_tokens:,} BPE tokens @ {ws.chars_per_token:.2f} chars/tok)\n"
        f"        60-min M3 Ultra pass estimate (~1.1B chars/hr): ~{est_passes:.2f}x passes over training split",
        flush=True,
    )

    if args.ladder_shards:
        l_out = Path(args.ladder_shards)
        print(f"\n[ladder] preparing Ladder A ({args.ladder_model}) shards -> {l_out} ...", flush=True)
        sh = prepare_sharded_corpus(
            raw_path,
            l_out,
            tokenizer=args.ladder_model,
            bpe_vocab_size=max(args.vocab_size, 4096) if args.ladder_model == "bpe" else 256,
        )
        print(
            f"[ladder] ready: train={sh.train_chars:,} chars ({sh.train_tokens:,} tokens), "
            f"hold={sh.hold_chars:,} chars, dropped_leaks={sh.dropped_stories}",
            flush=True,
        )

    cmd_parts = ["python3 experiments/train_and_chat.py"]
    if args.input:
        cmd_parts.append(f"--input {args.input}")
    elif args.full or eff_max_mb is None:
        cmd_parts.append(f"--corpus {args.corpus}")
    else:
        cmd_parts.append(f"--corpus {args.corpus} --max-mb {int(round(eff_max_mb))}")
    if args.vocab_size != 1024:
        cmd_parts.append(f"--vocab-size {args.vocab_size}")
    cmd_parts.append("--minutes 60")
    print(f"\nLaunch 1-hour training + chat with:\n  {' '.join(cmd_parts)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
