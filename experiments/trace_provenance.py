#!/usr/bin/env python3
"""Audit verbatim training-corpus provenance on `r2_08` chat transcripts and
render the 1-hour receipt figures:
  - `figures/chat_r2_08_curve.png`      (2-phase WSD-3 + Story-Chat SFT loss & LR)
  - `figures/chat_r2_08_provenance.png` (character-level verbatim span & LZ77 splice map)

Usage:
  python3 experiments/trace_provenance.py
  python3 experiments/trace_provenance.py --markdown
  python3 experiments/trace_provenance.py --text "Once upon a time, ..."
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk.bpe import BPETokenizer  # noqa: E402
from bigbabytalk.provenance import (  # noqa: E402
    ProvenanceFactor,
    ProvenanceReport,
    flatten_training_whitespace,
    format_provenance_markdown,
    format_provenance_terminal,
    trace_text_provenance,
)

# Unedited first 6-turn interactive REPL session at step 50,049
# (weights sha256: d01487275333171e33ea0a1d3209d463269fc3bd843551feb6d604319dc5b810)
UNEDITED_REPL_TURNS: tuple[tuple[str, str], ...] = (
    (
        "Hi",
        'Once upon a time, there was a little boy named Tim. He loved to play outside and find new things. '
        'One day, he found a big hole in the ground. Tim was curious about what was inside the hole. He went '
        'into the hole and saw a small bug. The bug was very patient. Tim wanted to see if the bug could open '
        'any door he could do. So, he asked the bug, "What are you?" The bug said, "I am going on a trip with '
        'my family." Tim smiled and said, "You are a good friend." They walked down the hill together. When '
        'they reached the hole, the bug found out it was not a big hole anymore. Tim was happy and played near '
        'the hole all day long.',
    ),
    (
        "Who are you?",
        'Hey is a very honest boy. He likes to play with his friends and read books together. One day, he found '
        'an old power in the attic. It was a small motor that could sing for their team. The motor was soft and '
        'smelled nice. Tim wanted to taste it. So, he asked his friends to show them the pretty picture. They '
        'all looked at the picture and laughed. After they finished, Tim felt very hungry. He went back to bed '
        'and dream of his fun day with his new toy.',
    ),
    (
        "My name is James",
        'Caterpillars," Mommy said, pointing to the entrance. "What\'s inside?" James asked, looking at each '
        'other. "That\'s a perfect toy!" he shouted. "I\'m a regular toy," said Lily. "Let\'s go home and play '
        'with it." The two of them left their owners and went home with a big smile on their faces.',
    ),
    (
        "Can you tell me what's going on here?",
        "That was the best part of him! The end.",
    ),
    (
        "You're very funny.",
        'Now, I wonder how it would rise and make friends." Tom was so happy that he could understand why '
        'everyone was looking at his regular parts of his life. And every time he looked around, he knew that '
        'he could always find a way to get them there.',
    ),
    (
        "This has been real",
        'Every day he would go on his secret world. One morning he went to the park with his mom and his mom. '
        'She was very proud of him for being a good boy. When they arrived at the park, Tom saw a big slide. '
        'He wanted to try it but his mom said, "No, Tom! Don\'t touch that slide!" But Tom did not listen. He '
        'wanted to climb the slide. So he ran to the slide and tried to stretch again. This time, he did not '
        'see a man who was very intelligent. The man saw what Tom was doing and came over. He looked at the '
        'boy\'s hand and the girl laughed. He thought it was funny. He said, "I told you to be careful when I '
        'can get the slide!" But the boy didn\'t listen. Instead, something unexpected happened! A big dog '
        'jumped out of the slide and took the slide back to Tom. The boy caught the',
    ),
)

# Verified fallback curve milestones from step_00050049.json (so clean checkouts without
# gitignored checkpoints/chat_r2_08 still render the exact receipt figure deterministically).
FALLBACK_CURVE_HISTORY: list[dict] = [
    {"elapsed_s": 8.0, "step": 16, "phase": "pretrain", "lr": 4.63e-4, "train_nats_per_char": 1.7774, "val_tail_nats_per_char": 1.7971, "chat_val_tail_nats_per_char": 1.9065},
    {"elapsed_s": 16.0, "step": 84, "phase": "pretrain", "lr": 9.31e-4, "train_nats_per_char": 1.1722, "val_tail_nats_per_char": 1.1617, "chat_val_tail_nats_per_char": 1.9065},
    {"elapsed_s": 27.0, "step": 292, "phase": "pretrain", "lr": 1.01e-3, "train_nats_per_char": 0.8944, "val_tail_nats_per_char": 0.8606, "chat_val_tail_nats_per_char": 1.0503},
    {"elapsed_s": 69.0, "step": 1106, "phase": "pretrain", "lr": 1.58e-3, "train_nats_per_char": 0.7076, "val_tail_nats_per_char": 0.6540, "chat_val_tail_nats_per_char": 1.0503},
    {"elapsed_s": 95.0, "step": 1641, "phase": "pretrain", "lr": 1.96e-3, "train_nats_per_char": 0.6598, "val_tail_nats_per_char": 0.6216, "chat_val_tail_nats_per_char": 0.8271},
    {"elapsed_s": 185.0, "step": 3487, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.6227, "val_tail_nats_per_char": 0.5823, "chat_val_tail_nats_per_char": 0.8150},
    {"elapsed_s": 286.0, "step": 5476, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5525, "val_tail_nats_per_char": 0.5681, "chat_val_tail_nats_per_char": 0.7937},
    {"elapsed_s": 396.0, "step": 7371, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5531, "val_tail_nats_per_char": 0.5458, "chat_val_tail_nats_per_char": 0.7829},
    {"elapsed_s": 504.0, "step": 9080, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5450, "val_tail_nats_per_char": 0.5306, "chat_val_tail_nats_per_char": 0.7963},
    {"elapsed_s": 605.0, "step": 10689, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5255, "val_tail_nats_per_char": 0.5274, "chat_val_tail_nats_per_char": 0.7839},
    {"elapsed_s": 739.0, "step": 12829, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5225, "val_tail_nats_per_char": 0.5162, "chat_val_tail_nats_per_char": 0.7875},
    {"elapsed_s": 897.0, "step": 15666, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5170, "val_tail_nats_per_char": 0.5109, "chat_val_tail_nats_per_char": 0.7760},
    {"elapsed_s": 1097.0, "step": 19218, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5102, "val_tail_nats_per_char": 0.5001, "chat_val_tail_nats_per_char": 0.7778},
    {"elapsed_s": 1296.0, "step": 22775, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5002, "val_tail_nats_per_char": 0.5000, "chat_val_tail_nats_per_char": 0.7950},
    {"elapsed_s": 1595.0, "step": 28238, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5086, "val_tail_nats_per_char": 0.4931, "chat_val_tail_nats_per_char": 0.7994},
    {"elapsed_s": 1800.0, "step": 31834, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4956, "val_tail_nats_per_char": 0.4946, "chat_val_tail_nats_per_char": 0.7973},
    {"elapsed_s": 2050.0, "step": 34599, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4679, "val_tail_nats_per_char": 0.4937, "chat_val_tail_nats_per_char": 0.8014},
    {"elapsed_s": 2291.0, "step": 37102, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4972, "val_tail_nats_per_char": 0.4934, "chat_val_tail_nats_per_char": 0.8060},
    {"elapsed_s": 2325.0, "step": 37457, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4718, "val_tail_nats_per_char": 0.4825, "chat_val_tail_nats_per_char": 0.8060},
    {"elapsed_s": 2495.0, "step": 39177, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4552, "val_tail_nats_per_char": 0.4793, "chat_val_tail_nats_per_char": 0.8003},
    {"elapsed_s": 2660.0, "step": 40886, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4396, "val_tail_nats_per_char": 0.4833, "chat_val_tail_nats_per_char": 0.8125},
    {"elapsed_s": 2861.0, "step": 42938, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4424, "val_tail_nats_per_char": 0.4824, "chat_val_tail_nats_per_char": 0.8095},
    {"elapsed_s": 2896.0, "step": 43275, "phase": "chat_sft", "lr": 6.60e-4, "train_nats_per_char": 0.4771, "val_tail_nats_per_char": 0.5472, "chat_val_tail_nats_per_char": 0.5103},
    {"elapsed_s": 2968.0, "step": 43956, "phase": "chat_sft", "lr": 6.47e-4, "train_nats_per_char": 0.4407, "val_tail_nats_per_char": 0.5486, "chat_val_tail_nats_per_char": 0.4959},
    {"elapsed_s": 3180.0, "step": 46045, "phase": "chat_sft", "lr": 4.78e-4, "train_nats_per_char": 0.4540, "val_tail_nats_per_char": 0.5533, "chat_val_tail_nats_per_char": 0.4824},
    {"elapsed_s": 3472.0, "step": 48829, "phase": "chat_sft", "lr": 1.72e-4, "train_nats_per_char": 0.4314, "val_tail_nats_per_char": 0.5540, "chat_val_tail_nats_per_char": 0.4773},
    {"elapsed_s": 3598.0, "step": 50049, "phase": "chat_sft", "lr": 1.20e-4, "train_nats_per_char": 0.4334, "val_tail_nats_per_char": 0.5549, "chat_val_tail_nats_per_char": 0.4784},
]


def load_training_corpus_flat(shards_dir: Path) -> str | None:
    bpe_p = shards_dir / "bpe.json"
    tr_p = shards_dir / "train.u16.bin"
    if not (bpe_p.exists() and tr_p.exists()):
        return None
    bpe = BPETokenizer.load(bpe_p)
    raw = bpe.decode(np.fromfile(tr_p, dtype=np.uint16))
    return flatten_training_whitespace(raw)


def render_annotated_curve(ckpt_dir: Path, out_png: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = FALLBACK_CURVE_HISTORY
    step_jsons = sorted(ckpt_dir.glob("step_*.json")) if ckpt_dir.is_dir() else []
    if step_jsons:
        meta = json.loads(step_jsons[-1].read_text(encoding="utf-8"))
        if meta.get("history"):
            history = meta["history"]

    mins = [float(h["elapsed_s"]) / 60.0 for h in history]
    tr = [float(h["train_nats_per_char"]) for h in history]
    va = [float(h["val_tail_nats_per_char"]) for h in history]
    cva_pts = [
        (float(h["elapsed_s"]) / 60.0, float(h["chat_val_tail_nats_per_char"]))
        for h in history
        if h.get("chat_val_tail_nats_per_char") is not None
    ]
    lrs = [float(h["lr"]) * 1e3 for h in history]

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10.0, 5.8),
        dpi=180,
        gridspec_kw={"height_ratios": [2.6, 1.0]},
        sharex=True,
    )
    fig.patch.set_facecolor("white")

    ax1.axvspan(38.4, 48.0, color="#f1f5f9", alpha=0.85, label="P1 cooldown (0.33x LR, raw stories)")
    ax1.axvspan(48.0, max(60.0, max(mins)), color="#ffedd5", alpha=0.55, label="P2 Story-Chat SFT cooldown")
    ax2.axvspan(38.4, 48.0, color="#f1f5f9", alpha=0.85)
    ax2.axvspan(48.0, max(60.0, max(mins)), color="#ffedd5", alpha=0.55)

    ax1.plot(mins, tr, color="#94a3b8", lw=1.3, alpha=0.85, label="Train batch loss")
    ax1.plot(mins, va, color="#0f766e", lw=2.1, label="Raw story val tail loss")
    if cva_pts:
        ax1.plot(
            [p[0] for p in cva_pts],
            [p[1] for p in cva_pts],
            color="#c2410c",
            lw=2.0,
            ls="--",
            label="Story-Chat SFT val tail loss",
        )

    ax1.set_ylim(0.38, 1.32)
    ax1.set_xlim(0.0, 60.5)
    ax1.set_ylabel("Cross-entropy (nats / char)", fontsize=9.8)
    ax1.set_title(
        "1-hour M3 Ultra metal-f32 run: r2_08 (2,167,552 weights, L=192, V=1024, 50,049 steps)",
        fontsize=10.8,
        fontweight="bold",
        loc="left",
        pad=15,
    )
    ax1.text(
        0.0,
        1.016,
        "970.7M chars = 45.2 passes over 21.5M-char valid split  |  "
        "pre-SFT story val min = 0.4793  |  post-SFT untouched test = 0.5538 nats/c (0.799 bpc)",
        transform=ax1.transAxes,
        fontsize=7.9,
        color="#475569",
    )

    ax1.annotate(
        "WSD step-down: 0.4793 nats/c (0.691 bpc)",
        xy=(41.6, 0.4793),
        xytext=(19.0, 0.412),
        fontsize=8.3,
        color="#0f766e",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.0},
    )
    ax1.annotate(
        "SFT crossover (48:00):\nchat_val 0.810 -> 0.478\nstory val 0.482 -> 0.555",
        xy=(48.4, 0.525),
        xytext=(21.5, 0.93),
        fontsize=8.2,
        color="#9a3412",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#fff7ed", "ec": "#fdba74", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#c2410c", "lw": 1.0},
    )

    ax1.grid(True, alpha=0.24)
    ax1.legend(loc="upper right", fontsize=8.2, framealpha=0.96)

    ax2.plot(mins, lrs, color="#1d4ed8", lw=1.9)
    ax2.set_ylabel("LR (x 1e-3)", fontsize=9.3)
    ax2.set_xlabel("Wall-clock training time on Apple M3 Ultra (minutes)", fontsize=9.6)
    ax2.set_ylim(0.0, 3.35)
    ax2.grid(True, alpha=0.24)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def _wrap_turn_lines(text: str, width: int = 92) -> list[tuple[int, int]]:
    """Word-wrap `text` into `(start_idx, end_idx)` character slices of length <= `width`."""
    n = len(text)
    lines: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if n - i <= width:
            lines.append((i, n))
            break
        cut = text.rfind(" ", i, i + width + 1)
        if cut <= i:
            cut = i + width
            lines.append((i, cut))
            i = cut
        else:
            # Include trailing space inside line slice so seam positions map 1-to-1
            lines.append((i, cut + 1))
            i = cut + 1
    return lines


def render_provenance_figure(
    turns: list[tuple[str, str, ProvenanceReport]],
    out_png: Path,
    *,
    cols: int = 92,
) -> Path:
    """Render an unedited multi-turn transcript where every character is shaded by
    the exact length of the longest verbatim training-set substring covering it,
    and every vertical tick `|` marks a greedy LZ77 splice boundary.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    wrapped_turns = [(u, r, rep, _wrap_turn_lines(r, width=cols)) for u, r, rep in turns]
    total_units = 4.9 + sum(1.45 + 1.05 * len(w) + 0.65 for _, _, _, w in wrapped_turns)
    fig_h = max(7.4, 0.258 * total_units)

    fig, ax = plt.subplots(figsize=(11.4, fig_h), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, total_units)
    ax.axis("off")

    mono_family = "DejaVu Sans Mono"
    font_size = 8.6

    # Measure exact monospace character advance width AFTER final subplots_adjust
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    probe = ax.text(0.05, total_units - 1.0, "M" * cols, family=mono_family, fontsize=font_size)
    fig.canvas.draw()
    bb = probe.get_window_extent(renderer=renderer)
    (x_left, y_bot), (x_right, y_top) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    probe.remove()

    char_w = (x_right - x_left) / float(cols)
    line_h = max(0.80, (y_top - y_bot) * 1.35)
    x0 = 0.028

    # Title + 2-line wrapped subtitle + color legend
    y_cur = total_units - 0.65
    ax.text(
        x0,
        y_cur,
        "Unedited first REPL session — verbatim training-data span length & splice seams",
        fontsize=11.8,
        fontweight="bold",
        color="#0f172a",
        va="top",
    )
    y_cur -= 0.88
    ax.text(
        x0,
        y_cur,
        "Every character of Baby's 6 replies shaded by the longest verbatim substring in train.u16.bin "
        "(21,485,036 chars, 45.2 passes);\nvertical ticks mark greedy LZ77 splice boundaries where zero training stories continue.",
        fontsize=8.2,
        color="#475569",
        va="top",
        linespacing=1.32,
    )

    # Legend pills
    y_cur -= 1.62
    legend_items = [
        ("#f1f5f9", "#cbd5e1", "< 20 chars (short glue / novel seam)"),
        ("#dbeafe", "#93c5fd", "20-31 chars (common phrase)"),
        ("#fde68a", "#f59e0b", "32-47 chars (single-story clause)"),
        ("#fecaca", "#ef4444", ">= 48 chars (verbatim run; Turn 1 = 81c)"),
    ]
    lx = x0
    for bg, ec, lbl in legend_items:
        rect = mpatches.FancyBboxPatch(
            (lx, y_cur - 0.50),
            0.018,
            0.50,
            boxstyle="round,pad=0.002,rounding_size=0.004",
            facecolor=bg,
            edgecolor=ec,
            linewidth=0.8,
        )
        ax.add_patch(rect)
        t_obj = ax.text(lx + 0.023, y_cur - 0.25, lbl, fontsize=7.9, color="#1e293b", va="center")
        fig.canvas.draw()
        t_bb = inv.transform(t_obj.get_window_extent(renderer=renderer))
        lx = t_bb[1][0] + 0.020

    def _tier_color(span_len: int) -> tuple[str, str | None]:
        if span_len >= 48:
            return "#fecaca", "#dc2626"
        if span_len >= 32:
            return "#fde68a", None
        if span_len >= 20:
            return "#dbeafe", None
        return "#f8fafc", None

    y_cur -= 1.25

    for t_idx, (u_msg, reply, rep, line_slices) in enumerate(wrapped_turns, 1):
        b = rep.bucket_counts()
        n_ch = max(1, len(reply))
        ge48_pct = 100.0 * b["ge48"] / n_ch
        seam_starts = {f.start for f in rep.factors if f.start > 0}

        ax.text(
            x0,
            y_cur,
            f"Turn {t_idx}   You > {u_msg}",
            family=mono_family,
            fontsize=8.8,
            fontweight="bold",
            color="#0f172a",
            va="center",
        )
        stat_color = "#b91c1c" if rep.lcs_length >= 48 else "#475569"
        ax.text(
            0.972,
            y_cur,
            f"max verbatim = {rep.lcs_length}c  |  >=48c = {ge48_pct:.0f}%  |  "
            f"novel 32-grams = {100.0 * rep.novel_32_ratio:.1f}%  |  {len(rep.factors)} factors",
            fontsize=7.8,
            color=stat_color,
            va="center",
            ha="right",
        )
        y_cur -= 0.92

        for l_idx, (s_i, e_i) in enumerate(line_slices):
            prefix = "Baby > " if l_idx == 0 else "       "
            ax.text(
                x0,
                y_cur,
                prefix,
                family=mono_family,
                fontsize=font_size,
                fontweight="bold",
                color="#0f766e",
                va="center",
            )
            x_text = x0 + len(prefix) * char_w
            line_str = reply[s_i:e_i]
            vis_str = line_str.rstrip(" ")

            # Render crisp monospace text slice and measure exact glyph span
            txt_obj = ax.text(
                x_text,
                y_cur,
                vis_str,
                family=mono_family,
                fontsize=font_size,
                color="#0f172a",
                va="center",
                zorder=5,
            )
            fig.canvas.draw()
            tbb = inv.transform(txt_obj.get_window_extent(renderer=renderer))
            line_x0 = x_text
            eff_cw = (tbb[1][0] - tbb[0][0]) / float(len(vis_str)) if len(vis_str) >= 8 else char_w

            col = 0
            raw_len = e_i - s_i
            box_h = line_h * 0.78
            while col < raw_len:
                c_tier, c_edge = _tier_color(rep.char_max_span[s_i + col])
                run_end = col + 1
                while run_end < raw_len and _tier_color(rep.char_max_span[s_i + run_end])[0] == c_tier:
                    run_end += 1
                vis_end = min(run_end, len(vis_str))
                if vis_end > col:
                    rx = line_x0 + col * eff_cw
                    rw = (vis_end - col) * eff_cw
                    rect = mpatches.Rectangle(
                        (rx, y_cur - box_h * 0.50),
                        rw,
                        box_h,
                        facecolor=c_tier,
                        edgecolor="none",
                        zorder=1,
                    )
                    ax.add_patch(rect)
                    if c_edge is not None:
                        ax.plot(
                            [rx, rx + rw],
                            [y_cur - box_h * 0.50, y_cur - box_h * 0.50],
                            color=c_edge,
                            lw=1.1,
                            zorder=3,
                        )
                col = run_end

            # Draw vertical greedy LZ77 splice ticks `|` between factors
            tick_h = line_h * 0.80
            for idx_pos in range(s_i, e_i):
                if idx_pos in seam_starts:
                    sx = line_x0 + (idx_pos - s_i) * eff_cw
                    ax.plot(
                        [sx, sx],
                        [y_cur - tick_h * 0.52, y_cur + tick_h * 0.52],
                        color="#334155",
                        lw=0.95,
                        zorder=4,
                    )
            y_cur -= 1.03

        y_cur -= 0.58

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


# Embedded verified provenance reports for clean checkouts without gitignored shards
FALLBACK_PROVENANCE_JSON = REPO_ROOT / "experiments" / "chat_r2_08_provenance.json"


def compute_or_load_session_reports(
    shards_dir: Path,
    *,
    save_json: bool = True,
) -> list[tuple[str, str, ProvenanceReport]]:
    corpus_flat = load_training_corpus_flat(shards_dir)
    if corpus_flat is not None:
        cache: dict[str, int] = {}
        out: list[tuple[str, str, ProvenanceReport]] = []
        serial: list[dict] = []
        for u_msg, reply in UNEDITED_REPL_TURNS:
            rep = trace_text_provenance(reply, corpus_flat, count_cache=cache)
            out.append((u_msg, reply, rep))
            serial.append(
                {
                    "user": u_msg,
                    "reply": reply,
                    "corpus_chars": rep.corpus_chars,
                    "lcs_length": rep.lcs_length,
                    "lcs_text": rep.lcs_text,
                    "novel_16_ratio": rep.novel_16_ratio,
                    "novel_32_ratio": rep.novel_32_ratio,
                    "char_max_span": list(rep.char_max_span),
                    "factors": [
                        {
                            "start": f.start,
                            "end": f.end,
                            "length": f.length,
                            "count": f.count,
                            "text": f.text,
                        }
                        for f in rep.factors
                    ],
                }
            )
        if save_json:
            FALLBACK_PROVENANCE_JSON.write_text(json.dumps(serial, indent=2) + "\n", encoding="utf-8")
        return out

    if FALLBACK_PROVENANCE_JSON.exists():
        raw_list = json.loads(FALLBACK_PROVENANCE_JSON.read_text(encoding="utf-8"))
        out = []
        for item in raw_list:
            rep = ProvenanceReport(
                text=item["reply"],
                corpus_chars=int(item["corpus_chars"]),
                lcs_length=int(item["lcs_length"]),
                lcs_text=item["lcs_text"],
                novel_16_ratio=float(item["novel_16_ratio"]),
                novel_32_ratio=float(item["novel_32_ratio"]),
                char_max_span=tuple(int(x) for x in item["char_max_span"]),
                factors=tuple(
                    ProvenanceFactor(
                        start=int(f["start"]),
                        end=int(f["end"]),
                        length=int(f["length"]),
                        count=int(f["count"]),
                        text=f["text"],
                    )
                    for f in item["factors"]
                ),
            )
            out.append((item["user"], item["reply"], rep))
        return out

    raise FileNotFoundError(
        f"Neither {shards_dir / 'train.u16.bin'} nor {FALLBACK_PROVENANCE_JSON} was found."
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Trace verbatim training-corpus spans and render 1-hour chat figures")
    ap.add_argument(
        "--shards",
        default=str(REPO_ROOT / "artifacts" / "chat_r2_08" / "shards_v1024"),
        help="Prepared chat shard directory containing train.u16.bin and bpe.json",
    )
    ap.add_argument(
        "--ckpt",
        default=str(REPO_ROOT / "checkpoints" / "chat_r2_08"),
        help="Checkpoint directory containing training history",
    )
    ap.add_argument("--text", default=None, help="Optional custom generated string to trace against --shards")
    ap.add_argument("--markdown", action="store_true", help="Print GitHub-safe inline Markdown splice markup")
    ap.add_argument(
        "--curve-out",
        default=str(REPO_ROOT / "figures" / "chat_r2_08_curve.png"),
        help="Output PNG for 1-hour training curve",
    )
    ap.add_argument(
        "--prov-out",
        default=str(REPO_ROOT / "figures" / "chat_r2_08_provenance.png"),
        help="Output PNG for verbatim training-data provenance ribbon",
    )
    args = ap.parse_args(argv)

    shards_dir = Path(args.shards)
    if args.text is not None:
        corp = load_training_corpus_flat(shards_dir)
        if corp is None:
            raise FileNotFoundError(f"Training shard not found in {shards_dir}")
        rep = trace_text_provenance(args.text, corp)
        if args.markdown:
            print(format_provenance_markdown(rep))
        else:
            print(format_provenance_terminal(rep))
        return 0

    session = compute_or_load_session_reports(shards_dir)
    for idx, (u_msg, _, rep) in enumerate(session, 1):
        print(f"=== Turn {idx}: You > {u_msg} ===")
        if args.markdown:
            print(format_provenance_markdown(rep))
        else:
            print(format_provenance_terminal(rep))
        print()

    c_png = render_annotated_curve(Path(args.ckpt), Path(args.curve_out))
    p_png = render_provenance_figure(session, Path(args.prov_out))
    print(f"Wrote curve figure      -> {c_png}")
    print(f"Wrote provenance figure -> {p_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
