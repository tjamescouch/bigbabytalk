"""Publication-style plots for Ladder A (training curves, model-family head-to-head
comparisons, and the Rung A4 corpus-ceiling chart).
"""
from __future__ import annotations

from pathlib import Path
import textwrap
import numpy as np

from .scaling import ScalingFit


def _clean_wrap(text: str, width: int = 72, max_lines: int = 4) -> str:
    clean = "".join(ch if (32 <= ord(ch) < 127) or ch in "\n\t" else "·" for ch in text)
    body = " ".join(clean.split())
    lines = textwrap.wrap(body, width=width, break_long_words=True)
    return "\n".join(lines[:max_lines])


def draw_training_progress(
    history: list[dict],
    ngram_marks: dict[int, float],
    samples: list[tuple[int, str]],
    out_png: Path,
    title: str = "bigbabytalk: next-character loss past classical n-gram yardsticks",
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chars = [h["chars_seen"] for h in history]
    tr = [h["train_loss"] for h in history]
    te = [h.get("tail_loss", h["held_loss"]) for h in history]

    fig, (ax, axs) = plt.subplots(
        1, 2, figsize=(13.2, 6.0), dpi=160,
        gridspec_kw={"width_ratios": [1.05, 1.3]},
    )
    ax.plot(chars, tr, "o-", color="0.65", lw=1.5, ms=4, label="training batch (nats/char)")
    ax.plot(chars, te, "o-", color="#2a6f97", lw=2.1, ms=4.5, label="held-out strided tail (nats/char)")

    palette = {1: "0.88", 2: "0.80", 3: "0.70", 4: "0.58"}
    for order in sorted(ngram_marks):
        val = ngram_marks[order]
        c = palette.get(order, "0.65")
        ax.axhline(val, color=c, ls="--", lw=1.1)
        if chars:
            ax.text(chars[-1], val + 0.022, f"{order}-gram counts ({val:.2f})",
                    ha="right", fontsize=8, color="0.38")

    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}k")
    ax.set_xlabel("characters seen")
    ax.set_ylabel("next-character loss (nats/char)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("held-out cross-entropy vs. count baselines", fontsize=10, color="0.35")

    axs.set_axis_off()
    axs.set_title("the same prompt, continued across checkpoints", fontsize=10, color="0.35")
    n = max(1, len(samples))
    for k, (ck, text) in enumerate(samples):
        y = 1.0 - (k + 0.10) / n
        tag = f"{ck / 1e6:.2f}M chars" if ck >= 1e6 else f"{ck / 1e3:.1f}k chars"
        axs.text(0.0, y, tag, fontsize=7.8, color="#2a6f97", family="monospace",
                 va="top", transform=axs.transAxes)
        axs.text(0.0, y - 0.038, _clean_wrap(text, width=72, max_lines=3), fontsize=7.5,
                 color="0.2", family="monospace", va="top", transform=axs.transAxes)

    fig.suptitle(title, y=0.98, fontsize=11)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.11, wspace=0.08)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def draw_family_comparison(
    char_history: list[dict],
    bpe_history: list[dict],
    ngram_marks: dict[int, float],
    *,
    char_exact_tail: float,
    bpe_exact_tail: float,
    chars_per_token: float,
    bpe_vocab_size: int,
    top_merges: list[tuple[int, str]],
    char_sample: str,
    bpe_sample: str,
    out_png: Path,
) -> Path:
    """Head-to-head comparison of `models/char.sel` vs `models/bpe.sel` on the
    universal nats/char yardstick (equal optimizer steps & attention FLOPs)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, axr) = plt.subplots(
        1, 2, figsize=(13.6, 5.9), dpi=160,
        gridspec_kw={"width_ratios": [1.08, 1.25]},
    )

    c_steps = [h["step"] for h in char_history]
    c_tail = [h.get("tail_loss", h["held_loss"]) for h in char_history]
    b_steps = [h["step"] for h in bpe_history]
    b_tail = [h.get("tail_loss", h["held_loss"]) for h in bpe_history]

    ax.plot(c_steps, c_tail, "o-", color="#2a6f97", lw=2.1, ms=4.2,
            label=f"models/char.sel (L=64 chars) → {char_exact_tail:.4f} nats/char")
    ax.plot(b_steps, b_tail, "s-", color="#bc4749", lw=2.2, ms=4.4,
            label=f"models/bpe.sel (V={bpe_vocab_size}, {chars_per_token:.2f} ch/tok) → {bpe_exact_tail:.4f} nats/char")

    palette = {2: "0.78", 3: "0.66", 4: "0.52"}
    max_x = max(c_steps + b_steps + [1])
    for order in (2, 3, 4):
        if order in ngram_marks:
            val = ngram_marks[order]
            ax.axhline(val, color=palette[order], ls="--", lw=1.05, zorder=1)
            # Place 4-gram label slightly below its line on the left where neither curve sits
            if order == 4:
                ax.text(max_x * 0.04, val - 0.075, f"4-gram counts ({val:.2f})",
                        ha="left", fontsize=8, color="0.34")
            else:
                ax.text(max_x, val + 0.026, f"{order}-gram counts ({val:.2f})",
                        ha="right", fontsize=8, color="0.34")

    ax.set_xlabel("optimizer steps (equal attention FLOPs: B=24, L=64)")
    ax.set_ylabel("held-out strided tail loss (nats/char)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.7, loc="upper right")
    ax.set_title("same backbone, same nats/char yardstick: character vs. BPE baby", fontsize=10, color="0.3")

    axr.set_axis_off()
    axr.set_title("learned BPE subwords & matched-step story continuations", fontsize=10, color="0.3")

    merge_items = [repr(tok) for _, tok in top_merges[:16]]
    merge_lines = textwrap.wrap(", ".join(merge_items), width=72, break_long_words=False)
    axr.text(0.0, 0.98, f"earliest train-only BPE merges ({chars_per_token:.2f} chars/token):",
             fontsize=8.3, color="#6a040f", weight="bold", va="top", transform=axr.transAxes)
    axr.text(0.0, 0.925, "\n".join(merge_lines[:2]), fontsize=7.6, color="0.25",
             family="monospace", va="top", transform=axr.transAxes)

    def draw_sample_block(y_top: float, heading: str, color: str, sample_text: str):
        axr.text(0.0, y_top, heading, fontsize=8.3, color=color, weight="bold",
                 va="top", transform=axr.transAxes)
        axr.text(0.0, y_top - 0.052, _clean_wrap(sample_text, width=72, max_lines=4),
                 fontsize=7.6, color="0.18", family="monospace", va="top", transform=axr.transAxes)

    draw_sample_block(
        0.73,
        f"models/char.sel (tail = {char_exact_tail:.4f} nats/char, {char_exact_tail / np.log(2):.4f} bpc):",
        "#2a6f97",
        char_sample,
    )
    draw_sample_block(
        0.37,
        f"models/bpe.sel (tail = {bpe_exact_tail:.4f} nats/char, {bpe_exact_tail / np.log(2):.4f} bpc):",
        "#bc4749",
        bpe_sample,
    )

    fig.suptitle(
        f"The bigbabytalk family on TinyStories-297: cutting the character tax ({chars_per_token:.2f}× compression)",
        y=0.98, fontsize=11,
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.11, wspace=0.08)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def draw_ceiling_curve(
    a2_params: list[int],
    a2_losses: list[float],
    fit: ScalingFit,
    out_png: Path,
    *,
    a3_point: tuple[int, float] | None = None,
    a4_point: tuple[int, float] | None = None,
) -> Path:
    """The Rung A4 deliverable chart: loss against model size going flat at E_inf."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=160)
    xs = np.geomspace(min(a2_params) * 0.75, max(a2_params + ([a4_point[0]] if a4_point else [])) * 1.3, 240)
    ys = fit.predict(xs)

    ax.plot(xs, ys, "-", color="#89c2d9", lw=2.0,
            label=f"fitted law: {fit.e_inf_nats:.3f} + {fit.coeff_a:.1f} · N^(-{fit.alpha:.3f})")
    ax.plot(a2_params, a2_losses, "o", color="#2a6f97", ms=7.5, label="A2 size sweep (1 pass)")

    if a3_point is not None:
        ax.plot([a3_point[0]], [a3_point[1]], "s", color="#01497c", ms=8, label="A3 recommended N* (4 passes)")
    if a4_point is not None:
        ax.plot([a4_point[0]], [a4_point[1]], "D", color="#d62828", ms=8, label="A4 2×N* ceiling test (4 passes)")

    ax.axhline(fit.e_inf_nats, color="0.45", ls="--", lw=1.2)
    ax.text(
        xs[-1], fit.e_inf_nats + 0.008,
        f"irreducible entropy floor E_∞ = {fit.e_inf_nats:.3f} nats/char ({fit.e_inf_bpc:.3f} bits/char)",
        ha="right", fontsize=8.5, color="0.3",
    )

    ax.set_xscale("log")
    ax.set_xlabel("model parameters N (log scale)")
    ax.set_ylabel("held-out strided tail loss (nats/char)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.8)
    ax.set_title("Ladder A: scaling to TinyStories' entropy ceiling", fontsize=11, color="0.25")
    fig.tight_layout()

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
