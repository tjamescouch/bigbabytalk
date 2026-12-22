"""Publication-style plots for Ladder A (training curves, model-family head-to-head
comparisons, the Rung A4 corpus-ceiling chart, and SEL algorithmic prototyping sweeps).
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


def draw_prototyping_summary(
    bars: list[dict],
    staircase: list[dict],
    out_png: Path,
    *,
    char_transfer: list[dict] | None = None,
    readme_ref_nats: float = 1.128751,
    r1_winner_nats: float = 1.089440,
    char_readme_ref_nats: float = 1.336922,
    char_4gram_nats: float = 1.3529,
    title: str = (
        "Preliminary: Prototyping published transformer variants in Selection Calculus on Metal "
        "(tiny BPE & char, seeds=0..2)"
    ),
    invariants: list[str] | None = None,
) -> Path:
    """Multi-panel summary figure for `results/prototyping/README.md`:
      - Left: ranked held-out full-split strided tail loss across BPE `.sel` & `via` variants
        (top cluster shown without single-winner highlighting where n=3 error bars overlap).
      - Top-right: matched-schedule 3-seed BPE ablations anchored on WSD controls (separating
        ~0.022 nats/c of architectural delta from schedule tuning and showing n=3 error bars).
      - Middle-right (when `char_transfer` is provided): 3-seed out-of-regime transfer onto
        raw character modeling (`models/char.sel`, V=65, 797 holdout windows).
      - Bottom-right: exact 1-to-2-line `.sel` edits, tooling invariants, and open caveats.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    ordered = sorted(bars, key=lambda r: float(r["loss"]))
    n_bars = len(ordered)
    has_char = bool(char_transfer)
    base_h = 8.8 if has_char else 7.1
    fig_h = max(base_h, 0.41 * n_bars + (2.05 if has_char else 1.85))

    fig = plt.figure(figsize=(15.6, fig_h), dpi=180)
    if has_char:
        gs = gridspec.GridSpec(
            3,
            2,
            figure=fig,
            width_ratios=[1.20, 1.04],
            height_ratios=[1.05, 0.86, 0.96],
            wspace=0.31,
            hspace=0.40,
        )
        ax_rank = fig.add_subplot(gs[:, 0])
        ax_step = fig.add_subplot(gs[0, 1])
        ax_char = fig.add_subplot(gs[1, 1])
        ax_code = fig.add_subplot(gs[2, 1])
    else:
        gs = gridspec.GridSpec(
            2,
            2,
            figure=fig,
            width_ratios=[1.20, 1.06],
            height_ratios=[1.10, 0.98],
            wspace=0.22,
            hspace=0.35,
        )
        ax_rank = fig.add_subplot(gs[:, 0])
        ax_step = fig.add_subplot(gs[0, 1])
        ax_char = None
        ax_code = fig.add_subplot(gs[1, 1])

    category_colors = {
        "r2_arch": "#bc4749",
        "schedule": "#2a6f97",
        "r1_arch": "#5c8aa8",
        "reference": "#495057",
        "control": "#9aa3ab",
    }

    ys = np.arange(n_bars)
    vals = [float(r["loss"]) for r in ordered]
    stds = [float(r.get("std", 0.0) or 0.0) for r in ordered]
    cols = [category_colors.get(r.get("category", "schedule"), "#2a6f97") for r in ordered]
    labels = [str(r["label"]) for r in ordered]

    x_min = max(0.96, min(vals) - 0.065)
    x_max = max(vals) + 0.088

    ax_rank.barh(
        ys,
        [v - x_min for v in vals],
        left=x_min,
        height=0.65,
        color=cols,
        edgecolor="none",
        alpha=0.93,
        zorder=2,
    )
    for idx, (val, std) in enumerate(zip(vals, stds)):
        if std > 0.0:
            ax_rank.errorbar(
                [val],
                [idx],
                xerr=[std],
                fmt="none",
                ecolor="0.18",
                elinewidth=1.15,
                capsize=2.6,
                zorder=4,
            )

    ax_rank.axvline(readme_ref_nats, color="#495057", ls="--", lw=1.05, zorder=1)
    ax_rank.text(
        readme_ref_nats + 0.0022,
        -0.72,
        f"README ref ({readme_ref_nats:.4f})",
        fontsize=7.3,
        color="#343a40",
        va="bottom",
        ha="left",
    )
    ax_rank.axvline(r1_winner_nats, color="#2a6f97", ls=":", lw=1.1, zorder=1)
    ax_rank.text(
        r1_winner_nats - 0.0022,
        -0.72,
        f"WSD-2 ctrl ({r1_winner_nats:.4f})",
        fontsize=7.3,
        color="#1d4e6e",
        va="bottom",
        ha="right",
    )

    for idx, (r, val, std) in enumerate(zip(ordered, vals, stds)):
        bpc = val / np.log(2.0)
        note = r.get("badge", "")
        suffix = f"  [{note}]" if note else ""
        if std > 0.0:
            txt = f"{val:.4f}±{std:.4f} ({bpc:.3f} bpc){suffix}"
        else:
            txt = f"{val:.4f} ({bpc:.3f} bpc){suffix}"
        ax_rank.text(
            val + std + 0.003,
            idx,
            txt,
            va="center",
            ha="left",
            fontsize=7.35,
            color="0.20",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.74, "pad": 0.5},
            zorder=5,
        )

    ax_rank.set_yticks(ys)
    ax_rank.set_yticklabels(labels, fontsize=7.9, color="0.18")
    ax_rank.invert_yaxis()
    ax_rank.set_xlim(x_min, x_max)
    ax_rank.set_ylim(n_bars - 0.35, -1.18)
    ax_rank.set_xlabel("BPE full 325-window held-out strided tail loss (nats/char, lower is better)", fontsize=8.7)
    ax_rank.spines[["top", "right"]].set_visible(False)
    ax_rank.set_title(
        "all BPE .sel & via runs on held-out split (top 1.066–1.071 cluster tied at n=3)",
        fontsize=9.6,
        color="0.28",
        pad=8,
    )

    legend_handles = [
        mpatches.Patch(color="#bc4749", label="Round 2 .sel edits (ALiBi / RMSNorm / SwiGLU / RegXent / tied)"),
        mpatches.Patch(color="#2a6f97", label="Unmodified bpe.sel + WSD / floor schedules"),
        mpatches.Patch(color="#5c8aa8", label="Round 1 .sel edits on learned PosEnc"),
        mpatches.Patch(color="#495057", label="Reference / Round-1 cosine 3e-3 control"),
    ]
    ax_rank.legend(
        handles=legend_handles,
        frameon=False,
        fontsize=7.2,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.46, -0.082 if has_char else -0.105),
        columnspacing=1.0,
    )

    # Top-right: matched-schedule 3-seed BPE ablations (zoomed to WSD scale, no 3e-3 strawman)
    sx = np.arange(len(staircase))
    sy = [float(s["loss"]) for s in staircase]
    s_stds = [float(s.get("std", 0.0) or 0.0) for s in staircase]
    s_labels = [str(s["step_label"]) for s in staircase]
    s_cats = [str(s.get("category", "r2_arch")) for s in staircase]

    ax_step.plot(sx, sy, "-", color="0.55", lw=1.4, zorder=2)
    for i, (yv, sv, cat) in enumerate(zip(sy, s_stds, s_cats)):
        pt_col = category_colors.get(cat, "#bc4749")
        ax_step.plot([i], [yv], "o", color=pt_col, ms=6.2, zorder=4)
        if sv > 0.0:
            ax_step.errorbar(
                [i],
                [yv],
                yerr=[sv],
                fmt="none",
                ecolor=pt_col,
                elinewidth=1.25,
                capsize=3.0,
                zorder=3,
            )

    ax_step.axhline(readme_ref_nats, color="0.52", ls="--", lw=1.0, zorder=1)
    ax_step.text(
        sx[-1] + 0.22,
        readme_ref_nats + 0.0022,
        f"README AdamW + clip ({readme_ref_nats:.4f})",
        ha="right",
        va="bottom",
        fontsize=7.25,
        color="0.32",
    )

    wsd_anchor = sy[1] if len(sy) > 1 else sy[0]
    for i, (pt, y_val, sv) in enumerate(zip(staircase, sy, s_stds)):
        delta = y_val - wsd_anchor
        tag = f"{y_val:.4f}" if i <= 1 else f"{y_val:.4f}\n({delta:+.4f})"
        if i % 2 == 0:
            dy = sv + 0.0038
            va = "bottom"
        else:
            dy = -(sv + 0.0042)
            va = "top"
        ax_step.text(i, y_val + dy, tag, ha="center", va=va, fontsize=7.05, color="0.18")

    y_low = min(y - s for y, s in zip(sy, s_stds)) - 0.017
    y_high = max(max(y + s for y, s in zip(sy, s_stds)) + 0.015, readme_ref_nats + 0.012)
    ax_step.set_xticks(sx)
    ax_step.set_xticklabels(s_labels, fontsize=7.2, color="0.20")
    ax_step.set_xlim(-0.45, len(sx) - 0.45)
    ax_step.set_ylim(y_low, y_high)
    ax_step.set_ylabel("BPE holdout (nats/c)", fontsize=8.4)
    ax_step.spines[["top"]].set_visible(False)

    ax_bpc = ax_step.twinx()
    y0, y1 = ax_step.get_ylim()
    ax_bpc.set_ylim(y0 / np.log(2.0), y1 / np.log(2.0))
    ax_bpc.set_ylabel("bits / char", fontsize=8.2, color="0.38")
    ax_bpc.tick_params(axis="y", labelsize=7.6, colors="0.38")
    ax_bpc.spines[["top"]].set_visible(False)

    arch_delta = sy[-1] - wsd_anchor
    ax_step.set_title(
        f"matched-schedule 3-seed BPE ablations ({arch_delta:+.4f} vs. WSD-3; ±1 std bars)",
        fontsize=9.3,
        color="0.28",
        pad=7,
    )

    # Middle-right: 3-seed transfer onto raw character model (`models/char.sel`)
    if ax_char is not None and char_transfer:
        c_ord = sorted(char_transfer, key=lambda r: float(r["loss"]))
        cy = np.arange(len(c_ord))
        c_vals = [float(r["loss"]) for r in c_ord]
        c_stds = [float(r.get("std", 0.0) or 0.0) for r in c_ord]
        c_cols = [category_colors.get(r.get("category", "schedule"), "#2a6f97") for r in c_ord]
        c_lbls = [str(r["label"]) for r in c_ord]

        cx_min = 1.19
        cx_max = max(max(c_vals) + 0.095, char_4gram_nats + 0.030)
        ax_char.barh(
            cy,
            [v - cx_min for v in c_vals],
            left=cx_min,
            height=0.60,
            color=c_cols,
            alpha=0.93,
            zorder=2,
        )
        for idx, (cv, cs) in enumerate(zip(c_vals, c_stds)):
            if cs > 0.0:
                ax_char.errorbar(
                    [cv],
                    [idx],
                    xerr=[cs],
                    fmt="none",
                    ecolor="0.18",
                    elinewidth=1.1,
                    capsize=2.5,
                    zorder=4,
                )

        ax_char.axvline(char_readme_ref_nats, color="#495057", ls="--", lw=1.0, zorder=1)
        ax_char.text(
            char_readme_ref_nats - 0.002,
            -0.62,
            f"README char ({char_readme_ref_nats:.4f})",
            fontsize=7.0,
            color="#343a40",
            ha="right",
            va="bottom",
        )
        ax_char.axvline(char_4gram_nats, color="0.58", ls=":", lw=1.0, zorder=1)
        ax_char.text(
            char_4gram_nats + 0.002,
            -0.62,
            f"4-gram ({char_4gram_nats:.4f})",
            fontsize=7.0,
            color="0.38",
            ha="left",
            va="bottom",
        )

        ctrl_char = max(c_vals)
        for idx, (r, cv, cs) in enumerate(zip(c_ord, c_vals, c_stds)):
            cbpc = cv / np.log(2.0)
            delta_c = cv - ctrl_char
            d_str = f" [{delta_c:+.4f}]" if idx < len(c_ord) - 1 else " [ctrl]"
            txt = f"{cv:.4f}±{cs:.4f} ({cbpc:.3f} bpc){d_str}"
            ax_char.text(
                cv + cs + 0.003,
                idx,
                txt,
                va="center",
                ha="left",
                fontsize=7.25,
                color="0.20",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.4},
                zorder=5,
            )

        ax_char.set_yticks(cy)
        ax_char.set_yticklabels(c_lbls, fontsize=7.65, color="0.18")
        ax_char.invert_yaxis()
        ax_char.set_xlim(cx_min, cx_max)
        ax_char.set_ylim(len(c_ord) - 0.35, -1.05)
        ax_char.set_xlabel("models/char.sel full 797-window holdout tail (nats/char, seeds=0..2)", fontsize=8.2)
        ax_char.spines[["top", "right"]].set_visible(False)
        ax_char.set_title(
            "out-of-regime transfer: raw character baby (V=65, −0.050 to −0.065 vs. WSD control)",
            fontsize=9.3,
            color="0.28",
            pad=7,
        )

    # Bottom-right: declarative .sel edits + tooling invariants & open caveats
    ax_code.set_axis_off()
    ax_code.set_title(
        "declarative .sel edits, tooling invariants & methodological caveats",
        fontsize=9.3,
        color="0.28",
        pad=4,
    )

    sel_snippet = (
        "slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)\n"
        "alibi[h, i, j]    = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])\n"
        "rms(x)            = x / sqrt(mean(x * x) + 1e-5)\n"
        "ffn_swiglu        : W2 (silu(Wg nx + bg) * (Wu nx + bu)) + b2   [DHG = 2/3 DH]\n"
        "reg_xent(z, y)    = 0.985*xent(z,y) + 0.015*(lse(z)-mean(z)) + 1e-4*lse(z)^2\n"
        "codec(v, dm, f)   ? Em[v, dm] = \\x. map(\\h. Em rms(h)) (f Em[x])"
    )
    box_patch = mpatches.FancyBboxPatch(
        (0.0, 0.45),
        0.995,
        0.53,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        transform=ax_code.transAxes,
        facecolor="#f8f9fa",
        edgecolor="#dee2e6",
        lw=0.9,
    )
    ax_code.add_patch(box_patch)
    ax_code.text(
        0.022,
        0.94,
        sel_snippet,
        transform=ax_code.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=6.85,
        color="#1d3557",
        linespacing=1.32,
    )

    inv_lines = invariants or [
        "• Loop: 0 compiler lines changed across 12 literature variants; 3.3–4.1 s warm / 850-step run",
        "• Referee: 55/55 GPU runs match float64 NumPy (< 5.8e-7); sel / CPU-f64 needs 0 per-variant code",
        "• Signal (n=3): char gains (−0.050 to −0.065) are clean; top BPE variants (1.066–1.071) tie in noise",
        "• Next on 1-pass A0: disjoint val/test split + per-variant peak-LR sweep (LR shifts ~0.007 across norms)",
    ]
    ax_code.text(
        0.0,
        0.37,
        "\n".join(inv_lines),
        transform=ax_code.transAxes,
        va="top",
        ha="left",
        fontsize=7.1,
        color="0.22",
        linespacing=1.35,
    )

    fig.suptitle(title, y=0.978, fontsize=11.0, weight="bold", color="0.14")
    fig.subplots_adjust(left=0.22, right=0.945, top=0.915, bottom=0.115)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
