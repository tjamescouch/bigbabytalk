#!/usr/bin/env python3
"""Render deterministic gallery figures for `results/grpo/grpo.png` and
`results/silicon/silicon.png` (and optionally regenerate all `results/` study
figures in one command).

Usage:
  python3 experiments/plot_results_gallery.py
  python3 experiments/plot_results_gallery.py --all
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk.sentiment import analyze_conversational_dynamics  # noqa: E402


def render_grpo_figure(out_png: Path) -> Path:
    """Render `results/grpo/grpo.png`:
      Left : Target-aware contextual reaction dynamics `(u_t, a_t, u_{t+1})` vs.
             naive surface-word polarity across 6 live REPL regimes.
      Right: Exact `models/grpo.sel` clipped-surrogate + Schulman reverse-KL
             token loss across importance ratio `rho = exp(onll - nll)`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = [
        (
            "Explicit praise &\ncuriosity follow-up",
            "How does ALiBi work?",
            "It subtracts a linear distance penalty per head.",
            "That makes total sense, thank you! Tell me more about the slopes.",
            +0.68,
        ),
        (
            "Negative topic request\n('terrible monster')",
            "Hi!",
            "Hello! What shall we write?",
            "Write a scary story about a terrible, awful monster in a dark cave.",
            -0.62,
        ),
        (
            "Direct critique of\nBaby's reply",
            "What is 7 * 8?",
            "The capital of France is Paris.",
            "No, your answer makes no sense at all — that is completely wrong.",
            -0.65,
        ),
        (
            "Unanswered re-ask\nfriction (u_{t+1} ~ u_t)",
            "Why does ice float on liquid water?",
            "I am a man of honor, Mr. Coyle.",
            "Why does ice float on liquid water?",
            0.00,
        ),
        (
            "Neutral factual\nfollow-up question",
            "Who wrote Hedda Gabler?",
            "Henrik Ibsen wrote Hedda Gabler in 1890.",
            "When was The Wild Duck first performed?",
            0.00,
        ),
    ]

    labels = [c[0] for c in cases]
    ctx_scores = [
        analyze_conversational_dynamics(c[3], u_prev=c[1], baby_reply=c[2]).combined_score
        for c in cases
    ]
    naive_scores = [c[4] for c in cases]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.15), dpi=180)
    fig.patch.set_facecolor("white")

    y = np.arange(len(cases))[::-1]
    bar_h = 0.34
    ax1.axvspan(-0.15, 0.15, color="#f1f5f9", alpha=0.95, zorder=0, label="Deadzone |s| < 0.15")
    ax1.axvline(0.0, color="#64748b", lw=0.9, zorder=1)

    b_naive = ax1.barh(
        y + bar_h * 0.52,
        naive_scores,
        height=bar_h,
        color="#cbd5e1",
        edgecolor="#64748b",
        linewidth=0.8,
        label="Naive surface-word polarity",
        zorder=3,
    )
    b_ctx = ax1.barh(
        y - bar_h * 0.52,
        ctx_scores,
        height=bar_h,
        color=["#0f766e" if s >= 0 else "#dc2626" for s in ctx_scores],
        edgecolor="#0f172a",
        linewidth=0.75,
        label="Contextual triad dynamics (u_t, a_t, u_{t+1})",
        zorder=4,
    )
    for bar, val in zip(b_ctx, ctx_scores):
        dx = 0.035 if val >= 0 else -0.035
        ha = "left" if val >= 0 else "right"
        ax1.text(
            val + dx,
            bar.get_y() + bar.get_height() * 0.5,
            f"{val:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
        )
    for bar, val in zip(b_naive, naive_scores):
        if abs(val) > 0.05:
            dx = 0.03 if val >= 0 else -0.03
            ha = "left" if val >= 0 else "right"
            ax1.text(
                val + dx,
                bar.get_y() + bar.get_height() * 0.5,
                f"{val:+.2f}",
                va="center",
                ha=ha,
                fontsize=7.4,
                color="#475569",
            )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3, color="#0f172a")
    ax1.set_xlim(-1.18, 1.22)
    ax1.set_xlabel("Reward signal s_t in [-1, +1] (before user-pred F1 bonus)", fontsize=9.0)
    ax1.set_title(
        "1. Contextual reaction triad vs. static word polarity",
        fontsize=9.8,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax1.grid(True, axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.4, framealpha=0.95)

    # Right panel: exact `models/grpo.sel` token surrogate + Schulman KL
    rho = np.linspace(0.35, 1.85, 400)
    eps = 0.20
    beta = 0.04
    # If ref == old, nll - rnll = -log(rho) => kl_tok = 1/rho + log(rho) - 1
    kl_tok = (1.0 / rho) + np.log(rho) - 1.0

    def grpo_tok(r: np.ndarray, adv: float, with_kl: bool = True) -> np.ndarray:
        r_clip = np.clip(r, 1.0 - eps, 1.0 + eps)
        sur = np.maximum(-r * adv, -r_clip * adv)
        return sur + (beta * kl_tok if with_kl else 0.0)

    ax2.axvspan(1.0 - eps, 1.0 + eps, color="#eff6ff", alpha=0.85, label="PPO/GRPO trust band [1-eps, 1+eps]")
    ax2.axvline(1.0, color="#64748b", lw=0.9, ls=":")

    ax2.plot(rho, grpo_tok(rho, +1.2, True), color="#0f766e", lw=2.2, label="grpo_tok (A = +1.2, positive reaction)")
    ax2.plot(rho, grpo_tok(rho, +1.2, False), color="#0f766e", lw=1.2, ls="--", alpha=0.55, label="Unregularized clip only (A = +1.2)")
    ax2.plot(rho, grpo_tok(rho, -1.2, True), color="#dc2626", lw=2.2, label="grpo_tok (A = -1.2, pushback / re-ask)")
    ax2.plot(rho, 10.0 * beta * kl_tok, color="#7c3aed", lw=1.6, ls="-.", label="10x beta * Schulman KL >= 0")

    ax2.annotate(
        "Live M3 Ultra REPL update (models/grpo.sel):\n"
        "step=27,830 | obj=0.3539 | kl=0.0013\n"
        "val=1.3469 nats/c (rl=8, sft=8) -> ACCEPTED",
        xy=(1.20, float(grpo_tok(np.array([1.20]), +1.2, True)[0])),
        xytext=(0.43, -0.35),
        fontsize=7.7,
        color="#115e59",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#f0fdfa", "ec": "#5eead4", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.0},
    )

    ax2.set_xlim(0.35, 1.85)
    ax2.set_ylim(-1.65, 1.85)
    ax2.set_xlabel("Policy importance ratio rho_i = exp(old_nll_i - nll_i)", fontsize=9.0)
    ax2.set_ylabel("Per-token objective grpo_tok (models/grpo.sel)", fontsize=9.0)
    ax2.set_title(
        "2. Clipped GRPO + Schulman KL (models/grpo.sel)",
        fontsize=9.8,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.35, framealpha=0.95)

    fig.suptitle(
        "Continual Predictive-Sentiment GRPO on Metal: contextual reaction reward & models/grpo.sel surrogate",
        fontsize=10.6,
        fontweight="bold",
        y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_silicon_figure(out_png: Path) -> Path:
    """Render `results/silicon/silicon.png`:
      Left : Held-out cross-entropy ladder from `mumble` & `parrot` down to
             hard-label `talk` (34,112 weights), `models/taught.sel` soft
             distillation (`float64` & `Q5.11` integer RTL), and 2-layer teacher.
      Right: Lattice ECP5 (`LFE5U-25F`) synthesis footprint (`LUT4` &
             `MULT18X18D` DSP slices) across `babytalk`'s 3 verified chips.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.05), dpi=180)
    fig.patch.set_facecolor("white")

    rungs = [
        ("1-gram mumble\n(65 weights)", 3.044, "#94a3b8"),
        ("2-gram parrot\n(4,225 weights, RTL)", 2.298, "#64748b"),
        ("1-layer talk_lm.v\n(34,112 weights, hard xent)", 1.483, "#3b82f6"),
        ("taught.sel -> float64\n(34,112 weights, 0.5 soft)", 1.430, "#0f766e"),
        ("taught.sel -> Q5.11 RTL\n(unmodified talk_lm.v)", 1.430, "#0d9488"),
        ("2-layer char.sel teacher\n(111,360 weights, L=64)", 1.313, "#7c3aed"),
    ]
    y = np.arange(len(rungs))[::-1]
    vals = [r[1] for r in rungs]
    cols = [r[2] for r in rungs]
    bars = ax1.barh(y, vals, height=0.56, color=cols, edgecolor="#0f172a", linewidth=0.75)
    for bar, val in zip(bars, vals):
        ax1.text(
            val + 0.04,
            bar.get_y() + bar.get_height() * 0.5,
            f"{val:.3f} nats/c ({val / np.log(2.0):.2f} bpc)",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
        )

    ax1.annotate(
        "-0.053 nats/c in identical 34,112-weight\n"
        "talk_lm.v datapath (97.0% Q5.11 top-1\n"
        "parity, 0 saturation rails, 40-char exact)",
        xy=(1.430, 1.0),
        xytext=(2.42, 0.22),
        fontsize=7.65,
        color="#115e59",
        bbox={"boxstyle": "round,pad=0.30", "fc": "#f0fdfa", "ec": "#5eead4", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.05},
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rungs], fontsize=8.2, color="#0f172a")
    ax1.set_xlim(0.0, 4.85)
    ax1.set_xlabel("Held-out cross-entropy on TinyStories-297 (nats / char)", fontsize=9.0)
    ax1.set_title(
        "1. Soft distillation into babytalk's 34,112-weight chip",
        fontsize=9.8,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax1.grid(True, axis="x", alpha=0.25)

    # Right panel: Lattice ECP5-25F (`LFE5U-25F`: 24,288 LUT4, 28 MULT18X18D)
    chips = [
        "parrot_post.v\n(baked table)",
        "parrot_pre.v\n(on-chip learner)",
        "talk_lm.v\n(unshared MACs)",
        "talk_lm.v\n(state-shared MACs)",
    ]
    lut_pct = [100.0 * 3884 / 24288, 100.0 * 8606 / 24288, 100.0 * 14820 / 24288, 100.0 * 11940 / 24288]
    dsp_cnt = [1, 2, 26, 4]
    dsp_pct = [100.0 * d / 28.0 for d in dsp_cnt]

    x = np.arange(len(chips))
    w = 0.35
    ax2.axhline(100.0, color="#dc2626", lw=1.1, ls="--", label="Lattice ECP5 LFE5U-25F ceiling (24,288 LUT4 / 28 DSP)")
    b1 = ax2.bar(x - w * 0.52, lut_pct, width=w, color="#3b82f6", edgecolor="#0f172a", linewidth=0.75, label="LUT4 logic (% of 24,288)")
    b2 = ax2.bar(x + w * 0.52, dsp_pct, width=w, color="#0f766e", edgecolor="#0f172a", linewidth=0.75, label="MULT18X18D DSPs (% of 28)")

    for bar, pct in zip(b1, lut_pct):
        ax2.text(bar.get_x() + bar.get_width() * 0.5, pct + 2.0, f"{pct:.0f}%", ha="center", va="bottom", fontsize=7.7, color="#1e3a8a", fontweight="bold")
    for bar, pct, cnt in zip(b2, dsp_pct, dsp_cnt):
        ax2.text(bar.get_x() + bar.get_width() * 0.5, pct + 2.0, f"{cnt}/28", ha="center", va="bottom", fontsize=7.7, color="#115e59", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(chips, fontsize=8.1, color="#0f172a")
    ax2.set_ylim(0.0, 124.0)
    ax2.set_ylabel("LFE5U-25F resource utilization (%)", fontsize=9.0)
    ax2.set_title(
        "2. Yosys ECP5 synthesis & 3-referee RTL check",
        fontsize=9.8,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.4, framealpha=0.95)

    fig.suptitle(
        "models/taught.sel -> Q5.11 talk_lm.v: soft distillation & byte-for-byte Verilog verification (qref / Icarus / owaveform)",
        fontsize=10.4,
        fontweight="bold",
        y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render results/ gallery figures")
    ap.add_argument("--grpo-out", default=str(REPO_ROOT / "results" / "grpo" / "grpo.png"))
    ap.add_argument("--silicon-out", default=str(REPO_ROOT / "results" / "silicon" / "silicon.png"))
    ap.add_argument("--all", action="store_true", help="Also regenerate prototyping and provenance figures")
    args = ap.parse_args(argv)

    g_png = render_grpo_figure(Path(args.grpo_out))
    s_png = render_silicon_figure(Path(args.silicon_out))
    print(f"Wrote GRPO figure    -> {g_png}")
    print(f"Wrote Silicon figure -> {s_png}")

    if args.all:
        from experiments import plot_prototyping, trace_provenance

        plot_prototyping.main([])
        trace_provenance.main([])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
