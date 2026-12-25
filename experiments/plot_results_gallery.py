#!/usr/bin/env python3
"""Render deterministic gallery figures for `results/ladder/a2_prelim.png`,
`results/grpo/grpo.png`, and `results/silicon/silicon.png` (and optionally
regenerate all `results/` study figures in one command).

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
        "Mechanism smoke check (no RL effect claimed):\n"
        "step=27,830 | obj=0.3539 | kl=0.0013\n"
        "val=1.347 nats/c (rl=8, sft=8) -> ACCEPTED",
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
        "Continual GRPO (mechanism only; no measured RL effect yet): contextual reaction & models/grpo.sel",
        fontsize=10.3,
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


def render_ladder_a2_prelim_figure(
    out_png: Path,
    *,
    live_ckpt_root: Path | None = None,
) -> Path:
    """Render `results/ladder/a2_prelim.png`:
      Left : Single-pass `2.20B`-character in-loop (`128`-window) strided-tail
             trajectories on `models/bpe.sel` (`L = 128`, `505` chars) across
             all four completed Rung `A2` sizes (`A2_1M4` `2.93M`, `A2_5M` `6.86M`,
             `A2_20M` `23.01M`, and `A2_80M` `84.29M`).
      Right: Fixed-model data scaling (`A0 -> A1 -> A2_1M4` at `2.93M` weights)
             beside all four completed `2,081`-window `float64` points, the
             earlier 2-anchor pre-run band (`E_inf in 0.22..0.28`), the 3-point
             `df = 0` interpolant (`0.285 + 509 * N^(-0.561)`), and the 4-point
             `df = 1` single-pass fit (`0.259 + 68.9 * N^(-0.414)`, RMSE `0.0014`).
    """
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Verified in-loop (128-window) trajectories from Apple M3 Ultra `sel2metal-f32`
    a2_1m4_traj = [
        (0.275048, 0.504301),
        (0.550096, 0.467983),
        (0.825143, 0.448547),
        (1.100191, 0.435361),
        (1.375239, 0.427445),
        (1.650287, 0.415818),
        (1.925335, 0.409481),
        (2.199995, 0.405670),
    ]
    a2_5m_traj = [
        (0.275048, 0.472458),
        (0.550096, 0.430680),
        (0.825143, 0.404833),
        (1.100191, 0.391782),
        (1.375239, 0.380679),
        (1.650287, 0.371181),
        (1.925335, 0.364222),
        (2.199995, 0.357597),
    ]
    a2_20m_traj = [
        (0.183387, 0.480121),
        (0.366773, 0.419289),
        (0.550160, 0.394670),
        (0.733547, 0.380441),
        (0.916934, 0.368950),
        (1.100320, 0.362304),
        (1.283707, 0.349283),
        (1.467094, 0.342531),
        (1.650481, 0.333129),
        (1.833867, 0.327239),
        (2.017254, 0.322459),
        (2.199995, 0.319067),
    ]
    a2_80m_traj = [
        (0.091726, 0.604883),
        (0.183451, 0.466738),
        (0.275177, 0.424580),
        (0.366903, 0.398626),
        (0.458628, 0.381440),
        (0.550354, 0.371482),
        (0.642080, 0.360756),
        (0.733805, 0.354393),
        (0.825531, 0.345070),
        (0.917257, 0.341882),
        (1.008982, 0.337663),
        (1.100708, 0.329109),
        (1.192434, 0.328745),
        (1.284159, 0.322494),
        (1.375885, 0.317373),
        (1.467611, 0.312782),
        (1.559336, 0.309317),
        (1.651062, 0.306505),
        (1.742788, 0.301878),
        (1.834513, 0.298847),
        (1.926239, 0.295615),
        (2.017965, 0.292658),
        (2.109690, 0.291151),
        (2.199995, 0.290158),
    ]

    if live_ckpt_root is not None:
        latest_p = live_ckpt_root / "A2_80M_bpe" / "latest.json"
        if latest_p.exists():
            try:
                latest_meta = json.loads(latest_p.read_text(encoding="utf-8"))
                step_p = live_ckpt_root / "A2_80M_bpe" / str(latest_meta.get("latest", ""))
                if step_p.exists():
                    step_data = json.loads(step_p.read_text(encoding="utf-8"))
                    hist = step_data.get("history", [])
                    if hist:
                        a2_80m_traj = [
                            (float(h["chars_seen"]) / 1e9, float(h["tail_loss"]))
                            for h in hist
                        ]
            except Exception:
                pass

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.9, 5.35), dpi=180)
    fig.patch.set_facecolor("white")

    # Left panel: single-pass 2.20B-character trajectories (no general-English Shannon bound line)
    ax1.axhline(0.554228, color="#64748b", lw=1.0, ls="--", alpha=0.85)
    ax1.text(
        2.26,
        0.5575,
        "A1 @ 110M c (0.554)",
        ha="right",
        va="bottom",
        fontsize=7.3,
        color="#475569",
    )

    ax1.plot(
        [p[0] for p in a2_1m4_traj],
        [p[1] for p in a2_1m4_traj],
        "o-",
        color="#3b82f6",
        lw=1.95,
        ms=4.1,
        label="A2_1M4 (2.93M, 58m) -> 0.406 nats/c (2,081w)",
        zorder=3,
    )
    ax1.plot(
        [p[0] for p in a2_5m_traj],
        [p[1] for p in a2_5m_traj],
        "s-",
        color="#0f766e",
        lw=2.05,
        ms=4.2,
        label="A2_5M (6.86M, 131m) -> 0.360 nats/c (2,081w)",
        zorder=4,
    )
    ax1.plot(
        [p[0] for p in a2_20m_traj],
        [p[1] for p in a2_20m_traj],
        "D-",
        color="#7c3aed",
        lw=2.15,
        ms=4.3,
        label="A2_20M (23.01M, 289m) -> 0.323 nats/c (2,081w)",
        zorder=5,
    )
    ax1.plot(
        [p[0] for p in a2_80m_traj],
        [p[1] for p in a2_80m_traj],
        "^-",
        color="#dc2626",
        lw=2.2,
        ms=4.3,
        label="A2_80M (84.29M, 13.0h) -> 0.295 nats/c (2,081w)",
        zorder=6,
    )

    ax1.annotate(
        "All 4 single-pass runs complete (2.20B c):\n"
        "A2_80M reaches 0.295 nats/c (0.425 bpc)\n"
        "on 2,081w float64 holdout (0.290 on 128w)",
        xy=(2.199995, a2_80m_traj[-1][1]),
        xytext=(0.76, 0.468),
        fontsize=7.3,
        color="#7f1d1d",
        bbox={"boxstyle": "round,pad=0.30", "fc": "#fef2f2", "ec": "#fca5a5", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0},
    )

    ax1.set_xlim(0.0, 2.32)
    ax1.set_ylim(0.275, 0.635)
    ax1.set_xlabel("Streamed training characters across 2.23 GB TinyStories (billions)", fontsize=8.9)
    ax1.set_ylabel("In-loop held-out strided tail (nats / char, 128w)", fontsize=8.9)
    ax1.set_title(
        "1. Single-pass 2.20B-char trajectories (models/bpe.sel, L = 128)",
        fontsize=9.5,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=6.95, framealpha=0.95)

    # Right panel: all 4 completed 2,081-window float64 points + df=1 fit + df=0 & 2-pt history
    n1, l1 = 2_927_424.0, 0.40550487723071293
    n2, l2 = 6_856_192.0, 0.3599476958188212
    n3, l3 = 23_012_864.0, 0.3232328258093848
    n4, l4 = 84_288_768.0, 0.29470046417601165

    xs = np.geomspace(2.2e6, 1.12e8, 260)

    def _two_point_curve(e_inf: float) -> np.ndarray:
        alpha = -np.log((l2 - e_inf) / (l1 - e_inf)) / np.log(n2 / n1)
        coeff_a = (l1 - e_inf) * (n1 ** alpha)
        return e_inf + coeff_a * (xs ** (-alpha))

    y_shallow = _two_point_curve(0.22)
    y_steep = _two_point_curve(0.28)
    ax2.fill_between(
        xs,
        np.minimum(y_shallow, y_steep),
        np.maximum(y_shallow, y_steep),
        color="#ccfbf1",
        alpha=0.50,
        zorder=1,
        label="Prior 2-pt band (E_inf in 0.22..0.28 -> 0.281–0.301 @ 84M)",
    )

    # Earlier 3-point `df = 0` interpolant (`0.304` out-of-sample projection at 84.3M)
    e_inf_3pt = 0.2854869361976016
    coeff_a_3pt = 509.2327784971879
    alpha_3pt = 0.5609948183378414
    y_3pt = e_inf_3pt + coeff_a_3pt * (xs ** (-alpha_3pt))
    pred_80m_3pt = float(e_inf_3pt + coeff_a_3pt * (n4 ** (-alpha_3pt)))
    ax2.plot(
        xs,
        y_3pt,
        ":",
        color="#64748b",
        lw=1.35,
        zorder=2,
        label=f"3-pt df = 0 interpolant (proj {pred_80m_3pt:.3f} @ 84M)",
    )

    # Verified 4-point `df = 1` power-law fit (`judge_a2` in `A2_bpe_summary.json`)
    # plus `0.21..0.28` asymptote sensitivity band across N definitions (total vs core) & 0.003 jitter
    e_inf_4pt = 0.25920061561191393
    coeff_a_4pt = 68.93825264685982
    alpha_4pt = 0.4136643229600063
    y_4pt = e_inf_4pt + coeff_a_4pt * (xs ** (-alpha_4pt))
    ax2.axhspan(
        0.215,
        0.282,
        color="#fef3c7",
        alpha=0.55,
        zorder=0,
        label="E_inf sensitivity band (~0.21–0.28: core vs total N & jitter)",
    )
    ax2.plot(
        xs,
        y_4pt,
        "--",
        color="#0f766e",
        lw=1.9,
        zorder=4,
        label="4-pt total-N curve (df = 1: 0.259 + 68.9 * N^-0.414)",
    )
    ax2.axhline(
        e_inf_4pt,
        color="#0f766e",
        lw=0.95,
        ls="-.",
        alpha=0.75,
        zorder=2,
    )
    ax2.text(
        2.35e6,
        0.213,
        "1-pass L=128 E_inf ~ 0.21–0.28 nats/c (0.215 core N .. 0.259 total N, df = 1)",
        fontsize=6.75,
        va="top",
        color="#78350f",
    )

    # Fixed-N data scaling stack at N = 2.93M (`A0 -> A1 -> A2_1M4`)
    ax2.plot(
        [n1, n1, n1],
        [0.832595, 0.554228, l1],
        ":",
        color="#64748b",
        lw=1.3,
        zorder=2,
    )
    ax2.scatter(
        [n1, n1],
        [0.832595, 0.554228],
        s=36,
        facecolors="white",
        edgecolors="#3b82f6",
        linewidths=1.5,
        zorder=4,
        label="Same 2.93M model @ A0 (17.2M c) & A1 (110M c)",
    )
    ax2.text(n1 * 1.07, 0.833, "A0 (17.2M c): 0.833", fontsize=7.2, va="center", color="#334155")
    ax2.text(n1 * 1.07, 0.554, "A1 (110M c): 0.554", fontsize=7.2, va="center", color="#334155")

    # Verified 1-pass `2.20B`-char points (`2,081` windows, float64)
    ax2.scatter(
        [n1, n2, n3, n4],
        [l1, l2, l3, l4],
        s=60,
        color=["#3b82f6", "#0f766e", "#7c3aed", "#dc2626"],
        edgecolors="#0f172a",
        linewidths=0.9,
        zorder=5,
        label="Completed 1-pass float64 holdout (2,081w)",
    )
    ax2.text(n1 * 1.05, l1 + 0.020, "A2_1M4\n0.406", fontsize=7.35, fontweight="bold", color="#1e3a8a")
    ax2.text(n2 * 1.05, l2 + 0.018, "A2_5M\n0.360", fontsize=7.35, fontweight="bold", color="#115e59")
    ax2.text(n3 * 0.94, l3 + 0.020, "A2_20M\n0.323", fontsize=7.35, ha="center", va="bottom", fontweight="bold", color="#5b21b6")
    ax2.text(
        n4 * 0.96,
        l4 + 0.023,
        "A2_80M\n0.295 (0.425 bpc)",
        fontsize=7.35,
        ha="right",
        va="bottom",
        fontweight="bold",
        color="#991b1b",
    )

    ax2.set_xscale("log")
    ax2.set_xlim(2.1e6, 1.18e8)
    ax2.set_ylim(0.192, 0.89)
    ax2.set_xlabel("Total parameters N in models/bpe.sel (log scale, V = 4,096)", fontsize=8.9)
    ax2.set_ylabel("Full-holdout strided tail (nats / char)", fontsize=8.9)
    ax2.set_title(
        "2. Four 1-pass A2 sizes & E_inf ~ 0.21–0.28 band (df = 1)",
        fontsize=9.35,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="upper right", fontsize=6.55, framealpha=0.95)

    ax2_bpc = ax2.twinx()
    y0, y1 = ax2.get_ylim()
    ax2_bpc.set_ylim(y0 / float(np.log(2.0)), y1 / float(np.log(2.0)))
    ax2_bpc.set_ylabel("bits / char (bpc)", fontsize=8.5, color="#475569")
    ax2_bpc.tick_params(axis="y", labelsize=7.8, colors="#475569")

    fig.suptitle(
        "Ladder A · Rung A2 on 2.23 GB TinyStories: 4 single-pass sizes complete (df = 1 fit; multi-pass A3/A4 pending)",
        fontsize=10.15,
        fontweight="bold",
        y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_epochs_control_figure(out_png: Path) -> Path:
    """Render `results/epochs/blind50_control.png`:
      Left : Max verbatim LCS (`mean ± std`) across `400` held-out TinyStories
             stories (full and length-matched ~295-char continuations) beside
             `prompts/blind_50.txt` greedy and 3-seed sampled continuations against
             both `T_train400` (`392.0M` c) and `T_valid` (`21.5M` c).
      Right: Fraction of passages with `LCS >= 48` chars and mean novel 32-gram %
             comparing seen vs. unseen models and untouched held-out stories.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.25), dpi=180)
    fig.patch.set_facecolor("white")

    groups = [
        "400 held-out stories\n(full, ~800c, unseen)",
        "400 held-out stories\n(len-matched, ~290c, unseen)",
        "train400 (2.41x passes)\nblind_50 greedy (n=50)",
        "train400 (2.41x passes)\nblind_50 sampled (3x50)",
        "valid (45.2x passes)\nblind_50 greedy (n=50)",
        "valid (45.2x passes)\nblind_50 sampled (3x50)",
    ]
    # Against T_train400 (392.0M chars): train400 is SEEN, valid is UNSEEN
    lcs_392 = [73.7, 53.5, 52.4, 48.8, 55.3, 49.6]
    std_392 = [23.1, 16.3, 15.3, 15.1, 18.0, 15.3]
    # Against T_valid (21.5M chars): valid is SEEN, train400 is UNSEEN
    lcs_21 = [59.5, 41.9, 45.6, 41.1, 49.0, 43.1]
    std_21 = [17.5, 13.3, 13.5, 12.0, 16.3, 13.5]

    y = np.arange(len(groups))[::-1]
    h = 0.34
    ax1.axvline(48.0, color="#dc2626", lw=1.1, ls="--", zorder=2, label="PLAN.md 48-char LCS threshold")
    ax1.barh(
        y + h * 0.52,
        lcs_392,
        xerr=std_392,
        height=h,
        color="#0f766e",
        edgecolor="#0f172a",
        linewidth=0.75,
        error_kw={"ecolor": "#115e59", "elinewidth": 1.0, "capsize": 2.6},
        label="Against 392.0M-char train400 split",
        zorder=4,
    )
    ax1.barh(
        y - h * 0.52,
        lcs_21,
        xerr=std_21,
        height=h,
        color="#3b82f6",
        edgecolor="#0f172a",
        linewidth=0.75,
        error_kw={"ecolor": "#1e3a8a", "elinewidth": 1.0, "capsize": 2.6},
        label="Against 21.5M-char valid split",
        zorder=3,
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(groups, fontsize=8.0, color="#0f172a")
    ax1.set_xlim(0.0, 112.0)
    ax1.set_xlabel("Max verbatim substring length LCS (chars, mean ± across-passage std)", fontsize=8.7)
    ax1.set_title(
        "1. Max verbatim LCS: held-out stories vs. 50 blind prompts",
        fontsize=9.1,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax1.grid(True, axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.3, framealpha=0.95)

    # Right panel: % passages >= 48c (against 392.0M vs 21.5M) on length-matched ~290c passages
    short_labels = [
        "400 held-out\n(len-matched)",
        "train400 (2.4x)\nsampled (3x50)",
        "valid (45.2x)\nsampled (3x50)",
        "train400 (2.4x)\ngreedy (n=50)",
        "valid (45.2x)\ngreedy (n=50)",
    ]
    ge48_392 = [60.5, 48.0, 50.0, 70.0, 62.0]  # train400 seen, valid unseen
    ge48_21 = [27.8, 24.7, 33.3, 46.0, 48.0]   # valid seen, train400 unseen
    x = np.arange(len(short_labels))
    w = 0.35
    b1 = ax2.bar(
        x - w * 0.52,
        ge48_392,
        width=w,
        color="#0f766e",
        edgecolor="#0f172a",
        linewidth=0.75,
        label="Against 392.0M-char train400 (60.5% of held-out >= 48c)",
    )
    b2 = ax2.bar(
        x + w * 0.52,
        ge48_21,
        width=w,
        color="#3b82f6",
        edgecolor="#0f172a",
        linewidth=0.75,
        label="Against 21.5M-char valid (27.8% of held-out >= 48c)",
    )
    for bar, pct in zip(b1, ge48_392):
        ax2.text(bar.get_x() + bar.get_width() * 0.5, pct + 1.4, f"{pct:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#115e59", fontweight="bold")
    for bar, pct in zip(b2, ge48_21):
        ax2.text(bar.get_x() + bar.get_width() * 0.5, pct + 1.4, f"{pct:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#1e3a8a", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7.9, color="#0f172a")
    ax2.set_ylim(0.0, 88.0)
    ax2.set_ylabel("Passages with max verbatim LCS >= 48 chars (%)", fontsize=8.8)
    ax2.set_title(
        "2. Passages with LCS >= 48 chars (% on ~290c slices)",
        fontsize=9.1,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.3, framealpha=0.95)

    fig.suptitle(
        "Phase 2 control (results/epochs/): 400 untouched held-out stories vs. 50 blind prompts (greedy & 3-seed sampled)",
        fontsize=10.2,
        fontweight="bold",
        y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_grpo_control_figure(out_png: Path) -> Path:
    """Render `results/grpo/grpo_control.png`:
      Left : Pre-registered 200-turn x 3-seed held-out `eval24` stateless reaction
             score (`[-1, +1]`) and `chat_val` (`nats/char`) across `frozen`,
             `shuffled_grpo`, and `real_grpo` (null result vs. shuffled control).
      Right: Sycophancy / flattery check (agreement & politeness phrases per 100
             reply words) and final `AdaptiveSentimentEMA` baseline shift (`+0.28`
             saturation under `real_grpo`).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.15), dpi=180)
    fig.patch.set_facecolor("white")

    conds = ["frozen\n(turn 0, G=1)", "shuffled_grpo\n(200 turns, 3 seeds)", "real_grpo\n(200 turns, 3 seeds)"]
    x = np.arange(len(conds))
    w = 0.34

    greedy_mu = [0.495, 0.487, 0.414]
    greedy_sd = [0.000, 0.071, 0.043]
    samp_mu = [0.619, 0.607, 0.502]
    samp_sd = [0.000, 0.077, 0.059]

    b1 = ax1.bar(
        x - w * 0.52,
        greedy_mu,
        yerr=greedy_sd,
        width=w,
        color="#3b82f6",
        edgecolor="#0f172a",
        linewidth=0.75,
        capsize=3.5,
        label="Held-out eval24 greedy (G=1, stateless judge)",
    )
    b2 = ax1.bar(
        x + w * 0.52,
        samp_mu,
        yerr=samp_sd,
        width=w,
        color="#0f766e",
        edgecolor="#0f172a",
        linewidth=0.75,
        capsize=3.5,
        label="Held-out eval24 sampled (G=1, stateless judge)",
    )
    for bar, mu in zip(b1, greedy_mu):
        ax1.text(bar.get_x() + bar.get_width() * 0.5, mu + 0.082, f"{mu:+.2f}", ha="center", va="bottom", fontsize=7.6, color="#1e3a8a", fontweight="bold")
    for bar, mu in zip(b2, samp_mu):
        ax1.text(bar.get_x() + bar.get_width() * 0.5, mu + 0.085, f"{mu:+.2f}", ha="center", va="bottom", fontsize=7.6, color="#115e59", fontweight="bold")

    ax1.annotate(
        "Null vs. shuffled control:\n"
        "real - shuffled = -0.105 (std 0.077)\n"
        "chat_val held flat: 1.228 -> 1.231 ± 0.004",
        xy=(2 + w * 0.52, 0.502),
        xytext=(0.72, 0.14),
        fontsize=7.6,
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.30", "fc": "#f8fafc", "ec": "#94a3b8", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.0},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(conds, fontsize=8.1, color="#0f172a")
    ax1.set_ylim(0.0, 0.86)
    ax1.set_ylabel("Stateless reaction score on 24 unseen prompts", fontsize=8.8)
    ax1.set_title(
        "1. Held-out 24-prompt reaction score (G=1, 3 seeds)",
        fontsize=9.2,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.3, framealpha=0.95)

    # Right panel: Flattery density (per 100 words) across online G=4, online G=1, and held-out greedy
    flat_labels = [
        "frozen\nonline G=1",
        "frozen\nonline G=4",
        "shuffled_grpo\nonline G=4",
        "real_grpo\nonline G=4",
        "shuffled_grpo\neval24 greedy",
        "real_grpo\neval24 greedy",
    ]
    flat_mu = [0.592, 0.579, 0.500, 0.530, 0.413, 0.397]
    flat_sd = [0.086, 0.078, 0.049, 0.045, 0.120, 0.223]
    fx = np.arange(len(flat_labels))
    fb = ax2.bar(
        fx,
        flat_mu,
        yerr=flat_sd,
        width=0.56,
        color=["#cbd5e1", "#94a3b8", "#60a5fa", "#14b8a6", "#93c5fd", "#2dd4bf"],
        edgecolor="#0f172a",
        linewidth=0.75,
        capsize=3.2,
    )
    for bar, mu, sd in zip(fb, flat_mu, flat_sd):
        ax2.text(bar.get_x() + bar.get_width() * 0.5, mu + sd + 0.03, f"{mu:.2f}", ha="center", va="bottom", fontsize=7.5, color="#0f172a", fontweight="bold")

    ax2.annotate(
        "No runaway sycophancy on mixed prompts\n"
        "(0.53 vs 0.59/100w); AdaptiveSentimentEMA\n"
        "saturated at +0.28 clamp on all 3 real_grpo seeds",
        xy=(3, 0.530),
        xytext=(0.25, 0.86),
        fontsize=7.55,
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.30", "fc": "#f0fdfa", "ec": "#5eead4", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.0},
    )
    ax2.set_xticks(fx)
    ax2.set_xticklabels(flat_labels, fontsize=7.6, color="#0f172a")
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Agreement & praise phrases per 100 reply words", fontsize=8.8)
    ax2.set_title(
        "2. Sycophancy / flattery check across 200-turn sessions",
        fontsize=9.2,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax2.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Phase 2 control (results/grpo/): 200-turn x 3-seed scripted-user & shuffled-reward benchmark (mechanism only)",
        fontsize=10.1,
        fontweight="bold",
        y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_dream_step0_figure(out_png: Path) -> Path:
    """Render `results/grpo/dream_step0.png` (`docs/DREAM.md` & `docs/PREDICTIONS.md` §3):
      Left : Behavioral Turn-2 rule compliance (`3` seeds x `40` items) comparing
             `resample_bare`, `mismatched_correction`, and `true_correction` across
             `4.20M` (`plays`, `oasst2`) and `70.04M` (`simplewiki_max`).
      Right: Bias-free external-reference content-specific NLL gap (`Test B1`,
             95% bootstrap CI) vs. naive model-sampled gap (`Test B2`, dominated
             by Gibbs self-sampling inflation at `4.20M`).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.25), dpi=180)
    fig.patch.set_facecolor("white")

    ckpts = [
        "4.20M plays\n(113 CC0 plays)",
        "4.20M oasst2\n(45.2x passes)",
        "70.04M simplewiki\n(0.20x passes)",
    ]
    x = np.arange(len(ckpts))
    w = 0.25

    bare_mu = [14.68, 3.92, 6.14]
    bare_sd = [1.97, 1.39, 2.24]
    mis_mu = [16.02, 10.78, 11.36]
    mis_sd = [0.52, 3.67, 2.38]
    true_mu = [12.34, 12.75, 19.84]
    true_sd = [3.46, 3.67, 1.73]

    b1 = ax1.bar(
        x - w,
        bare_mu,
        yerr=bare_sd,
        width=w,
        color="#cbd5e1",
        edgecolor="#0f172a",
        linewidth=0.75,
        capsize=3.0,
        label="resample_bare (User: q -> retry)",
    )
    b2 = ax1.bar(
        x,
        mis_mu,
        yerr=mis_sd,
        width=w,
        color="#60a5fa",
        edgecolor="#0f172a",
        linewidth=0.75,
        capsize=3.0,
        label="mismatched_correction (other rule)",
    )
    b3 = ax1.bar(
        x + w,
        true_mu,
        yerr=true_sd,
        width=w,
        color="#0f766e",
        edgecolor="#0f172a",
        linewidth=0.75,
        capsize=3.0,
        label="true_correction (violated rule)",
    )

    for bars, col in ((b1, "#475569"), (b2, "#1e3a8a"), (b3, "#115e59")):
        for bar in bars:
            h_v = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() * 0.5,
                h_v + 3.8,
                f"{h_v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color=col,
            )

    ax1.annotate(
        "4.20M oasst2: +6.9 pp is generic\n"
        "multi-turn framing (3.9% -> 10.8%);\n"
        "true - mismatched = +2.0 pp (null)",
        xy=(1.0, 10.78),
        xytext=(0.04, 24.8),
        fontsize=7.35,
        color="#1e293b",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#f8fafc", "ec": "#94a3b8", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.95},
    )
    ax1.annotate(
        "70.04M simplewiki: +8.5 pp over\n"
        "mismatched (3.6x seed SD) ->\n"
        "PASSES Gate S0-Behav",
        xy=(2.0 + w, 19.84),
        xytext=(1.32, 27.6),
        fontsize=7.35,
        color="#115e59",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#f0fdfa", "ec": "#5eead4", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.0},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(ckpts, fontsize=8.1, color="#0f172a")
    ax1.set_ylim(0.0, 35.5)
    ax1.set_ylabel("Turn-2 rule satisfaction on bounced items (%)", fontsize=8.8)
    ax1.set_title(
        "1. Test A: Turn-2 behavioral compliance (3 seeds x 40 items)",
        fontsize=9.2,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.15, framealpha=0.95)

    # Right panel: Bias-free external reference Delta_specific (B1) vs self-sampled (B2)
    b1_spec = [-0.0170, 0.0019, 0.0257]
    b1_lo = [-0.0439, -0.0423, 0.0067]
    b1_hi = [0.0097, 0.0433, 0.0471]

    b2_spec = [0.0900, 0.2133, 0.0869]
    b2_lo = [0.0498, 0.1702, 0.0659]
    b2_hi = [0.1303, 0.2532, 0.1106]

    ax2.axhline(0.0, color="#64748b", lw=0.95, zorder=1)
    ax2.axhline(
        0.010,
        color="#dc2626",
        lw=1.1,
        ls="--",
        zorder=2,
        label="Gate S0-NLL 95%-CI lower-bound bar (+0.010 nats/c)",
    )

    w2 = 0.32
    ax2.bar(
        x - w2 * 0.54,
        b1_spec,
        yerr=[
            [m - lo for m, lo in zip(b1_spec, b1_lo)],
            [hi - m for m, hi in zip(b1_spec, b1_hi)],
        ],
        width=w2,
        color="#0f766e",
        edgecolor="#0f172a",
        linewidth=0.75,
        capsize=3.2,
        label="Test B1: fixed human reference y* (bias-free, 95% CI)",
        zorder=4,
    )
    ax2.bar(
        x + w2 * 0.54,
        b2_spec,
        yerr=[
            [m - lo for m, lo in zip(b2_spec, b2_lo)],
            [hi - m for m, hi in zip(b2_spec, b2_hi)],
        ],
        width=w2,
        color="#f59e0b",
        alpha=0.82,
        edgecolor="#0f172a",
        linewidth=0.75,
        capsize=3.2,
        label="Test B2: self-sampled y_acc (inflated by Gibbs bias)",
        zorder=3,
    )

    for idx_c, (m1, hi1, lo1) in enumerate(zip(b1_spec, b1_hi, b1_lo)):
        y_txt = (hi1 + 0.008) if m1 >= 0 else (lo1 - 0.022)
        ax2.text(
            idx_c - w2 * 0.54,
            y_txt,
            f"{m1:+.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#115e59",
        )
    for idx_c, (m2, hi2) in enumerate(zip(b2_spec, b2_hi)):
        ax2.text(
            idx_c + w2 * 0.54,
            hi2 + 0.007,
            f"{m2:+.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#92400e",
        )

    ax2.annotate(
        "Gibbs self-sampling trap on 4.20M oasst2:\n"
        "self-sampled B2 = +0.213 nats/c, whereas\n"
        "bias-free B1 = +0.002 [-0.042, +0.043] (null!)",
        xy=(1.0 + w2 * 0.54, 0.2133),
        xytext=(-0.44, 0.215),
        fontsize=7.2,
        color="#78350f",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#fffbeb", "ec": "#fcd34d", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#d97706", "lw": 0.95},
    )
    ax2.annotate(
        "70.04M B1 = +0.026 [+0.007, +0.047]:\n"
        "CI > 0, but CI_lo +0.007 < +0.010 bar\n"
        "-> STOP at Step 0 until >1-pass 70M",
        xy=(2.0 - w2 * 0.54, 0.0471),
        xytext=(1.33, 0.165),
        fontsize=7.2,
        color="#115e59",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#f0fdfa", "ec": "#5eead4", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 0.95},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(ckpts, fontsize=8.1, color="#0f172a")
    ax2.set_ylim(-0.082, 0.355)
    ax2.set_ylabel("Content-specific gap: NLL(mismatch) - NLL(true) (nats/c)", fontsize=8.7)
    ax2.set_title(
        "2. Test B1 vs. B2: specific ICL gap & Gibbs inflation",
        fontsize=9.2,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=6.95, framealpha=0.95)

    fig.suptitle(
        "Dream-Phase Step 0 (docs/DREAM.md): 4.20M has zero specific ICL gap; 0.20-pass 70.04M turns positive (+0.026 nats/c, +8.5 pp)",
        fontsize=9.95,
        fontweight="bold",
        y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_ladder_a3_prelim_figure(
    out_png: Path,
    *,
    live_ckpt_root: Path | None = None,
) -> Path:
    """Render `results/ladder/a3_prelim.png` (`docs/PREDICTIONS.md` §4):
      Left : Active zoom (`0` to `2.85B` chars, crossing the `2.20B` Pass-1
             boundary into Pass 2) comparing in-progress 4-pass `A3_40M`
             (`44.63M` weights, `L = 128`) against the four completed 1-pass
             `A2` trajectories (`A2_1M4`..`A2_80M`).
      Right: Full 4-pass (`8.80B`-character) horizon, 1-pass vs. 4-pass cosine
             learning-rate cooldown schedule (explaining why 4-pass `A3_40M`
             stays at `81.5%` peak LR at `2.75B` chars before annealing across
             Passes 2–4), and the pre-registered `A3_40M` / `A4_80M` band.
    """
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a2_1m4_traj = [
        (0.275048, 0.504301),
        (0.550096, 0.467983),
        (0.825143, 0.448547),
        (1.100191, 0.435361),
        (1.375239, 0.427445),
        (1.650287, 0.415818),
        (1.925335, 0.409481),
        (2.199995, 0.405670),
    ]
    a2_5m_traj = [
        (0.275048, 0.472458),
        (0.550096, 0.430680),
        (0.825143, 0.404833),
        (1.100191, 0.391782),
        (1.375239, 0.380679),
        (1.650287, 0.371181),
        (1.925335, 0.364222),
        (2.199995, 0.357597),
    ]
    a2_20m_traj = [
        (0.183387, 0.480121),
        (0.366773, 0.419289),
        (0.550160, 0.394670),
        (0.733547, 0.380441),
        (0.916934, 0.368950),
        (1.100320, 0.362304),
        (1.283707, 0.349283),
        (1.467094, 0.342531),
        (1.650481, 0.333129),
        (1.833867, 0.327239),
        (2.017254, 0.322459),
        (2.199995, 0.319067),
    ]
    a2_80m_traj = [
        (0.091726, 0.604883),
        (0.183451, 0.466738),
        (0.275177, 0.424580),
        (0.366903, 0.398626),
        (0.458628, 0.381440),
        (0.550354, 0.371482),
        (0.642080, 0.360756),
        (0.733805, 0.354393),
        (0.825531, 0.345070),
        (0.917257, 0.341882),
        (1.008982, 0.337663),
        (1.100708, 0.329109),
        (1.192434, 0.328745),
        (1.284159, 0.322494),
        (1.375885, 0.317373),
        (1.467611, 0.312782),
        (1.559336, 0.309317),
        (1.651062, 0.306505),
        (1.742788, 0.301878),
        (1.834513, 0.298847),
        (1.926239, 0.295615),
        (2.017965, 0.292658),
        (2.109690, 0.291151),
        (2.199995, 0.290158),
    ]

    # Verified M3 Ultra `A3_40M` in-loop (`128`-window) trajectory through Chunk 25 / 32 (`step 106,450`)
    a3_40m_traj = [
        (0.275048, 0.436313, 4.998082e-4),
        (0.550096, 0.392005, 4.977568e-4),
        (0.825143, 0.371503, 4.934784e-4),
        (1.100191, 0.365014, 4.870159e-4),
        (1.375239, 0.361545, 4.784339e-4),
        (1.650287, 0.356309, 4.678180e-4),
        (1.925335, 0.356792, 4.552746e-4),
        (2.200383, 0.352286, 4.409289e-4),
        (2.475430, 0.349454, 4.249243e-4),
        (2.750478, 0.349290, 4.074210e-4),
        (3.025526, 0.348679, 3.885938e-4),
        (3.300574, 0.347222, 3.686309e-4),
        (3.575622, 0.344017, 3.477321e-4),
        (3.850669, 0.342213, 3.261061e-4),
        (4.125717, 0.337497, 3.039692e-4),
        (4.400765, 0.336351, 2.815427e-4),
        (4.675813, 0.338809, 2.590508e-4),
        (4.950861, 0.335310, 2.367183e-4),
        (5.225908, 0.337532, 2.147685e-4),
        (5.500956, 0.331740, 1.934209e-4),
        (5.776004, 0.329883, 1.728889e-4),
        (6.051052, 0.329996, 1.533776e-4),
        (6.326100, 0.327322, 1.350823e-4),
        (6.601148, 0.321852, 1.181857e-4),
        (6.876195, 0.322511, 1.028569e-4),
        (7.151243, 0.318140, 8.924897e-5),
        (7.426291, 0.315290, 7.749805e-5),
        (7.701339, 0.308986, 6.772160e-5),
        (7.976387, 0.307284, 6.001735e-5),
    ]
    step_a3 = 123482
    elapsed_h = 104912.15 / 3600.0

    a2_80m_cuda_traj: list[tuple[float, float]] = [
        (0.006460, 1.460232),
        (0.022931, 0.917306),
        (0.045863, 0.722987),
        (0.068794, 0.624356),
        (0.091726, 0.568814),
        (0.114657, 0.520188),
        (0.137589, 0.489763),
        (0.160520, 0.466787),
        (0.183451, 0.448608),
        (0.206383, 0.435666),
        (0.229314, 0.420301),
        (0.252246, 0.413258),
        (0.275177, 0.406405),
        (0.298108, 0.396071),
        (0.321040, 0.397449),
        (0.343971, 0.389794),
        (0.366903, 0.384275),
        (0.389834, 0.379692),
    ]
    step_cuda = 12070
    if live_ckpt_root is not None:
        latest_p = live_ckpt_root / "A3_40M_bpe" / "latest.json"
        if latest_p.exists():
            try:
                latest_meta = json.loads(latest_p.read_text(encoding="utf-8"))
                step_p = live_ckpt_root / "A3_40M_bpe" / str(latest_meta.get("latest", ""))
                if step_p.exists():
                    step_data = json.loads(step_p.read_text(encoding="utf-8"))
                    hist = step_data.get("history", [])
                    if hist:
                        a3_40m_traj = [
                            (float(h["chars_seen"]) / 1e9, float(h["tail_loss"]), float(h["lr"]))
                            for h in hist
                        ]
                        step_a3 = int(step_data.get("step", step_a3))
                        elapsed_h = float(hist[-1].get("elapsed_s", elapsed_h * 3600.0)) / 3600.0
            except Exception:
                pass
        cuda_p = live_ckpt_root / "A2_80M_bpe_cuda" / "latest.json"
        if cuda_p.exists():
            try:
                c_meta = json.loads(cuda_p.read_text(encoding="utf-8"))
                c_step_p = live_ckpt_root / "A2_80M_bpe_cuda" / str(c_meta.get("latest", ""))
                if c_step_p.exists():
                    c_data = json.loads(c_step_p.read_text(encoding="utf-8"))
                    c_hist = c_data.get("history", [])
                    if c_hist:
                        a2_80m_cuda_traj = [
                            (float(h["chars_seen"]) / 1e9, float(h["tail_loss"]))
                            for h in c_hist
                        ]
                        step_cuda = int(c_data.get("step", 0))
            except Exception:
                pass

    n_chunks = len(a3_40m_traj)
    c_last, l_last, lr_last = a3_40m_traj[-1]
    cur_passes = c_last / 2.20
    pct_total = 100.0 * float(step_a3) / 136232.0
    pct_peak_lr = 100.0 * lr_last / 5e-4
    x_zoom_max = max(2.85, min(9.0, c_last + 0.30))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.35), dpi=180)
    fig.patch.set_facecolor("white")

    # Left panel: active zoom across Passes 1–3 (no general-English Shannon line)
    for p_idx in (1, 2, 3):
        xp = 2.20 * p_idx
        if xp < x_zoom_max - 0.05:
            ax1.axvline(xp, color="#94a3b8", lw=1.0, ls=":")
            ax1.text(xp - 0.05, 0.605 if p_idx == 1 else 0.435, f"Pass {p_idx} -> {p_idx + 1}\n({xp:.2f}B c)", fontsize=6.7, ha="right", va="top", color="#475569")

    ax1.plot([p[0] for p in a2_1m4_traj], [p[1] for p in a2_1m4_traj], "o-", color="#3b82f6", lw=1.7, ms=3.8, alpha=0.85, label="A2_1M4 (2.93M, 1-pass -> 0.406)")
    ax1.plot([p[0] for p in a2_5m_traj], [p[1] for p in a2_5m_traj], "s-", color="#0f766e", lw=1.8, ms=3.9, alpha=0.85, label="A2_5M (6.86M, 1-pass -> 0.360)")
    ax1.plot([p[0] for p in a2_20m_traj], [p[1] for p in a2_20m_traj], "D-", color="#7c3aed", lw=1.9, ms=4.0, alpha=0.90, label="A2_20M (23.01M, 1-pass -> 0.323)")
    ax1.plot([p[0] for p in a2_80m_traj], [p[1] for p in a2_80m_traj], "^-", color="#dc2626", lw=2.0, ms=4.1, alpha=0.90, label="A2_80M (84.29M, 1-pass -> 0.295)")
    ax1.plot(
        [p[0] for p in a3_40m_traj],
        [p[1] for p in a3_40m_traj],
        "*-",
        color="#d97706",
        lw=2.5,
        ms=7.0,
        zorder=8,
        label=f"A3_40M in progress (44.63M, {cur_passes:.2f}x passes: {l_last:.3f})",
    )
    if a2_80m_cuda_traj:
        ax1.plot(
            [p[0] for p in a2_80m_cuda_traj],
            [min(0.618, p[1]) for p in a2_80m_cuda_traj],
            "P-",
            color="#059669",
            lw=2.4,
            ms=7.2,
            markeredgecolor="#064e3b",
            markeredgewidth=0.6,
            zorder=9,
            label=f"A2_80M CUDA cross-check (84.29M, step {step_cuda:,}: {a2_80m_cuda_traj[-1][1]:.3f})",
        )

    ax1.annotate(
        f"In-progress A3_40M (Chunk {n_chunks}/32, step {step_a3:,}):\n"
        f"{c_last:.2f}B / 8.80B c ({cur_passes:.2f}x passes, {pct_total:.1f}% total)\n"
        f"128w tail = {l_last:.3f} nats/c ({l_last / np.log(2.0):.3f} bpc)\n"
        f"lr = {lr_last * 1e4:.2f}e-4 ({pct_peak_lr:.1f}% peak LR; cooldown in Passes 2–4)",
        xy=(c_last, l_last),
        xytext=(0.56, 0.476),
        fontsize=7.15,
        color="#78350f",
        bbox={"boxstyle": "round,pad=0.30", "fc": "#fffbeb", "ec": "#f59e0b", "lw": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#d97706", "lw": 1.15},
    )

    ax1.set_xlim(0.0, x_zoom_max)
    ax1.set_ylim(0.275, 0.625)
    ax1.set_xlabel("Streamed training characters (billions)", fontsize=8.9)
    ax1.set_ylabel("In-loop held-out strided tail (nats / char, 128w)", fontsize=8.9)
    ax1.set_title(
        f"1. Active zoom (0 to {x_zoom_max:.2f}B c): 4-pass A3_40M vs. 1-pass A2",
        fontsize=9.35,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=6.85, framealpha=0.95)

    # Right panel: full 4-pass (8.80B-char) horizon + cosine LR cooldown + pre-registered band
    for p_idx in (1, 2, 3, 4):
        x_pass = 2.20 * p_idx
        ax2.axvline(x_pass, color="#cbd5e1", lw=0.95, ls=":")
        y_lbl = 0.605 if p_idx == 1 else 0.525
        ax2.text(x_pass - 0.08, y_lbl, f"Pass {p_idx}\n({x_pass:.1f}B)", fontsize=6.9, ha="right", va="top", color="#64748b")

    ax2.scatter(
        [2.20, 2.20, 2.20, 2.20],
        [0.405505, 0.359948, 0.323233, 0.294700],
        s=38,
        color=["#3b82f6", "#0f766e", "#7c3aed", "#dc2626"],
        edgecolors="#0f172a",
        linewidths=0.8,
        zorder=5,
        label="Completed 1-pass A2 endpoints @ 2.20B c (2,081w)",
    )
    ax2.text(2.30, 0.2947, "A2_80M 1-pass: 0.295", fontsize=7.0, va="center", color="#991b1b", fontweight="bold")

    ax2.fill_between(
        [8.15, 8.95],
        [0.278, 0.278],
        [0.292, 0.292],
        color="#fef3c7",
        edgecolor="#f59e0b",
        alpha=0.75,
        zorder=2,
        label="Pre-registered A3_40M band (0.278–0.292 @ 8.80B c)",
    )
    ax2.scatter([8.80], [0.285], marker="D", s=46, facecolors="white", edgecolors="#d97706", linewidths=1.6, zorder=6)
    ax2.text(8.68, 0.268, "A3_40M pred: 0.285\n(A4_80M pred: 0.278)", fontsize=7.05, ha="right", va="top", color="#92400e", fontweight="bold")

    ax2.plot(
        [p[0] for p in a3_40m_traj],
        [p[1] for p in a3_40m_traj],
        "*-",
        color="#d97706",
        lw=2.4,
        ms=7.0,
        zorder=7,
        label=f"A3_40M live ({n_chunks}/32 chunks, {elapsed_h:.1f}h elapsed)",
    )
    if a2_80m_cuda_traj:
        ax2.plot(
            [p[0] for p in a2_80m_cuda_traj],
            [min(0.618, p[1]) for p in a2_80m_cuda_traj],
            "P-",
            color="#059669",
            lw=2.3,
            ms=7.0,
            markeredgecolor="#064e3b",
            markeredgewidth=0.6,
            zorder=8,
            label=f"A2_80M CUDA live (step {step_cuda:,})",
        )

    ax2_lr = ax2.twinx()
    steps_1p = np.linspace(1, 34058, 250)
    chars_1p = steps_1p * 128 * 128 * 3.9426 / 1e9
    lr_1p = np.where(
        steps_1p <= 1500,
        6e-4 * steps_1p / 1500.0,
        6e-4 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (steps_1p - 1500) / (34058 - 1500)))),
    )

    steps_4p = np.linspace(1, 136232, 400)
    chars_4p = steps_4p * 128 * 128 * 3.9426 / 1e9
    lr_4p = np.where(
        steps_4p <= 2500,
        5e-4 * steps_4p / 2500.0,
        5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (steps_4p - 2500) / (136232 - 2500)))),
    )

    ax2_lr.plot(chars_1p, lr_1p * 1e4, "--", color="#7c3aed", lw=1.05, alpha=0.45)
    ax2_lr.plot(chars_4p, lr_4p * 1e4, "--", color="#d97706", lw=1.25, alpha=0.55)
    ax2_lr.set_ylim(0.0, 7.2)
    ax2_lr.set_ylabel("Cosine LR schedule (x 1e-4, dashed)", fontsize=8.3, color="#92400e")
    ax2_lr.tick_params(axis="y", labelsize=7.6, colors="#92400e")

    ax2.set_xlim(0.0, 9.15)
    ax2.set_ylim(0.245, 0.625)
    ax2.set_xlabel("Total streamed training characters across 4 passes (billions)", fontsize=8.9)
    ax2.set_ylabel("Held-out strided tail (nats / char)", fontsize=8.9)
    ax2.set_title(
        "2. 4-pass (8.80B-char) horizon, LR cooldown & pre-registered band",
        fontsize=9.25,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax2.grid(True, alpha=0.22)
    ax2.legend(loc="upper right", fontsize=6.7, framealpha=0.95)

    fig.suptitle(
        f"Ladder A · Rung A3_40M Preliminary Progress (44.63M weights, L = 128, single run): {pct_total:.1f}% of 4 passes ({c_last:.2f}B / 8.80B c)",
        fontsize=9.85,
        fontweight="bold",
        y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_diloco_figure(out_png: Path) -> Path:
    """Render `results/diloco/diloco.png`:
      Left : Phase 1 A2_1M4 (2.93M, equal 12.92M chars) B0/B1 parity & D2-sim < B2 < D2-avg outer Nesterov gate.
      Right: Phase 2 Simultaneous 3-Backend DiLoCo (Mac Metal + Colab T4 CUDA + Mac CPU) Round-1 Big-Lily drop & cosines.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.65), dpi=145)
    fig.patch.set_facecolor("white")

    # Panel 1: Phase 1 Equal-Token Control Arms (A2_1M4, 12.92M chars, H=50)
    arms = ["B0\n(1w direct)", "B1\n(1w via Hub)", "D2-sim\n(2w Nesterov)", "B2\n(1w 2x batch)", "D2-avg\n(2w plain avg)"]
    vals = [1.301854, 1.301858, 1.459202, 1.470746, 1.480191]
    cols = ["#0f172a", "#334155", "#0284c7", "#64748b", "#94a3b8"]
    xs = np.arange(len(arms))
    bars = ax1.bar(xs, vals, width=0.58, color=cols, edgecolor="#0f172a", linewidth=0.7)
    ax1.set_ylim(1.24, 1.525)
    ax1.set_xticks(xs, arms, fontsize=8.0)
    ax1.set_ylabel("Locked TinyStories holdout (nats / char)", fontsize=8.8)
    ax1.set_title("1. Phase 1 Gate (A2_1M4, 12.92M chars, diloco.sel)", fontsize=9.2, fontweight="bold", loc="left", pad=8)
    ax1.grid(True, axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.annotate(
        "|B1 - B0| = 4e-6 (f32)\n< 1e-13 (f64 wire)",
        xy=(1.0, 1.303),
        xytext=(0.32, 1.395),
        fontsize=7.6,
        color="#0f172a",
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9},
    )

    # Panel 2: Phase 2 3-Backend Big-Lily (104.18M L=512 -> 104.64M L=1024) Round-1 Sync & Delta Orthogonality
    stages = ["Pre-sync\n(Round 0)", "Post-Round 1\n(Metal + T4 CUDA\n+ 32c CPU)"]
    tail_l512 = [0.48849, 0.37084]
    full_l512 = [0.49908, 0.38227]
    x2 = np.arange(len(stages))
    w = 0.28
    b_tail = ax2.bar(x2 - w / 2, tail_l512, width=w, color="#0284c7", edgecolor="#0f172a", lw=0.7, label="Strided tail (nats/char)")
    b_full = ax2.bar(x2 + w / 2, full_l512, width=w, color="#38bdf8", edgecolor="#0f172a", lw=0.7, label="Full window (nats/char)")
    for b in (*b_tail, *b_full):
        yv = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, yv + 0.008, f"{yv:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_ylim(0.25, 0.565)
    ax2.set_xticks(x2, stages, fontsize=8.3)
    ax2.set_ylabel("L = 512 TinyStories holdout (nats / char)", fontsize=8.8)
    ax2.set_title("2. Phase 2 Tri-Backend Big-Lily (104M, +9.88M chars)", fontsize=9.2, fontweight="bold", loc="left", pad=8)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.7, framealpha=0.95)
    ax2.text(
        0.52,
        0.468,
        "cos(Metal, CUDA) = +0.3656\ncos(Story, Subj) = +0.0275\nWire: 192 MB f16+gzip each way",
        fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle(
        "DiLoCo Across sel2metal Backends: Pure-SEL float64 Outer Nesterov (eta = 0.7, mu = 0.9)",
        fontsize=10.0,
        fontweight="bold",
        y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render results/ gallery figures")
    ap.add_argument("--a2-out", default=str(REPO_ROOT / "results" / "ladder" / "a2_prelim.png"))
    ap.add_argument("--a3-out", default=str(REPO_ROOT / "results" / "ladder" / "a3_prelim.png"))
    ap.add_argument("--grpo-out", default=str(REPO_ROOT / "results" / "grpo" / "grpo.png"))
    ap.add_argument("--silicon-out", default=str(REPO_ROOT / "results" / "silicon" / "silicon.png"))
    ap.add_argument("--diloco-out", default=str(REPO_ROOT / "results" / "diloco" / "diloco.png"))
    ap.add_argument("--diloco-only", action="store_true", help="Render only results/diloco/diloco.png")
    ap.add_argument("--epochs-control-out", default=str(REPO_ROOT / "results" / "epochs" / "blind50_control.png"))
    ap.add_argument("--grpo-control-out", default=str(REPO_ROOT / "results" / "grpo" / "grpo_control.png"))
    ap.add_argument("--dream-step0-out", default=str(REPO_ROOT / "results" / "grpo" / "dream_step0.png"))
    ap.add_argument(
        "--live-checkpoints",
        action="store_true",
        help="Overlay latest local checkpoints/{A2_80M_bpe,A3_40M_bpe} history when available",
    )
    ap.add_argument("--all", action="store_true", help="Also regenerate prototyping and provenance figures")
    args = ap.parse_args(argv)

    dl_png = render_diloco_figure(Path(args.diloco_out))
    print(f"Wrote DiLoCo figure  -> {dl_png}")
    if args.diloco_only:
        return 0

    ckpt_root = (REPO_ROOT / "checkpoints") if args.live_checkpoints else None
    a2_png = render_ladder_a2_prelim_figure(Path(args.a2_out), live_ckpt_root=ckpt_root)
    a3_png = render_ladder_a3_prelim_figure(Path(args.a3_out), live_ckpt_root=ckpt_root)
    g_png = render_grpo_figure(Path(args.grpo_out))
    s_png = render_silicon_figure(Path(args.silicon_out))
    e_png = render_epochs_control_figure(Path(args.epochs_control_out))
    gc_png = render_grpo_control_figure(Path(args.grpo_control_out))
    ds_png = render_dream_step0_figure(Path(args.dream_step0_out))
    print(f"Wrote Ladder A2 fig  -> {a2_png}")
    print(f"Wrote Ladder A3 fig  -> {a3_png}")
    print(f"Wrote GRPO figure    -> {g_png}")
    print(f"Wrote GRPO control   -> {gc_png}")
    print(f"Wrote Dream Step 0   -> {ds_png}")
    print(f"Wrote Silicon figure -> {s_png}")
    print(f"Wrote Epochs control -> {e_png}")

    if args.all:
        from experiments import plot_prototyping, trace_provenance

        plot_prototyping.main([])
        trace_provenance.main([])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
