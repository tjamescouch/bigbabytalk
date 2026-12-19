"""Publication-style plots for Ladder A (training curves, context sweep, and
the Rung A4 corpus-ceiling chart), matching sel's stories/run.py visual language.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .scaling import ScalingFit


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
    ax.plot(chars, tr, "o-", color="0.65", lw=1.5, ms=4, label="training batch")
    ax.plot(chars, te, "o-", color="#2a6f97", lw=2.1, ms=4.5, label="held-out strided tail")

    palette = {1: "0.88", 2: "0.80", 3: "0.70", 4: "0.58"}
    for order in sorted(ngram_marks):
        val = ngram_marks[order]
        c = palette.get(order, "0.65")
        ax.axhline(val, color=c, ls="--", lw=1.1)
        if chars:
            ax.text(chars[-1], val + 0.012, f"{order}-gram counts ({val:.2f})",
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
        body = " ".join(text.split())
        lines = [body[i:i + 74] for i in range(0, min(len(body), 222), 74)]
        axs.text(0.0, y - 0.038, "\n".join(lines), fontsize=7.5, color="0.2",
                 family="monospace", va="top", transform=axs.transAxes)

    fig.suptitle(title, y=0.98, fontsize=11)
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
    """The Rung A4 deliverable chart: loss against model size going flat at the
    corpus entropy floor E_inf ('this corpus has no more to teach')."""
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
