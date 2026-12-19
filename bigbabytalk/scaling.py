"""Empirical TinyStories scaling-law fitter and Ladder A gate judge (docs/PLAN.md).

Fits the irreducible entropy floor and model-size exponent on Rung A2:
    L(N) = E_inf + A * N^(-alpha)
using pure NumPy (grid search over alpha & E_inf with exact closed-form linear
least squares for A, followed by damped Gauss-Newton refinement), so no SciPy
dependency is needed. Also evaluates every Ladder A rung gate cleanly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np

from .rungs import nats_to_bpc, pick_a1_context


@dataclass(frozen=True)
class ScalingFit:
    e_inf_nats: float
    e_inf_bpc: float
    coeff_a: float
    alpha: float
    rmse_nats: float
    r2: float
    recommended_params: int

    def predict(self, n_params: float | np.ndarray) -> np.ndarray | float:
        n = np.asarray(n_params, dtype=np.float64)
        val = self.e_inf_nats + self.coeff_a * np.power(n, -self.alpha)
        return float(val) if np.ndim(n_params) == 0 else val

    def to_dict(self) -> dict:
        return asdict(self)


def fit_size_scaling_law(
    param_counts: list[int] | np.ndarray,
    losses_nats: list[float] | np.ndarray,
    marginal_gain_threshold: float = 0.015,
) -> ScalingFit:
    """Fit L(N) = E_inf + A * N^(-alpha) with E_inf >= 0, A > 0, alpha > 0.

    Recommends the smallest model size N* (among powers-of-two / Ladder A candidates
    up to 160M) where doubling N* to 2*N* yields less than `marginal_gain_threshold`
    nats/char improvement.
    """
    N = np.asarray(param_counts, dtype=np.float64).ravel()
    L = np.asarray(losses_nats, dtype=np.float64).ravel()
    if len(N) < 3 or len(N) != len(L):
        raise ValueError("Need at least 3 (param_count, loss) points to fit E_inf + A * N^(-alpha)")

    # Stage 1: dense grid over alpha in [0.05, 0.85]; for each alpha, E_inf and A
    # solve a 2-variable linear least squares problem subject to A >= 0, 0 <= E_inf <= min(L).
    best_sse = float("inf")
    best_params = (float(L.min()) * 0.8, 10.0, 0.30)

    alphas = np.linspace(0.04, 0.90, 861)
    max_e = max(0.0, float(L.min()) - 1e-4)
    for alpha in alphas:
        basis = np.power(N, -alpha)
        X = np.column_stack([np.ones_like(basis), basis])
        theta, _, _, _ = np.linalg.lstsq(X, L, rcond=None)
        e_inf, a = float(theta[0]), float(theta[1])
        if e_inf < 0.0 or e_inf > max_e or a <= 0.0:
            # Clamp E_inf into [0, max_e] and solve optimal A >= 0
            e_clamped = min(max(e_inf, 0.0), max_e)
            denom = float(np.dot(basis, basis))
            a = max(1e-9, float(np.dot(basis, L - e_clamped)) / denom)
            e_inf = e_clamped
        pred = e_inf + a * basis
        sse = float(np.sum((L - pred) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_params = (e_inf, a, float(alpha))

    # Stage 2: damped Gauss-Newton polish around grid optimum
    e_inf, a, alpha = best_params
    for _ in range(40):
        basis = np.power(N, -alpha)
        res = (e_inf + a * basis) - L
        J = np.column_stack([
            np.ones_like(N),
            basis,
            -a * np.log(N) * basis,
        ])
        H = J.T @ J + 1e-8 * np.eye(3)
        step = -np.linalg.solve(H, J.T @ res)
        for damp in (1.0, 0.5, 0.25, 0.1, 0.02):
            ne = e_inf + damp * float(step[0])
            na = a + damp * float(step[1])
            nal = alpha + damp * float(step[2])
            if 0.0 <= ne <= max_e and na > 0.0 and 0.02 <= nal <= 1.2:
                n_sse = float(np.sum((L - (ne + na * np.power(N, -nal))) ** 2))
                if n_sse <= best_sse:
                    e_inf, a, alpha = ne, na, nal
                    best_sse = n_sse
                    break

    rmse = math.sqrt(best_sse / len(N))
    ss_tot = float(np.sum((L - L.mean()) ** 2))
    r2 = 1.0 - (best_sse / ss_tot) if ss_tot > 0 else 1.0

    # Pick recommended N* for Rung A3 where doubling N* gains < marginal_gain_threshold
    candidates = [1_400_000, 5_000_000, 10_000_000, 20_000_000, 40_000_000, 80_000_000]
    rec = candidates[-1]
    for cand in candidates:
        gain_if_doubled = (e_inf + a * (cand ** (-alpha))) - (e_inf + a * ((2.0 * cand) ** (-alpha)))
        if gain_if_doubled <= marginal_gain_threshold:
            rec = cand
            break

    return ScalingFit(
        e_inf_nats=e_inf,
        e_inf_bpc=nats_to_bpc(e_inf),
        coeff_a=a,
        alpha=alpha,
        rmse_nats=rmse,
        r2=r2,
        recommended_params=rec,
    )


@dataclass(frozen=True)
class GateVerdict:
    stage: str
    passed: bool
    summary: str
    details: dict

    def to_dict(self) -> dict:
        return asdict(self)


def judge_a0(held_loss: float, ngram4_loss: float, ref_diff: float, target_nats: float = 1.00) -> GateVerdict:
    ok = (held_loss <= target_nats) and (held_loss < ngram4_loss) and (ref_diff < 1e-3)
    return GateVerdict(
        stage="A0",
        passed=bool(ok),
        summary=(
            f"A0 {'PASS' if ok else 'FAIL'}: held-out={held_loss:.4f} nats "
            f"(4-gram={ngram4_loss:.4f}, numpy diff={ref_diff:.1e})"
        ),
        details={"held_loss": held_loss, "ngram4_loss": ngram4_loss, "ref_diff": ref_diff},
    )


def judge_a1(losses_by_L: dict[int, float], margin_nats: float = 0.01) -> GateVerdict:
    chosen = pick_a1_context(losses_by_L, margin_nats=margin_nats)
    best = min(losses_by_L.values())
    return GateVerdict(
        stage="A1",
        passed=True,
        summary=(
            f"A1 PASS: selected L={chosen} (tail_loss={losses_by_L[chosen]:.4f} nats, "
            f"within {margin_nats} of best={best:.4f})"
        ),
        details={"chosen_L": chosen, "losses_by_L": losses_by_L, "best_loss": best},
    )


def judge_a2(param_counts: list[int], losses_nats: list[float]) -> tuple[GateVerdict, ScalingFit]:
    monotone = all(b < a for a, b in zip(losses_nats, losses_nats[1:]))
    fit = fit_size_scaling_law(param_counts, losses_nats)
    ok = monotone and (fit.rmse_nats < 0.025)
    return (
        GateVerdict(
            stage="A2",
            passed=bool(ok),
            summary=(
                f"A2 {'PASS' if ok else 'FAIL'}: monotone={monotone}, "
                f"E_inf={fit.e_inf_nats:.3f} nats ({fit.e_inf_bpc:.3f} bpc), "
                f"alpha={fit.alpha:.3f}, RMSE={fit.rmse_nats:.4f}, recommends N*={fit.recommended_params:,}"
            ),
            details={"monotone": monotone, "fit": fit.to_dict()},
        ),
        fit,
    )


def judge_a3_a4(a2_rec_loss: float, a3_loss: float, a4_loss: float, ceiling_tol: float = 0.01) -> GateVerdict:
    """PLAN.md A4 deliverable: doubling N* at 4 passes gains < 0.01 nats (or overfits)."""
    gain_4pass = a2_rec_loss - a3_loss
    gain_double = a3_loss - a4_loss
    ceiling_reached = gain_double < ceiling_tol
    state = "overfit" if gain_double < 0 else f"+{gain_double:.4f} nats (< {ceiling_tol})"
    return GateVerdict(
        stage="A4",
        passed=bool(ceiling_reached),
        summary=(
            f"A4 {'CEILING CONFIRMED' if ceiling_reached else 'STILL DESCENDING — TAKE ONE MORE RUNG'}: "
            f"4-pass gain={gain_4pass:.4f} nats, 2x-size gain={gain_double:.4f} nats ({state})"
        ),
        details={
            "a2_rec_loss": a2_rec_loss,
            "a3_loss": a3_loss,
            "a4_loss": a4_loss,
            "four_pass_gain_nats": gain_4pass,
            "double_size_gain_nats": gain_double,
            "ceiling_reached": ceiling_reached,
        },
    )
