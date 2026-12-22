#!/usr/bin/env python3
"""Render the Selection Calculus algorithmic-prototyping summary figure
(`figures/sel_prototyping_preliminary.png`) from `artifacts/sweeps/` JSON receipts
(or from the verified preliminary baseline table when `artifacts/sweeps/` is absent).

Re-running this script after longer sweeps (`--suite all`, `--seeds 0,1,2`, etc.)
automatically folds in newly completed Round-2 ablations and multi-seed error bars:

  python3 experiments/plot_prototyping.py
  python3 experiments/plot_prototyping.py --round2 artifacts/sweeps/sel2metal_round2/summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk.plots import draw_prototyping_summary  # noqa: E402

# Verified preliminary receipts on full 325-window strided holdout (`tiny` BPE, V=512, seed=0)
VERIFIED_PRELIMINARY_BARS: list[dict] = [
    {
        "id": "r2_06_alibi_relu2_wsd3_lr8e3",
        "label": "r2_06  ALiBi + ReLU² + WSD-3",
        "loss": 1.0664722515739713,
        "std": 0.0,
        "category": "r2_winner",
        "badge": "−4,096 params",
    },
    {
        "id": "r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3",
        "label": "r2_08  ALiBi + RMSNorm + SwiGLU",
        "loss": 1.0693080321887907,
        "std": 0.0,
        "category": "r2_arch",
        "badge": "−3,796 params",
    },
    {
        "id": "r2_10_alibi_rmsnorm_relu2_regxent_wsd3",
        "label": "r2_10  ALiBi + RMSNorm + ReLU² + RegXent",
        "loss": 1.0708427509172436,
        "std": 0.0,
        "category": "r2_arch",
        "badge": "−40 kernels",
    },
    {
        "id": "r2_07_alibi_rmsnorm_relu2_wsd3_lr8e3",
        "label": "r2_07  ALiBi + RMSNorm + ReLU²",
        "loss": 1.073747684455724,
        "std": 0.0,
        "category": "r2_arch",
        "badge": "−45 kernels",
    },
    {
        "id": "r2_03_wsd3_lr8e3",
        "label": "r2_03  bpe.sel + 3-stage >> WSD (8e-3)",
        "loss": 1.088209958810216,
        "std": 0.0,
        "category": "schedule",
        "badge": "",
    },
    {
        "id": "r2_01_r1_champion_wsd_lr6e3",
        "label": "r2_01  Round-1 winner (2-stage >> WSD)",
        "loss": 1.095695550370908,
        "std": 0.0,
        "category": "schedule",
        "badge": "",
    },
    {
        "id": "r2_04_relu2_fanin_wsd3_lr8e3",
        "label": "r2_04  PosEnc + ReLU² + 3-stage >> WSD",
        "loss": 1.0958062309667034,
        "std": 0.0,
        "category": "r1_arch",
        "badge": "",
    },
    {
        "id": "04_lr8e3",
        "label": "r1_04  bpe.sel + cosine lr=8e-3",
        "loss": 1.1165752855132946,
        "std": 0.0,
        "category": "schedule",
        "badge": "",
    },
    {
        "id": "09_relu2_primer",
        "label": "r1_09  PosEnc + Primer ReLU² (depth+muP)",
        "loss": 1.1257630633866143,
        "std": 0.0,
        "category": "r1_arch",
        "badge": "",
    },
    {
        "id": "readme_family_receipt",
        "label": "ref    README family-receipt (AdamW + clip)",
        "loss": 1.1287510597924881,
        "std": 0.0,
        "category": "reference",
        "badge": "float64 ref",
    },
    {
        "id": "10_silu_ffn",
        "label": "r1_10  PosEnc + SiLU FFN (depth+muP)",
        "loss": 1.1507257379184148,
        "std": 0.0,
        "category": "r1_arch",
        "badge": "",
    },
    {
        "id": "11_qknorm_lr1e2",
        "label": "r1_11  PosEnc + QK-Norm g[h] (lr=1e-2)",
        "loss": 1.1874437417572496,
        "std": 0.0,
        "category": "r1_arch",
        "badge": "",
    },
    {
        "id": "01_baseline_lr3e3",
        "label": "r1_01  Round-1 control (bpe.sel, cosine 3e-3)",
        "loss": 1.2810829754272628,
        "std": 0.0,
        "category": "control",
        "badge": "",
    },
]

EXTENDED_LABELS: dict[str, tuple[str, str, str]] = {
    "r2_02_cosine_floor_lr8e3": ("r2_02  bpe.sel + cosine floor (8e-3 → 8e-4)", "schedule", ""),
    "r2_05_alibi_relu_wsd3_lr8e3": ("r2_05  ALiBi + plain ReLU + WSD-3", "r2_arch", "−4,096 params"),
    "r2_09_alibi_rmsnorm_relu2_wsd3_lr1e2": ("r2_09  ALiBi + RMSNorm + ReLU² (lr=1e-2)", "r2_arch", "−45 kernels"),
    "r2_11_alibi_tied_relu2_wsd3_lr8e3": ("r2_11  ALiBi + tied codec + RMSNorm + ReLU²", "r2_arch", "−21.9% params"),
    "r2_12_alibi_rmsnorm_swiglu_batch16_wsd3": ("r2_12  ALiBi + RMSNorm + SwiGLU (batch=16)", "r2_arch", "1.5× steps"),
}


def _merge_round2_json(bars_by_id: dict[str, dict], json_path: Path) -> int:
    if not json_path.exists():
        return 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    max_seeds = 1
    for rec in payload.get("aggregated", []):
        eid = rec["id"]
        fh = rec.get("full_hold_tail_mean")
        if fh is None:
            continue
        fh_std = float(rec.get("full_hold_tail_std") or 0.0)
        max_seeds = max(max_seeds, int(rec.get("n_seeds", 1)))
        if eid in bars_by_id:
            bars_by_id[eid]["loss"] = float(fh)
            bars_by_id[eid]["std"] = fh_std
        elif eid in EXTENDED_LABELS:
            lbl, cat, badge = EXTENDED_LABELS[eid]
            bars_by_id[eid] = {
                "id": eid,
                "label": lbl,
                "loss": float(fh),
                "std": fh_std,
                "category": cat,
                "badge": badge,
            }
    return max_seeds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render SEL algorithmic prototyping summary chart")
    ap.add_argument(
        "--round2",
        nargs="*",
        default=[
            "artifacts/sweeps/sel2metal_round2/summary.json",
            "artifacts/sweeps/sel2metal_round2_ext/summary.json",
            "artifacts/sweeps/sel2metal_round2_3seed/summary.json",
        ],
        help="Optional Round-2 summary.json path(s) to merge over preliminary receipts",
    )
    ap.add_argument(
        "--title",
        default=None,
        help="Custom figure suptitle",
    )
    ap.add_argument(
        "-o",
        "--out",
        default=str(REPO_ROOT / "figures" / "sel_prototyping_preliminary.png"),
        help="Output PNG path",
    )
    args = ap.parse_args(argv)

    bars_by_id = {b["id"]: dict(b) for b in VERIFIED_PRELIMINARY_BARS}
    max_seeds = 1
    for p_str in args.round2:
        p = Path(p_str) if Path(p_str).is_absolute() else (REPO_ROOT / p_str)
        max_seeds = max(max_seeds, _merge_round2_json(bars_by_id, p))

    bars = list(bars_by_id.values())
    best = min(bars, key=lambda r: float(r["loss"]))
    for b in bars:
        if b["category"] == "r2_winner" and b["id"] != best["id"]:
            b["category"] = "r2_arch"
    if best["category"] in ("r2_arch", "r2_winner"):
        best["category"] = "r2_winner"

    staircase = [
        {"step_label": "Baseline\ncosine 3e-3", "loss": bars_by_id["01_baseline_lr3e3"]["loss"]},
        {"step_label": "Peak LR\n8e-3", "loss": bars_by_id["04_lr8e3"]["loss"]},
        {"step_label": "2-stage\n>> WSD", "loss": bars_by_id["r2_01_r1_champion_wsd_lr6e3"]["loss"]},
        {"step_label": "3-stage\n>> WSD", "loss": bars_by_id["r2_03_wsd3_lr8e3"]["loss"]},
        {"step_label": "2-line ALiBi\n+ ReLU²", "loss": bars_by_id["r2_06_alibi_relu2_wsd3_lr8e3"]["loss"]},
    ]

    seed_note = f"seeds=0..{max_seeds - 1}" if max_seeds > 1 else "seed=0"
    prefix = "Preliminary: " if max_seeds == 1 else ""
    fig_title = args.title or (
        f"{prefix}Algorithmic prototyping in Selection Calculus on Apple Silicon Metal "
        f"(tiny BPE, V=512, {seed_note})"
    )

    out_path = draw_prototyping_summary(
        bars=bars,
        staircase=staircase,
        out_png=Path(args.out),
        readme_ref_nats=bars_by_id["readme_family_receipt"]["loss"],
        r1_winner_nats=bars_by_id["r2_01_r1_champion_wsd_lr6e3"]["loss"],
        title=fig_title,
    )
    print(f"Wrote figure -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
