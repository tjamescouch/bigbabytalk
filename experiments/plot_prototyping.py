#!/usr/bin/env python3
"""Render the Selection Calculus algorithmic-prototyping summary figure
(`figures/sel_prototyping_preliminary.png`) from `artifacts/sweeps/` JSON receipts
(with verified multi-seed BPE and `models/char.sel` transfer fallbacks embedded so
the figure is reproducible even in a clean checkout).

Usage:
  python3 experiments/plot_prototyping.py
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

# Verified BPE receipts on full 325-window strided holdout (`tiny` BPE, V=512; 3-seed where noted)
VERIFIED_PRELIMINARY_BARS: list[dict] = [
    {
        "id": "r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3",
        "label": "r2_08  ALiBi + RMSNorm + SwiGLU (3-seed)",
        "loss": 1.065805590397433,
        "std": 0.009141478903319511,
        "category": "r2_arch",
        "badge": "−3.8k params",
    },
    {
        "id": "r2_09_alibi_rmsnorm_relu2_wsd3_lr1e2",
        "label": "r2_09  ALiBi + RMSNorm + ReLU² (lr=1e-2)",
        "loss": 1.066430886516445,
        "std": 0.0,
        "category": "r2_arch",
        "badge": "1-seed, −45 kernels",
    },
    {
        "id": "r2_12_alibi_rmsnorm_swiglu_batch16_wsd3",
        "label": "r2_12  ALiBi + RMSNorm + SwiGLU (batch=16)",
        "loss": 1.0677740815285495,
        "std": 0.0,
        "category": "r2_arch",
        "badge": "1-seed, 1.5× steps",
    },
    {
        "id": "r2_06_alibi_relu2_wsd3_lr8e3",
        "label": "r2_06  ALiBi + ReLU² + WSD-3 (3-seed)",
        "loss": 1.0682407762357455,
        "std": 0.005213007329089705,
        "category": "r2_arch",
        "badge": "−4.1k params",
    },
    {
        "id": "r2_10_alibi_rmsnorm_relu2_regxent_wsd3",
        "label": "r2_10  ALiBi + RMSNorm + ReLU² + RegXent (3-seed)",
        "loss": 1.0711501888575279,
        "std": 0.0035408197288168573,
        "category": "r2_arch",
        "badge": "+ RegXent",
    },
    {
        "id": "r2_07_alibi_rmsnorm_relu2_wsd3_lr8e3",
        "label": "r2_07  ALiBi + RMSNorm + ReLU² (lr=8e-3)",
        "loss": 1.073747684455724,
        "std": 0.0,
        "category": "r2_arch",
        "badge": "1-seed, −45 kernels",
    },
    {
        "id": "r2_11_alibi_tied_relu2_wsd3_lr8e3",
        "label": "r2_11  ALiBi + tied codec + RMSNorm + ReLU²",
        "loss": 1.0753642027922565,
        "std": 0.0,
        "category": "r2_arch",
        "badge": "1-seed, −21.9% params",
    },
    {
        "id": "r2_05_alibi_relu_wsd3_lr8e3",
        "label": "r2_05  ALiBi + plain ReLU + WSD-3 (3-seed)",
        "loss": 1.0794343650685236,
        "std": 0.007815184961153583,
        "category": "r2_arch",
        "badge": "ALiBi only",
    },
    {
        "id": "r2_03_wsd3_lr8e3",
        "label": "r2_03  bpe.sel + 3-stage >> WSD (3-seed)",
        "loss": 1.0881359197105736,
        "std": 0.011654369017307459,
        "category": "schedule",
        "badge": "WSD-3 ctrl",
    },
    {
        "id": "r2_01_r1_champion_wsd_lr6e3",
        "label": "r2_01  bpe.sel + 2-stage >> WSD (3-seed)",
        "loss": 1.0894400104023563,
        "std": 0.013420086334556627,
        "category": "schedule",
        "badge": "WSD-2 ctrl",
    },
    {
        "id": "r2_04_relu2_fanin_wsd3_lr8e3",
        "label": "r2_04  PosEnc + ReLU² + 3-stage >> WSD",
        "loss": 1.0958062309667034,
        "std": 0.0,
        "category": "r1_arch",
        "badge": "1-seed",
    },
    {
        "id": "r2_02_cosine_floor_lr8e3",
        "label": "r2_02  bpe.sel + cosine floor (8e-3 → 8e-4)",
        "loss": 1.1097542725571485,
        "std": 0.0,
        "category": "schedule",
        "badge": "1-seed",
    },
    {
        "id": "04_lr8e3",
        "label": "r1_04  bpe.sel + cosine lr=8e-3 (floor 0)",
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
        "label": "r1_01  Round-1 initial cosine 3e-3",
        "loss": 1.2810829754272628,
        "std": 0.0,
        "category": "control",
        "badge": "undertuned LR",
    },
]

VERIFIED_CHAR_TRANSFER: list[dict] = [
    {
        "id": "r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3",
        "label": "ALiBi + RMS + SwiGLU",
        "loss": 1.251614916923299,
        "std": 0.004973149115241009,
        "category": "r2_arch",
    },
    {
        "id": "r2_06_alibi_relu2_wsd3_lr8e3",
        "label": "ALiBi + ReLU² + WSD-3",
        "loss": 1.2667409945571146,
        "std": 0.0016409733691813094,
        "category": "r2_arch",
    },
    {
        "id": "r2_03_wsd3_lr8e3",
        "label": "char.sel + 3-stage WSD",
        "loss": 1.3166018804198243,
        "std": 0.013765311846757625,
        "category": "schedule",
    },
    {
        "id": "r2_01_r1_champion_wsd_lr6e3",
        "label": "char.sel + 2-stage WSD",
        "loss": 1.317011912162096,
        "std": 0.007630723624801138,
        "category": "schedule",
    },
]

EXTENDED_LABELS: dict[str, tuple[str, str, str]] = {
    "r2_02_cosine_floor_lr8e3": ("r2_02  bpe.sel + cosine floor (8e-3 → 8e-4)", "schedule", "1-seed"),
    "r2_05_alibi_relu_wsd3_lr8e3": ("r2_05  ALiBi + plain ReLU + WSD-3", "r2_arch", "ALiBi only"),
    "r2_09_alibi_rmsnorm_relu2_wsd3_lr1e2": ("r2_09  ALiBi + RMSNorm + ReLU² (lr=1e-2)", "r2_arch", "1-seed, −45 kernels"),
    "r2_11_alibi_tied_relu2_wsd3_lr8e3": ("r2_11  ALiBi + tied codec + RMSNorm + ReLU²", "r2_arch", "1-seed, −21.9% params"),
    "r2_12_alibi_rmsnorm_swiglu_batch16_wsd3": ("r2_12  ALiBi + RMSNorm + SwiGLU (batch=16)", "r2_arch", "1-seed, 1.5× steps"),
}


def _merge_round2_json(bars_by_id: dict[str, dict], json_path: Path, n_seeds_by_id: dict[str, int]) -> int:
    if not json_path.exists():
        return 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if payload.get("model", "bpe") != "bpe":
        return 0
    max_seeds = 1
    for rec in payload.get("aggregated", []):
        eid = rec["id"]
        fh = rec.get("full_hold_tail_mean")
        if fh is None:
            continue
        ns = int(rec.get("n_seeds", 1))
        fh_std = float(rec.get("full_hold_tail_std") or 0.0)
        max_seeds = max(max_seeds, ns)
        if ns < n_seeds_by_id.get(eid, 0):
            continue
        n_seeds_by_id[eid] = ns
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


def _merge_char_json(char_by_id: dict[str, dict], json_path: Path) -> None:
    if not json_path.exists():
        return
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if payload.get("model") != "char":
        return
    for rec in payload.get("aggregated", []):
        eid = rec["id"]
        fh = rec.get("full_hold_tail_mean")
        if fh is not None and eid in char_by_id:
            char_by_id[eid]["loss"] = float(fh)
            char_by_id[eid]["std"] = float(rec.get("full_hold_tail_std") or 0.0)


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
        help="Optional Round-2 BPE summary.json path(s) to merge",
    )
    ap.add_argument(
        "--char-transfer",
        default="artifacts/sweeps/sel2metal_char_transfer/summary.json",
        help="Optional char-model transfer summary.json path",
    )
    ap.add_argument(
        "--title",
        default=(
            "Preliminary: Prototyping published transformer variants in Selection Calculus on Metal "
            "(tiny BPE & char, seeds=0..2)"
        ),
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
    n_seeds_by_id = {
        b["id"]: (3 if float(b.get("std") or 0.0) > 0.0 else 1)
        for b in VERIFIED_PRELIMINARY_BARS
    }
    for p_str in args.round2:
        p = Path(p_str) if Path(p_str).is_absolute() else (REPO_ROOT / p_str)
        _merge_round2_json(bars_by_id, p, n_seeds_by_id)

    char_by_id = {c["id"]: dict(c) for c in VERIFIED_CHAR_TRANSFER}
    cp = Path(args.char_transfer) if Path(args.char_transfer).is_absolute() else (REPO_ROOT / args.char_transfer)
    _merge_char_json(char_by_id, cp)

    # Anchor top-right comparison strictly on matched-schedule 3-seed WSD runs (no 3e-3 cosine strawman)
    staircase = [
        {
            "step_label": "WSD-2\nbpe.sel",
            "loss": bars_by_id["r2_01_r1_champion_wsd_lr6e3"]["loss"],
            "std": bars_by_id["r2_01_r1_champion_wsd_lr6e3"].get("std", 0.0),
            "category": "schedule",
        },
        {
            "step_label": "WSD-3\nbpe.sel",
            "loss": bars_by_id["r2_03_wsd3_lr8e3"]["loss"],
            "std": bars_by_id["r2_03_wsd3_lr8e3"].get("std", 0.0),
            "category": "schedule",
        },
        {
            "step_label": "+ ALiBi\n(ReLU)",
            "loss": bars_by_id["r2_05_alibi_relu_wsd3_lr8e3"]["loss"],
            "std": bars_by_id["r2_05_alibi_relu_wsd3_lr8e3"].get("std", 0.0),
            "category": "r2_arch",
        },
        {
            "step_label": "+ RMS/ReLU²\n+ RegXent",
            "loss": bars_by_id["r2_10_alibi_rmsnorm_relu2_regxent_wsd3"]["loss"],
            "std": bars_by_id["r2_10_alibi_rmsnorm_relu2_regxent_wsd3"].get("std", 0.0),
            "category": "r2_arch",
        },
        {
            "step_label": "+ ALiBi\n+ ReLU²",
            "loss": bars_by_id["r2_06_alibi_relu2_wsd3_lr8e3"]["loss"],
            "std": bars_by_id["r2_06_alibi_relu2_wsd3_lr8e3"].get("std", 0.0),
            "category": "r2_arch",
        },
        {
            "step_label": "+ ALiBi/RMS\n+ SwiGLU",
            "loss": bars_by_id["r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3"]["loss"],
            "std": bars_by_id["r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3"].get("std", 0.0),
            "category": "r2_arch",
        },
    ]

    out_path = draw_prototyping_summary(
        bars=list(bars_by_id.values()),
        staircase=staircase,
        char_transfer=list(char_by_id.values()),
        out_png=Path(args.out),
        readme_ref_nats=bars_by_id["readme_family_receipt"]["loss"],
        r1_winner_nats=bars_by_id["r2_01_r1_champion_wsd_lr6e3"]["loss"],
        title=args.title,
    )
    print(f"Wrote figure -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
