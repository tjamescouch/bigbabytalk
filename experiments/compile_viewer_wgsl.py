#!/usr/bin/env python3
"""Compile `viewer/sel/finetune_vjp.sel` via `sel2metal emit --target wgsl --plan`
into committed standalone browser WebGPU kernels (`viewer/sel_vjp_wgsl.mjs`).

Every backward gradient kernel in `viewer/sel_vjp_wgsl.mjs` is lowered symbolically
from `.sel` expressions (`'[Theta_lora]` and `'[Theta_blk]`) by `sel2metal` — zero
hand-authored derivative code. Compact range/fill encoding compresses constant index
buffers (`0..V-1`, `1/DM`, etc.) so the committed ES module stays small and fast to parse.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk.metal import find_sel2metal

SEL_PATH = REPO_ROOT / "viewer" / "sel" / "finetune_vjp.sel"
OUT_MJS = REPO_ROOT / "viewer" / "sel_vjp_wgsl.mjs"

# Micro-corpus fine-tuning sequence window length (32 subword tokens ~ 115-130 chars per step)
FINETUNE_WINDOW_L = 32
DEFAULT_LORA_RANK = 8

# Geometry table covering all streamable browser rungs:
#   - `tiny`     : V=512,  DM=64,  DK=16, NH=4,  DH=256,  bpe
#   - `A2_1M4`   : V=4096, DM=192, DK=48, NH=4,  DH=768,  bpe
#   - `A2_5M`    : V=4096, DM=256, DK=32, NH=8,  DH=1024, bpe
#   - `plays` / `oasst2` : V=2048, DM=256, DK=64, NH=4, DHG=683, r2_08
#   - `A2_20M`   : V=4096, DM=448, DK=56, NH=8,  DH=1792, bpe
#   - `A2_80M`   : V=4096, DM=768, DK=64, NH=12, DH=3072, bpe
GEOMETRIES = [
    {"key": "bpe_64_256_512", "arch": "bpe", "DM": 64, "DK": 16, "NH": 4, "DH": 256, "DHG": 171, "V": 512},
    {"key": "bpe_192_768_4096", "arch": "bpe", "DM": 192, "DK": 48, "NH": 4, "DH": 768, "DHG": 512, "V": 4096},
    {"key": "bpe_256_1024_4096", "arch": "bpe", "DM": 256, "DK": 32, "NH": 8, "DH": 1024, "DHG": 683, "V": 4096},
    {"key": "r2_256_683_2048", "arch": "r2_08", "DM": 256, "DK": 64, "NH": 4, "DH": 1024, "DHG": 683, "V": 2048},
    {"key": "bpe_448_1792_4096", "arch": "bpe", "DM": 448, "DK": 56, "NH": 8, "DH": 1792, "DHG": 1195, "V": 4096},
    {"key": "bpe_768_3072_4096", "arch": "bpe", "DM": 768, "DK": 64, "NH": 12, "DH": 3072, "DHG": 2048, "V": 4096},
]


def compress_const_buffer(buf_spec: dict) -> dict:
    """Compactly encode constant buffers (`fill` or `arange`) without altering float32 values."""
    if "values" not in buf_spec:
        return buf_spec
    vals = buf_spec["values"]
    n = len(vals)
    if n <= 4:
        return buf_spec
    v0 = vals[0]
    if all(abs(v - v0) <= 1e-12 for v in vals):
        out = {k: v for k, v in buf_spec.items() if k != "values"}
        out["fill"] = v0
        return out
    if all(abs(vals[i] - float(i)) <= 1e-9 for i in range(n)):
        out = {k: v for k, v in buf_spec.items() if k != "values"}
        out["iota"] = True
        return out
    return buf_spec


def compile_geometry(exe: Path, base_sel: str, g: dict, td: Path) -> dict:
    arch = g["arch"]
    DM, DK, NH, DH, DHG, V = g["DM"], g["DK"], g["NH"], g["DH"], g["DHG"], g["V"]
    L = FINETUNE_WINDOW_L
    R = DEFAULT_LORA_RANK

    n_lora = 2 * R * DM + V * R + DM * R
    n_blk = (DM * DHG + DM + V * DM) if arch == "r2_08" else (DM * DH + DM + V * DM)

    if arch == "r2_08":
        extra_targets = """
lora_val  = lora_r2_fn(Theta_lora)
lora_grad = '[Theta_lora] lora_r2_fn(Theta_lora)
blk_val   = blk_r2_fn(Theta_blk)
blk_grad  = '[Theta_blk] blk_r2_fn(Theta_blk)
step_qkv_t  = r2_qkv
step_attn_t = r2_attn
step_ffn_t  = r2_ffn
step_out_t  = r2_out
"""
    else:
        extra_targets = """
lora_val  = lora_bpe_fn(Theta_lora)
lora_grad = '[Theta_lora] lora_bpe_fn(Theta_lora)
blk_val   = blk_bpe_fn(Theta_blk)
blk_grad  = '[Theta_blk] blk_bpe_fn(Theta_blk)
step_qkv_t  = step_qkv
step_attn_t = step_attn
step_ffn_t  = step_ffn
step_out_t  = step_out
"""

    wanted_targets = [
        "step_qkv_t",
        "step_attn_t",
        "step_ffn_t",
        "step_out_t",
        "lora_val",
        "lora_grad",
        "blk_val",
        "blk_grad",
    ]

    # Filter top-level target assignments so only the active geometry's targets are emitted
    drop_prefixes = (
        "step_qkv ", "step_attn ", "step_ffn ", "step_out ",
        "r2_qkv ", "r2_attn ", "r2_ffn ", "r2_out ",
    )
    kept_lines = []
    for ln in base_sel.splitlines():
        if ln.startswith(drop_prefixes):
            # Keep as helper definitions referenced by step_*_t
            kept_lines.append(ln)
        else:
            kept_lines.append(ln)

    # Emit only the active architecture's targets by appending `lora_val`, `lora_grad`, `blk_val`, `blk_grad`
    # and omitting the inactive architecture's parameterless step_* / r2_* bindings (preserving multi-line defs).
    inactive_step_prefixes = (
        ("step_qkv ", "step_attn ", "step_ffn ", "step_out ")
        if arch == "r2_08"
        else ("r2_qkv ", "r2_attn ", "r2_ffn ", "r2_out ")
    )
    helper_lines = [
        ln for ln in base_sel.splitlines()
        if not ln.startswith(inactive_step_prefixes)
        and not ln.startswith(("adamw_m", "adamw_v", "adamw_p"))
    ]

    if arch == "r2_08":
        tail = """
lora_val  = lora_r2_fn(Theta_lora)
lora_grad = '[Theta_lora] lora_r2_fn(Theta_lora)
blk_val   = blk_r2_fn(Theta_blk)
blk_grad  = '[Theta_blk] blk_r2_fn(Theta_blk)
"""
    else:
        tail = """
lora_val  = lora_bpe_fn(Theta_lora)
lora_grad = '[Theta_lora] lora_bpe_fn(Theta_lora)
blk_val   = blk_bpe_fn(Theta_blk)
blk_grad  = '[Theta_blk] blk_bpe_fn(Theta_blk)
"""

    sel_file = td / f"{g['key']}.sel"
    sel_file.write_text("\n".join(helper_lines) + "\n" + tail, encoding="utf-8")

    data_npz = td / f"{g['key']}.npz"
    np.savez(
        data_npz,
        R=np.float64(R),
        DM=np.float64(DM),
        DH=np.float64(DH),
        DHG=np.float64(DHG),
        V=np.float64(V),
        h_in=np.zeros((DM,), dtype=np.float32),
        Wqkv=np.zeros((3 * NH * DK, DM), dtype=np.float32),
        Wo_flat=np.zeros((DM, NH * DK), dtype=np.float32),
        attn_ctx=np.zeros((NH * DK,), dtype=np.float32),
        W1=np.zeros((DH, DM), dtype=np.float32),
        b1=np.zeros((DH,), dtype=np.float32),
        W2=np.zeros((DM, DH), dtype=np.float32),
        Wg=np.zeros((DHG, DM), dtype=np.float32),
        bg=np.zeros((DHG,), dtype=np.float32),
        Wu=np.zeros((DHG, DM), dtype=np.float32),
        bu=np.zeros((DHG,), dtype=np.float32),
        W2_r2=np.zeros((DM, DHG), dtype=np.float32),
        b2=np.zeros((DM,), dtype=np.float32),
        H_mid=np.zeros((L, DM), dtype=np.float32),
        Y_seq=np.zeros((L,), dtype=np.int32),
        Clen=np.ones((V,), dtype=np.float32),
        W1_top=np.zeros((DH, DM), dtype=np.float32),
        b1_top=np.zeros((DH,), dtype=np.float32),
        W2_top=np.zeros((DM, DH), dtype=np.float32),
        Wg_top=np.zeros((DHG, DM), dtype=np.float32),
        bg_top=np.zeros((DHG,), dtype=np.float32),
        Wu_top=np.zeros((DHG, DM), dtype=np.float32),
        bu_top=np.zeros((DHG,), dtype=np.float32),
        b2_top=np.zeros((DM,), dtype=np.float32),
        Wo_out=np.zeros((V, DM), dtype=np.float32),
        Theta_lora=np.zeros((n_lora,), dtype=np.float32),
        Theta_blk=np.zeros((n_blk,), dtype=np.float32),
    )

    wgsl_out = td / f"{g['key']}.wgsl"
    plan_out = td / f"{g['key']}.json"
    subprocess.run(
        [
            str(exe),
            "emit",
            str(sel_file),
            "--target",
            "wgsl",
            "--plan",
            str(plan_out),
            "-o",
            str(wgsl_out),
            "--data",
            str(data_npz),
        ],
        check=True,
    )

    wgsl_code = wgsl_out.read_text(encoding="utf-8")
    raw_plan = json.loads(plan_out.read_text(encoding="utf-8"))
    targets_map = {}
    for t in raw_plan["targets"]:
        t["buffers"] = [compress_const_buffer(b) for b in t["buffers"]]
        targets_map[t["name"]] = {
            "buffers": t["buffers"],
            "steps": t["steps"],
            "outputs": t["outputs"],
        }

    return {
        "arch": arch,
        "dims": {"L": L, "R": R, "DM": DM, "DK": DK, "NH": NH, "DH": DH, "DHG": DHG, "V": V, "N_lora": n_lora, "N_blk": n_blk},
        "wgsl": wgsl_code,
        "targets": targets_map,
    }


def compile_adamw_wgsl(exe: Path, base_sel: str, td: Path) -> dict:
    """Emit pure-SEL AdamW moment & parameter step WGSL for fixed tile size N_TILE = 16384."""
    N_TILE = 16384
    adam_sel = td / "adamw.sel"
    adam_sel.write_text(
        """
adamw_m_tile = BETA1 * M_in + (1 - BETA1) * G_in
adamw_v_tile = BETA2 * V_in + (1 - BETA2) * (G_in * G_in)
adamw_p_tile = P_in - LR_EFF * ((M_hat / (sqrt(V_hat) + 1e-8)) + WD * P_in)
""",
        encoding="utf-8",
    )
    dnpz = td / "adamw.npz"
    np.savez(
        dnpz,
        BETA1=np.zeros((1,), dtype=np.float32),
        BETA2=np.zeros((1,), dtype=np.float32),
        LR_EFF=np.zeros((1,), dtype=np.float32),
        WD=np.zeros((1,), dtype=np.float32),
        P_in=np.zeros((N_TILE,), dtype=np.float32),
        G_in=np.zeros((N_TILE,), dtype=np.float32),
        M_in=np.zeros((N_TILE,), dtype=np.float32),
        V_in=np.zeros((N_TILE,), dtype=np.float32),
        M_hat=np.zeros((N_TILE,), dtype=np.float32),
        V_hat=np.zeros((N_TILE,), dtype=np.float32),
    )
    w_out = td / "adamw.wgsl"
    p_out = td / "adamw.json"
    subprocess.run(
        [str(exe), "emit", str(adam_sel), "--target", "wgsl", "--plan", str(p_out), "-o", str(w_out), "--data", str(dnpz)],
        check=True,
    )
    raw_plan = json.loads(p_out.read_text(encoding="utf-8"))
    targets_map = {}
    for t in raw_plan["targets"]:
        t["buffers"] = [compress_const_buffer(b) for b in t["buffers"]]
        targets_map[t["name"]] = {"buffers": t["buffers"], "steps": t["steps"], "outputs": t["outputs"]}
    return {"tile_size": N_TILE, "wgsl": w_out.read_text(encoding="utf-8"), "targets": targets_map}


def main() -> None:
    exe = find_sel2metal()
    base_sel = SEL_PATH.read_text(encoding="utf-8")
    bundle = {
        "generator": "sel2metal emit --target wgsl --plan",
        "source_sel": "viewer/sel/finetune_vjp.sel",
        "window_L": FINETUNE_WINDOW_L,
        "lora_rank": DEFAULT_LORA_RANK,
        "geometries": {},
    }
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        for g in GEOMETRIES:
            compiled = compile_geometry(exe, base_sel, g, td)
            bundle["geometries"][g["key"]] = compiled
            print(
                f"Compiled {g['key']:20s}: {len(compiled['wgsl'])/1024:5.1f} KB WGSL, "
                f"targets={list(compiled['targets'].keys())}"
            )
        bundle["adamw"] = compile_adamw_wgsl(exe, base_sel, td)
        print(f"Compiled pure-SEL AdamW tile ({bundle['adamw']['tile_size']}): {len(bundle['adamw']['wgsl'])/1024:.1f} KB WGSL")

    header = (
        "// Auto-generated by `experiments/compile_viewer_wgsl.py` via `sel2metal emit --target wgsl --plan`\n"
        "// from `viewer/sel/finetune_vjp.sel`. Do not hand-edit backward gradient kernels.\n"
        "export const SEL2METAL_VJP_BUNDLE = "
    )
    OUT_MJS.write_text(header + json.dumps(bundle, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"Wrote {OUT_MJS} ({OUT_MJS.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
