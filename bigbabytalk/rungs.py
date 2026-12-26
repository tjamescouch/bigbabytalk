"""Ladder A rung specifications, parameter/FLOP accounting, pre-committed loss
predictions, and automated gate checks across the `models/` family (`char` & `bpe`).

Every rung runs the exact same 1-page Selection Calculus transformer backbone
(`models/char.sel` or `models/bpe.sel`); only integer data constants
(V, L, L2, DM, DK, NH, DH, NL) and training budgets vary.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class RungSpec:
    name: str
    stage: str              # "smoke" | "A0" | "A1" | "A2" | "A3" | "A4"
    L: int                  # context window in tokens (chars for `char`, subwords for `bpe`)
    DM: int                 # residual stream width
    DK: int                 # per-head query/key/value dimension
    NH: int                 # attention heads
    DH: int                 # feed-forward hidden width
    NL: int                 # transformer blocks
    lr: float               # peak learning rate
    weight_decay: float     # decoupled AdamW weight decay (2D+ weights only)
    grad_clip: float        # global L2 gradient clip norm
    batch: int              # windows per optimizer step
    passes: float           # passes over corpus (or fraction for A0/smoke)
    target_chars: int       # total training characters budgeted
    warmup_steps: int
    dtype: str              # "f64" | "f32" | "bf16"
    predicted_nats: float   # pre-committed expected held-out loss (nats/char)
    gate_rule: str          # human-readable gate criterion from PLAN.md

    @property
    def L2(self) -> int:
        return self.L // 2

    @property
    def steps(self) -> int:
        return self.steps_for(chars_per_token=1.0)

    def steps_for(self, chars_per_token: float = 1.0) -> int:
        """Optimizer steps needed to read `target_chars` at `chars_per_token` compression."""
        target_tokens = float(self.target_chars) / max(1e-6, float(chars_per_token))
        tokens_per_step = max(self.batch * self.L, 1)
        return max(1, int(round(target_tokens / tokens_per_step)))

    def param_count(self, vocab_size: int = 96) -> int:
        return count_params(
            V=vocab_size, L=self.L, DM=self.DM, DK=self.DK,
            NH=self.NH, DH=self.DH, NL=self.NL,
        )

    def sel_data_dims(self, vocab_size: int) -> dict[str, int]:
        return {
            "V": int(vocab_size),
            "L": int(self.L),
            "L2": int(self.L2),
            "DM": int(self.DM),
            "DK": int(self.DK),
            "NH": int(self.NH),
            "DH": int(self.DH),
            "NL": int(self.NL),
        }

    def to_dict(self, vocab_size: int = 96, chars_per_token: float = 1.0) -> dict:
        d = asdict(self)
        d["L2"] = self.L2
        st = self.steps_for(chars_per_token)
        n_p = self.param_count(vocab_size)
        tokens_read = int(round(float(self.target_chars) / max(1e-6, float(chars_per_token))))
        d["steps"] = st
        d["params"] = n_p
        d["chars_per_token"] = float(chars_per_token)
        d["effective_char_context"] = int(round(self.L * chars_per_token))
        d["target_tokens"] = tokens_read
        d.update(estimate_cost(n_p, tokens_read))
        return d


def count_params(*, V: int, L: int, DM: int, DK: int, NH: int, DH: int, NL: int) -> int:
    """Exact parameter count of `models/char.sel` and `models/bpe.sel`:
      embed(V, DM):           V * DM
      posenc(L, DM):          L * DM
      NL x attn(DM, DK, NH):  NL * 4 * (NH * DK * DM)     [Wq, Wk, Wv, Wo]
      NL x ffn(DM, DH):       NL * (2 * DH * DM + DH + DM) [W1, b1, W2, b2]
      out(DM, V):             V * DM
    """
    embed = V * DM
    posenc = L * DM
    attn = 4 * NH * DK * DM
    ffn = 2 * DH * DM + DH + DM
    head = V * DM
    return int(embed + posenc + NL * (attn + ffn) + head)


def param_shapes(*, V: int, L: int, DM: int, DK: int, NH: int, DH: int, NL: int) -> dict[str, tuple[int, ...]]:
    """Exact dictionary of dotted SEL module parameter names -> shapes."""
    shapes: dict[str, tuple[int, ...]] = {
        "embed0.Em": (V, DM),
        "posenc0.P": (L, DM),
    }
    for b in range(NL):
        shapes[f"attn{b}.Wq"] = (NH, DK, DM)
        shapes[f"attn{b}.Wk"] = (NH, DK, DM)
        shapes[f"attn{b}.Wv"] = (NH, DK, DM)
        shapes[f"attn{b}.Wo"] = (NH, DM, DK)
        shapes[f"ffn{b}.W1"] = (DH, DM)
        shapes[f"ffn{b}.b1"] = (DH,)
        shapes[f"ffn{b}.W2"] = (DM, DH)
        shapes[f"ffn{b}.b2"] = (DM,)
    shapes["out0.Wo"] = (V, DM)
    return shapes


def estimate_cost(n_params: int, tokens_read: int, h100_usd_per_hr: float = 3.0) -> dict[str, float]:
    """Compute and wall-clock estimates matching docs/PLAN.md conventions:
      - Operations = 6 * weights * symbols (tokens or characters) read
      - H100 sustained = 4.0e14 FLOP/s (40% MFU in bf16)
      - M3 Ultra sustained = 5.5e11 FLOP/s (measured in sel today)
    """
    flops = 6.0 * float(n_params) * float(tokens_read)
    h100_hours = flops / (4.0e14 * 3600.0)
    mac_hours = flops / (5.5e11 * 3600.0)
    return {
        "flops": flops,
        "h100_hours": h100_hours,
        "h100_usd": h100_hours * h100_usd_per_hr,
        "m3_ultra_hours": mac_hours,
        "m3_ultra_days": mac_hours / 24.0,
    }


TINYSTORIES_TRAIN_CHARS = 2_200_000_000   # ~2.2 GB full TinyStories train split

# Context length selected empirically by Rung A1 (`judge_a1` in `results/ladder/README.md`)
# across both `models/char.sel` (0.717 nats/char @ L=128) and `models/bpe.sel` (0.554 nats/char
# @ L=128, ~505 chars). All subsequent scaling rungs (A2, A3, A4) hold L fixed at
# `A1_SELECTED_CONTEXT_L` unless explicitly overridden via `--context` for context ablations.
A1_SELECTED_CONTEXT_L = 128


# Pre-registered Ladder A specifications (predictions committed ahead of runs).
LADDER_A: dict[str, RungSpec] = {
    # Fast CI & local smoke rung (~111k weights for char V=65, ~168k for bpe V=512)
    "tiny": RungSpec(
        name="tiny", stage="smoke",
        L=64, DM=64, DK=16, NH=4, DH=256, NL=2,
        lr=3e-3, weight_decay=0.01, grad_clip=1.0,
        batch=32, passes=1.0, target_chars=409_600, warmup_steps=20,
        dtype="f32", predicted_nats=1.85,
        gate_rule="Smoke check: beats 2-gram baseline and matches numpy forward to 1e-5",
    ),
    # Rung A0: exact port of sel's stories.sel (1.4M weights, L=128, 17.2M chars)
    "A0": RungSpec(
        name="A0", stage="A0",
        L=128, DM=192, DK=48, NH=4, DH=768, NL=3,
        lr=1e-3, weight_decay=0.0, grad_clip=1.0,
        batch=64, passes=0.8, target_chars=17_203_200, warmup_steps=150,
        dtype="f32", predicted_nats=0.97,
        gate_rule="Reproduces stories.sel (~0.97 nats/char at 17.2M chars) and beats 4-gram counts",
    ),
    # Rung A1: context sweep {128, 256, 512, 1024} at fixed ~1.4M core width/depth
    "A1_128": RungSpec(
        name="A1_128", stage="A1",
        L=128, DM=192, DK=48, NH=4, DH=768, NL=3,
        lr=1e-3, weight_decay=0.05, grad_clip=1.0,
        batch=64, passes=0.05, target_chars=110_000_000, warmup_steps=500,
        dtype="bf16", predicted_nats=0.86,
        gate_rule="Baseline point of A1 context sweep (strided tail_loss)",
    ),
    "A1_256": RungSpec(
        name="A1_256", stage="A1",
        L=256, DM=192, DK=48, NH=4, DH=768, NL=3,
        lr=1e-3, weight_decay=0.05, grad_clip=1.0,
        batch=64, passes=0.05, target_chars=110_000_000, warmup_steps=500,
        dtype="bf16", predicted_nats=0.81,
        gate_rule="Context sweep L=256; compare strided tail_loss against best L",
    ),
    "A1_512": RungSpec(
        name="A1_512", stage="A1",
        L=512, DM=192, DK=48, NH=4, DH=768, NL=3,
        lr=1e-3, weight_decay=0.05, grad_clip=1.0,
        batch=64, passes=0.05, target_chars=110_000_000, warmup_steps=500,
        dtype="bf16", predicted_nats=0.77,
        gate_rule="Context sweep L=512; pick shortest L within 0.01 nats of best",
    ),
    "A1_1024": RungSpec(
        name="A1_1024", stage="A1",
        L=1024, DM=192, DK=48, NH=4, DH=768, NL=3,
        lr=1e-3, weight_decay=0.05, grad_clip=1.0,
        batch=32, passes=0.05, target_chars=110_000_000, warmup_steps=500,
        dtype="bf16", predicted_nats=0.76,
        gate_rule="Natural ceiling of single TinyStories (~900 chars avg); shortest L within 0.01 wins",
    ),
    # Rung A2: size sweep (1.4M, 5M, 20M, 80M core weights; 2.93M..84.29M with V=4096 BPE),
    # each reading 2.2 GB once at A1's selected context L = A1_SELECTED_CONTEXT_L (128).
    "A2_1M4": RungSpec(
        name="A2_1M4", stage="A2",
        L=A1_SELECTED_CONTEXT_L, DM=192, DK=48, NH=4, DH=768, NL=3,
        lr=1e-3, weight_decay=0.1, grad_clip=1.0,
        batch=128, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=1000,
        dtype="bf16", predicted_nats=0.73,
        gate_rule="Point 1 of TinyStories empirical scaling curve (1.4M, 1 pass, L=128)",
    ),
    "A2_5M": RungSpec(
        name="A2_5M", stage="A2",
        L=A1_SELECTED_CONTEXT_L, DM=256, DK=32, NH=8, DH=1024, NL=6,
        lr=8e-4, weight_decay=0.1, grad_clip=1.0,
        batch=128, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=1200,
        dtype="bf16", predicted_nats=0.64,
        gate_rule="Beats A2_1M4; smooth power-law descent on held-out tail_loss",
    ),
    "A2_20M": RungSpec(
        name="A2_20M", stage="A2",
        L=A1_SELECTED_CONTEXT_L, DM=448, DK=56, NH=8, DH=1792, NL=8,
        lr=6e-4, weight_decay=0.1, grad_clip=1.0,
        batch=128, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=1500,
        dtype="bf16", predicted_nats=0.56,
        gate_rule="Beats A2_5M; Chinchilla sweet-spot candidate at ~110 chars/weight",
    ),
    "A2_80M": RungSpec(
        name="A2_80M", stage="A2",
        L=A1_SELECTED_CONTEXT_L, DM=768, DK=64, NH=12, DH=3072, NL=11,
        lr=4e-4, weight_decay=0.1, grad_clip=1.0,
        batch=128, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=2000,
        dtype="bf16", predicted_nats=0.51,
        gate_rule="Beats A2_20M; anchors 4-point fit L(N) = E_inf + A * N^(-alpha)",
    ),
    "A2_80M_DILOCO": RungSpec(
        name="A2_80M_DILOCO", stage="DILOCO",
        L=128, DM=768, DK=64, NH=12, DH=3072, NL=11,
        lr=4.5e-5, weight_decay=0.04, grad_clip=1.0,
        batch=32, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=150,
        dtype="f32", predicted_nats=0.285,
        gate_rule="84.29M L=128 native A2_80M dual-backend DiLoCo rung (Mac Metal + Colab CUDA, equal batch=32 = 4,096 tok/step)",
    ),
    "HYPERCLONE_382M_L512": RungSpec(
        name="HYPERCLONE_382M_L512", stage="DILOCO",
        L=512, DM=1536, DK=64, NH=24, DH=6144, NL=13,
        lr=3.4e-5, weight_decay=0.04, grad_clip=1.0,
        batch=8, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=200,
        dtype="f32", predicted_nats=0.265,
        gate_rule="381.52M L=512 4.53x antisymmetric Twin-Head/Twin-FFN + 2 interior depth layers HyperClone from Golden 84.29M (batch=8 = 4,096 tok/step)",
    ),
    "HYPERCLONE_1730M_L1024": RungSpec(
        name="HYPERCLONE_1730M_L1024", stage="DILOCO",
        L=1024, DM=3072, DK=64, NH=48, DH=12288, NL=15,
        lr=2.2e-5, weight_decay=0.04, grad_clip=1.0,
        batch=1, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=250,
        dtype="f32", predicted_nats=0.245,
        gate_rule="1.727B (1,727,235,072 params) L=1024 2x Twin-Head/Twin-FFN width (DM=3072, NH=48, DH=12288) + 2 interleaved depth blocks (NL=15) RMS-perturbed HyperClone from Round-108 381.52M",
    ),
    # Rung A3: size recommended by A2 fit (N* = 40M knee `A3_40M`), read 4 times at L=128
    "A3_40M": RungSpec(
        name="A3_40M", stage="A3",
        L=A1_SELECTED_CONTEXT_L, DM=576, DK=64, NH=9, DH=2304, NL=10,
        lr=5e-4, weight_decay=0.1, grad_clip=1.0,
        batch=128, passes=4.0, target_chars=4 * TINYSTORIES_TRAIN_CHARS, warmup_steps=2500,
        dtype="bf16", predicted_nats=0.285,
        gate_rule="4-epoch point at judge_a2's recommended N*=40M knee (44.63M with V=4096 BPE, L=128)",
    ),
    # Rung A4_80M: 2x A2's recommended size (2*N* = 80M, 84.29M with V=4096 BPE), read 4 times at L=128
    # (alias `A3` retained at the identical 80M 4-pass geometry for CLI backwards-compatibility)
    "A4_80M": RungSpec(
        name="A4_80M", stage="A4",
        L=A1_SELECTED_CONTEXT_L, DM=768, DK=64, NH=12, DH=3072, NL=11,
        lr=4e-4, weight_decay=0.1, grad_clip=1.0,
        batch=128, passes=4.0, target_chars=4 * TINYSTORIES_TRAIN_CHARS, warmup_steps=3000,
        dtype="bf16", predicted_nats=0.278,
        gate_rule="THE CEILING (2*N*=80M, 4 passes, L=128): improves < 0.01 nats over A3_40M (or overfits)",
    ),
    "A3": RungSpec(
        name="A3", stage="A3",
        L=A1_SELECTED_CONTEXT_L, DM=768, DK=64, NH=12, DH=3072, NL=11,
        lr=4e-4, weight_decay=0.1, grad_clip=1.0,
        batch=128, passes=4.0, target_chars=4 * TINYSTORIES_TRAIN_CHARS, warmup_steps=3000,
        dtype="bf16", predicted_nats=0.47,
        gate_rule="80M 4-epoch spec (matches A2_80M / A4_80M geometry at L=128)",
    ),
    # Rung A4: 2x 80M (~161M core weights; 162.88M with V=4096 BPE; requires ZIP64 >4.29 GB .npz), 4 passes at L=128
    "A4": RungSpec(
        name="A4", stage="A4",
        L=A1_SELECTED_CONTEXT_L, DM=960, DK=64, NH=15, DH=3840, NL=14,
        lr=3e-4, weight_decay=0.1, grad_clip=1.0,
        batch=128, passes=4.0, target_chars=4 * TINYSTORIES_TRAIN_CHARS, warmup_steps=4000,
        dtype="bf16", predicted_nats=0.465,
        gate_rule="Extended 160M 4-pass ceiling rung if A4_80M gains >= 0.01 nats over A3_40M",
    ),
    # Big-Lily 104.18M L=512 (upscaled 23.01M -> 104,181,504 weights at V=4096 BPE, ~2,020 chars/window)
    "BIG_LILY_L512": RungSpec(
        name="BIG_LILY_L512", stage="DILOCO",
        L=512, DM=896, DK=56, NH=16, DH=3584, NL=10,
        lr=1.2e-4, weight_decay=0.05, grad_clip=1.0,
        batch=16, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=200,
        dtype="f32", predicted_nats=0.285,
        gate_rule="104.18M L=512 Big-Lily mixed-backend DiLoCo rung (Mac Metal + Colab CUDA, equal batch=16)",
    ),
    # Big-Lily 104.64M L=1024 (prefix-exact posenc0.P extension 512 -> 1024, 104,639,232 weights at V=4096 BPE, ~4,040 chars/window)
    "BIG_LILY_L1024": RungSpec(
        name="BIG_LILY_L1024", stage="DILOCO",
        L=1024, DM=896, DK=56, NH=16, DH=3584, NL=10,
        lr=1.0e-4, weight_decay=0.05, grad_clip=1.0,
        batch=8, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=200,
        dtype="f32", predicted_nats=0.275,
        gate_rule="104.64M L=1024 Big-Lily mixed-backend DiLoCo rung (Mac Metal + Colab CUDA + Mac CPU, equal GPU batch=8 = 8,192 tok/step)",
    ),
    # Bigger-Lily L=2048 (Mac Studio Metal + 32-core CPU native DiLoCo, ~8,080 chars/window):
    # (a) BIGGER_LILY_L2048: 105.56M weights (warm-seeded posenc0.P 1024 -> 2048)
    # (b) BIGGER_LILY_210M_L2048: 201.94M weights (2x function-preserving HyperClone NL 10 -> 20 + warm-seeded L=2048)
    "BIGGER_LILY_L2048": RungSpec(
        name="BIGGER_LILY_L2048", stage="DILOCO",
        L=2048, DM=896, DK=56, NH=16, DH=3584, NL=10,
        lr=8.0e-5, weight_decay=0.05, grad_clip=1.0,
        batch=4, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=200,
        dtype="f32", predicted_nats=0.270,
        gate_rule="105.56M L=2048 Bigger-Lily Mac-Studio-only DiLoCo rung (warm-seeded posenc0.P[1024:2048], batch=4 = 8,192 tok/step)",
    ),
    "BIGGER_LILY_210M_L2048": RungSpec(
        name="BIGGER_LILY_210M_L2048", stage="DILOCO",
        L=2048, DM=896, DK=56, NH=16, DH=3584, NL=20,
        lr=6.0e-5, weight_decay=0.05, grad_clip=1.0,
        batch=4, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=250,
        dtype="f32", predicted_nats=0.265,
        gate_rule="201.94M L=2048 Bigger-Lily 2x HyperClone depth (NL=20) + 2x context Mac-Studio-only DiLoCo rung",
    ),
    # Biggest-Lily 943.41M L=2048 (2x antisymmetric Twin-Head/Twin-FFN width DM 896->1792, NH 16->32, DH 3584->7168
    # + 4 interleaved zero-residual blocks NL 20->24 = 943,408,128 weights at V=4096 BPE, ~8,192 chars/window):
    "BIGGEST_LILY_943M_L2048": RungSpec(
        name="BIGGEST_LILY_943M_L2048", stage="DILOCO",
        L=2048, DM=1792, DK=56, NH=32, DH=7168, NL=24,
        lr=3.5e-5, weight_decay=0.05, grad_clip=1.0,
        batch=1, passes=1.0, target_chars=TINYSTORIES_TRAIN_CHARS, warmup_steps=300,
        dtype="f32", predicted_nats=0.250,
        gate_rule="943.41M L=2048 Biggest-Lily 2x Twin-Head width (DM=1792, NH=32) + NL=24 HyperClone DiLoCo rung (batch=1 bounded Metal working set)",
    ),
}


def get_rung(name: str) -> RungSpec:
    if name in LADDER_A:
        return LADDER_A[name]
    upper = name.upper()
    for k, v in LADDER_A.items():
        if k.upper() == upper:
            return v
    raise KeyError(f"Unknown rung {name!r}; available: {', '.join(LADDER_A)}")


def pick_a1_context(losses_by_L: dict[int, float], margin_nats: float = 0.01) -> int:
    """PLAN.md A1 gate: pick the shortest context L within `margin_nats` of the best."""
    if not losses_by_L:
        raise ValueError("losses_by_L cannot be empty")
    best = min(losses_by_L.values())
    for length in sorted(losses_by_L):
        if losses_by_L[length] <= best + margin_nats + 1e-12:
            return length
    return min(losses_by_L, key=losses_by_L.get)


def nats_to_bpc(nats: float) -> float:
    """Convert nats/character to bits/character (Shannon's units)."""
    return float(nats) / math.log(2.0)
