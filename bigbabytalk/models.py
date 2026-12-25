"""Registry for the `models/` family of big babies (`char`, `bpe`, `taught`, `grpo`, `dream`)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PACKAGE_ROOT / "src" / "models"


@dataclass(frozen=True)
class ModelVariant:
    name: str
    sel_filename: str
    tokenizer: str                 # "char" | "bpe"
    shard_dtype: str               # "uint8" | "uint16"
    default_vocab_tiny: int        # default V on tiny smoke corpus
    default_vocab_ladder: int      # default V on full 2.2 GB TinyStories
    default_chars_per_token: float # planning compression ratio (chars / token)
    summary: str

    @property
    def sel_path(self) -> Path:
        return MODELS_DIR / self.sel_filename


MODEL_FAMILY: dict[str, ModelVariant] = {
    "char": ModelVariant(
        name="char",
        sel_filename="char.sel",
        tokenizer="char",
        shard_dtype="uint8",
        default_vocab_tiny=65,
        default_vocab_ladder=96,
        default_chars_per_token=1.0,
        summary="Raw character causal transformer (uint8 shards, relearns spelling from scratch)",
    ),
    "bpe": ModelVariant(
        name="bpe",
        sel_filename="bpe.sel",
        tokenizer="bpe",
        shard_dtype="uint16",
        default_vocab_tiny=512,
        default_vocab_ladder=4096,
        default_chars_per_token=3.8,
        summary="Byte-pair encoded causal transformer (uint16 shards, exact Clen[y]-normalized nats/char)",
    ),
    "taught": ModelVariant(
        name="taught",
        sel_filename="taught.sel",
        tokenizer="char",
        shard_dtype="uint8",
        default_vocab_tiny=65,
        default_vocab_ladder=65,
        default_chars_per_token=1.0,
        summary="Teacher-to-silicon soft distillation student for babytalk's 34,112-weight talk_lm.v chip",
    ),
    "grpo": ModelVariant(
        name="grpo",
        sel_filename="grpo.sel",
        tokenizer="bpe",
        shard_dtype="uint16",
        default_vocab_tiny=512,
        default_vocab_ladder=4096,
        default_chars_per_token=3.8,
        summary="Continual Predictive-Sentiment GRPO + Schulman KL + SFT anchor replay on r2_08",
    ),
    "dream": ModelVariant(
        name="dream",
        sel_filename="dream.sel",
        tokenizer="bpe",
        shard_dtype="uint16",
        default_vocab_tiny=512,
        default_vocab_ladder=4096,
        default_chars_per_token=3.8,
        summary="Offline Dream-phase context distillation (soft_xent against wake teacher Ptr) + SFT anchor on r2_08",
    ),
}

TRAINABLE_MODELS: tuple[str, ...] = ("char", "bpe")


def get_model(name: str) -> ModelVariant:
    key = name.strip().lower()
    if key in MODEL_FAMILY:
        return MODEL_FAMILY[key]
    raise KeyError(f"Unknown model variant {name!r}; available in models/: {', '.join(MODEL_FAMILY)}")
