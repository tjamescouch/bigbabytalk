"""bigbabytalk: Ladder A model family (`models/char.sel`, `models/bpe.sel`, `models/taught.sel`)
and verification harness for scaling babytalk to TinyStories' entropy ceiling."""

from .bpe import BPETokenizer
from .models import MODEL_FAMILY, MODELS_DIR, TRAINABLE_MODELS, ModelVariant, get_model
from .rungs import LADDER_A, RungSpec, count_params, get_rung

__all__ = [
    "BPETokenizer",
    "LADDER_A",
    "MODELS_DIR",
    "MODEL_FAMILY",
    "ModelVariant",
    "RungSpec",
    "TRAINABLE_MODELS",
    "count_params",
    "get_model",
    "get_rung",
]
__version__ = "0.2.0"
