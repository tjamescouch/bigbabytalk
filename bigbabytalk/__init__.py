"""bigbabytalk: Ladder A model family (`models/char.sel`, `models/bpe.sel`, `models/taught.sel`)
and verification harness for scaling babytalk to TinyStories' entropy ceiling."""

from .bpe import BPETokenizer
from .metal import (
    MetalCompileArtifact,
    compile_to_metal,
    eval_on_sel2metal,
    find_sel2metal,
    has_sel2metal,
)
from .models import MODEL_FAMILY, MODELS_DIR, TRAINABLE_MODELS, ModelVariant, get_model
from .preschool_benchmarks import (
    PreschoolDataLoader,
    PreschoolItem,
    evaluate_preschool_on_kindera,
    get_benchmarks_cache_dir,
    get_sel_cache_root,
    load_preschool_benchmark,
    load_preschool_dataloader,
)
from .rungs import A1_SELECTED_CONTEXT_L, LADDER_A, RungSpec, count_params, get_rung

__all__ = [
    "A1_SELECTED_CONTEXT_L",
    "BPETokenizer",
    "LADDER_A",
    "MODELS_DIR",
    "MODEL_FAMILY",
    "MetalCompileArtifact",
    "ModelVariant",
    "PreschoolDataLoader",
    "PreschoolItem",
    "RungSpec",
    "TRAINABLE_MODELS",
    "compile_to_metal",
    "count_params",
    "eval_on_sel2metal",
    "evaluate_preschool_on_kindera",
    "find_sel2metal",
    "get_benchmarks_cache_dir",
    "get_model",
    "get_rung",
    "get_sel_cache_root",
    "has_sel2metal",
    "load_preschool_benchmark",
    "load_preschool_dataloader",
]
__version__ = "0.2.0"
