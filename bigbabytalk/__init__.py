"""bigbabytalk: Ladder A architecture, data pipeline, dual SEL/JAX engine, and verification suite."""

from .rungs import LADDER_A, RungSpec, count_params, estimate_cost, get_rung

__all__ = ["LADDER_A", "RungSpec", "count_params", "estimate_cost", "get_rung"]
__version__ = "0.1.0"
