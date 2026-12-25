"""Thin compatibility re-export of native `sel.mutator` (`tjamescouch/sel`)."""
from __future__ import annotations

import os
from pathlib import Path
import sys

try:
    import sel.mutator as _m
except ModuleNotFoundError:
    _here = Path(__file__).resolve().parent
    for _cand in (
        Path(os.environ["SEL_PYTHON_SRC"]) if os.environ.get("SEL_PYTHON_SRC") else None,
        _here.parent / "sel" / "src",
        _here.parent / "selection-calculus" / "sel" / "src",
        Path.home() / "dev" / "sel" / "src",
        Path.home() / "dev" / "selection-calculus" / "sel" / "src",
    ):
        if _cand is not None and (_cand / "sel" / "mutator.py").is_file():
            sys.path.insert(0, str(_cand))
            break
    import sel.mutator as _m

from sel.mutator import (  # noqa: E402,F401
    ALL_KINDS,
    BYPASSABLE,
    DEFAULT_COSTS,
    DEFAULT_KINDS,
    Mutant,
    SelMutator,
    Site,
    mutate_cmd,
)

if __name__ == "__main__":
    raise SystemExit(mutate_cmd())
