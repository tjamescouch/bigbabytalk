"""Clean CLI script for AST-level `.sel` ablations over `src/models/*.sel` via `SelMutator`.

Examples:
    python3 experiments/ablate_sel.py src/models/bpe.sel
    python3 experiments/ablate_sel.py src/models/bpe.sel --energy 0.25 --diff
    python3 experiments/ablate_sel.py src/models/dream.sel --ladder 0.1,0.25,0.5,1.0 --targets fit
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sel_mutator import ALL_KINDS, BYPASSABLE, DEFAULT_KINDS, SelMutator

DEFAULT_PROTECT = (
    "pos", "M", "Dtr", "Dte",
    "full_chars", "tail_chars", "loss", "tail_loss", "tok_loss", "tok_tail_loss",
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ablate a bigbabytalk src/models/*.sel program by energy.")
    ap.add_argument("file", nargs="?", default=str(REPO_ROOT / "src" / "models" / "bpe.sel"))
    ap.add_argument("--energy", type=float, default=None, help="Energy fraction in [0, 1]; omit to list sites.")
    ap.add_argument("--ladder", default=None, help="Comma-separated nested energy ladder (e.g. 0.1,0.25,0.5,1.0).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--protect", nargs="*", default=DEFAULT_PROTECT)
    ap.add_argument("--kinds", nargs="*", default=DEFAULT_KINDS, choices=ALL_KINDS)
    ap.add_argument("--diff", action="store_true", help="Print unified diff instead of full .sel source.")
    ap.add_argument("--unicode", action="store_true")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args(argv)

    src = Path(args.file).read_text(encoding="utf-8")
    m = SelMutator(
        src,
        seed=args.seed,
        targets=args.targets,
        protect=args.protect,
        kinds=args.kinds,
        bypassable=BYPASSABLE | {"rms", "silu"},
    )

    if args.ladder is not None:
        levels = [float(x.strip()) for x in args.ladder.split(",") if x.strip()]
        for mut in m.ladder(levels, seed=args.seed):
            print(mut)
            if args.diff and mut.diff:
                print(mut.diff)
        return 0

    if args.energy is None:
        for s in m.sites:
            print(s)
        print(f"{len(m.sites)} sites; energy 1.0 spends {m.total_energy():g}")
        return 0

    mut = m.mutate(args.energy, seed=args.seed)
    text = mut.diff if args.diff else (mut.unicode if args.unicode else mut.source)
    if args.out:
        Path(args.out).write_text((mut.unicode if args.unicode else mut.source) + "\n", encoding="utf-8")
        print(mut)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
