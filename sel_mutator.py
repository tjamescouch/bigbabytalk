"""SelMutator: ablate a sel program by rewriting its syntax tree.

    from sel_mutator import SelMutator

    m = SelMutator(open("src/models/emergent_game.sel").read(), targets=("attn", "ffn", "block", "net"))
    for site in m.sites:              # every place an ablation can land
        print(site)
    mutant = m.mutate(energy=0.25)    # spend a quarter of the available energy
    print(mutant.diff)                # what changed, as a unified diff
    open("variant.sel", "w").write(mutant.source)

Energy
------
Every ablation has a cost (see DEFAULT_COSTS). For a given seed the mutator
fixes one order in which it would apply ablations, skipping any that clash
with one already taken. `energy` is the fraction of that sequence's total cost
to spend: 0 returns the program unchanged, 1 applies every ablation in the
sequence. Because the order is fixed by the seed, mutants are nested: the
edits in mutate(0.2) are a prefix of the edits in mutate(0.5). That gives a
dose-response ladder from a single seed (see `ladder`).

Kinds of ablation
-----------------
    drop_term        a + b  ->  a   or  b        (a - b -> a  or  -b)
    drop_stage       f >> g ->  f   or  g
    unrepeat         f ** n ->  f
    bypass           relu(x) -> x                (names in `bypassable`)
    drop_constraint  ... st c1, c2  ->  ... st c1
    perturb          0.001 -> 0.002 or 0.0005    (off by default)

Shapes, index lists, ranges, binders, comparisons, exponents, repeat counts
and the arguments of module constructors are never touched.

Validity
--------
The tree rewrite always yields a program that parses. It cannot know whether
the program still type-checks: dropping the embedding stage parses fine and
fails at run time. Pass `validate=` (a function from source text to bool) to
filter. `SelMutator.loads(...)` builds one from sel.Program; `SelMutator.compiles(...)`
builds one using the native `sel2metal` compiler.

Requires the `selection-calculus` package (import name `sel`).
"""
from __future__ import annotations

import difflib
import hashlib
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Callable, Iterable, Optional

try:
    import sel
    import sel.nodes as N
except ModuleNotFoundError:
    _here = Path(__file__).resolve().parent
    for _cand in (
        Path(os.environ.get("SEL_PYTHON_SRC", "")) if os.environ.get("SEL_PYTHON_SRC") else None,
        _here.parent / "selection-calculus" / "sel" / "src",
        _here.parent.parent / "selection-calculus" / "sel" / "src",
        Path("/Users/jamescouch/dev/selection-calculus/sel/src"),
    ):
        if _cand is not None and (_cand / "sel" / "__init__.py").is_file():
            sys.path.insert(0, str(_cand))
            break
    import sel
    import sel.nodes as N

__all__ = ["SelMutator", "Site", "Mutant", "DEFAULT_COSTS", "DEFAULT_KINDS", "ALL_KINDS"]

ALL_KINDS = ("drop_term", "drop_stage", "unrepeat", "bypass", "drop_constraint", "perturb")
DEFAULT_KINDS = ("drop_term", "drop_stage", "unrepeat", "bypass", "drop_constraint")
DEFAULT_COSTS = {"drop_term": 1.0, "drop_stage": 2.0, "unrepeat": 2.0, "bypass": 1.0,
                 "drop_constraint": 1.0, "perturb": 0.25}

# single-argument functions that can be replaced by their argument
BYPASSABLE = frozenset({"relu", "tanh", "sigmoid", "softplus", "softmax", "norm", "abs",
                        "erf", "clip", "sg"})
# calls whose arguments are sizes, paths or data handles, not model terms
STRUCTURAL_CALLS = frozenset({"linspace", "logspace", "zeros", "ones", "reshape", "len",
                              "data", "windows", "text", "corpus", "csv", "images",
                              "top", "topk"})
FROZEN_FIELDS = frozenset({"type", "shape", "index", "domain", "binds", "decls", "params",
                           "temp", "options"})
COMPARISONS = frozenset({"=", "!=", "<", "<=", ">", ">=", ".."})


@dataclass(frozen=True)
class Site:
    """One place where one ablation can be applied."""
    index: int
    kind: str
    where: str            # top-level definition the site sits in
    text: str             # human-readable description
    cost: float
    path: tuple           # steps from the statement list down to the node
    detail: object = None  # which side / which constraint
    removes: tuple = ()   # sub-paths this edit deletes

    def __str__(self) -> str:
        return f"[{self.index:>3}] {self.kind:<15} {self.where:<12} {self.text}"


@dataclass(frozen=True)
class Mutant:
    """An ablated program."""
    source: str           # ASCII sel, canonical form
    edits: tuple          # the Sites applied, in order
    energy: float         # fraction of the available energy actually spent
    cost: float
    original: str         # the unmutated program in the same canonical form
    tree: tuple

    @property
    def id(self) -> str:
        """Hash of the canonical source: names the variant."""
        return hashlib.sha256(self.source.encode()).hexdigest()[:12]

    @property
    def unicode(self) -> str:
        return sel.to_unicode(list(self.tree))

    @property
    def diff(self) -> str:
        return "\n".join(difflib.unified_diff(
            self.original.splitlines(), self.source.splitlines(),
            "original", f"mutant {self.id}", lineterm="", n=0))

    def __str__(self) -> str:
        head = f"mutant {self.id}: {len(self.edits)} edits, energy {self.energy:.2f}"
        return "\n".join([head] + [f"  {e}" for e in self.edits])


def _snip(node, width: int = 48) -> str:
    try:
        s = sel.to_ascii(node)
    except Exception:
        s = type(node).__name__
    s = " ".join(s.split())
    return s if len(s) <= width else s[: width - 1] + "…"


def _children(node):
    for f in fields(node):
        v = getattr(node, f.name)
        if is_dataclass(v):
            yield (f.name, None), v
        elif isinstance(v, tuple):
            for i, x in enumerate(v):
                if is_dataclass(x):
                    yield (f.name, i), x


def _starts(path: tuple, prefix: tuple) -> bool:
    return path[: len(prefix)] == prefix


class SelMutator:
    """Enumerates ablation sites in a sel program and applies them by energy.

    source       sel source text
    seed         default seed for the order in which ablations are applied
    targets      only touch these top-level definitions (default: all)
    protect      never touch these top-level definitions (metrics, data, masks)
    kinds        which kinds of ablation to consider
    costs        overrides for DEFAULT_COSTS
    bypassable   function names that `bypass` may remove
    perturb_factor  a perturbed number is multiplied or divided by this
    validate     optional function(source) -> bool; ablations that make it
                 return False are skipped
    """

    def __init__(self, source: str, *, seed: int = 0,
                 targets: Optional[Iterable[str]] = None,
                 protect: Iterable[str] = (),
                 kinds: Iterable[str] = DEFAULT_KINDS,
                 costs: Optional[dict] = None,
                 bypassable: Iterable[str] = BYPASSABLE,
                 perturb_factor: float = 2.0,
                 validate: Optional[Callable[[str], bool]] = None):
        self.stmts = tuple(sel.parse(source))
        self.original = sel.to_ascii(list(self.stmts))
        if tuple(sel.parse(self.original)) != self.stmts:
            raise ValueError("program does not survive a print and re-parse; cannot mutate safely")
        self.seed = seed
        self.kinds = tuple(kinds)
        unknown = set(self.kinds) - set(ALL_KINDS)
        if unknown:
            raise ValueError(f"unknown kinds: {sorted(unknown)}; choose from {ALL_KINDS}")
        self.costs = {**DEFAULT_COSTS, **(costs or {})}
        self.bypassable = frozenset(bypassable)
        self.perturb_factor = float(perturb_factor)
        self.validate = validate
        self._targets = None if targets is None else frozenset(targets)
        self._protect = frozenset(protect)
        self._modules = frozenset(s.name for s in self.stmts if isinstance(s, N.Module))
        self._sequences: dict = {}

        found: list = []
        for i, st in enumerate(self.stmts):
            name = getattr(st, "name", None) or getattr(st, "target", None)
            if not isinstance(st, (N.Def, N.Module, N.Strategy)) or name is None:
                continue
            if name in self._protect or (self._targets is not None and name not in self._targets):
                continue
            self._scan(st, (("stmts", i),), name, found)
        self.sites: tuple = tuple(replace(s, index=k) for k, s in enumerate(found))

    # ------------------------------------------------------------ finding sites

    def _frozen(self, node, step) -> bool:
        """True if nothing below `node.<step>` may be edited."""
        field = step[0]
        if field in FROZEN_FIELDS:
            return True
        if isinstance(node, N.Index) and field == "args":
            return True
        if isinstance(node, N.BinOp):
            if node.op in COMPARISONS:
                return True
            if node.op in ("**", "^") and field == "right":
                return True
        if isinstance(node, N.Call):
            if field == "fn":
                return True
            if isinstance(node.fn, N.Name) and (node.fn.id in STRUCTURAL_CALLS
                                               or node.fn.id in self._modules):
                return True
        return False

    def _add(self, out, kind, where, text, path, detail=None, removes=()):
        if kind in self.kinds:
            out.append(Site(0, kind, where, text, self.costs[kind], path, detail, tuple(removes)))

    def _scan(self, node, path, where, out):
        if isinstance(node, N.BinOp) and node.op in ("+", "-", ">>"):
            kind = "drop_stage" if node.op == ">>" else "drop_term"
            noun = "stage" if node.op == ">>" else "term"
            for side, other in (("left", "right"), ("right", "left")):
                self._add(out, kind, where,
                          f"drop {noun} `{_snip(getattr(node, side))}` from `{_snip(node)}`",
                          path, side, [path + ((side, None),)])
        elif isinstance(node, N.BinOp) and node.op == "**":
            self._add(out, "unrepeat", where,
                      f"apply `{_snip(node.left)}` once instead of `{_snip(node.right)}` times",
                      path, None, [path + (("right", None),)])
        elif (isinstance(node, N.Call) and isinstance(node.fn, N.Name)
              and node.fn.id in self.bypassable and node.args):
            gone = [path + (("fn", None),)] + [path + (("args", i),) for i in range(1, len(node.args))]
            self._add(out, "bypass", where, f"remove `{node.fn.id}` around `{_snip(node.args[0])}`",
                      path, None, gone)
        elif (isinstance(node, N.App) and isinstance(node.fn, N.Name)
              and node.fn.id in self.bypassable):
            self._add(out, "bypass", where, f"remove `{node.fn.id}` before `{_snip(node.arg)}`",
                      path, None, [path + (("fn", None),)])
        elif isinstance(node, N.Binder):
            for i, c in enumerate(node.constraints):
                self._add(out, "drop_constraint", where, f"drop constraint `{_snip(c)}`",
                          path, i, [path + (("constraints", i),)])
        elif isinstance(node, N.Num):
            try:
                nonzero = float(node.text) != 0.0
            except ValueError:
                nonzero = False
            if nonzero:
                self._add(out, "perturb", where,
                          f"scale `{node.text}` by {self.perturb_factor:g} or 1/{self.perturb_factor:g}",
                          path)
        for step, child in _children(node):
            if not self._frozen(node, step):
                self._scan(child, path + (step,), where, out)

    # ------------------------------------------------------------ applying edits

    @staticmethod
    def _clash(a: Site, b: Site) -> bool:
        if a.path == b.path and a.kind == b.kind and (a.detail == b.detail
                                                      or a.kind in ("drop_term", "drop_stage")):
            return True          # same edit twice, or both sides of one operator
        return (any(_starts(b.path, r) for r in a.removes)
                or any(_starts(a.path, r) for r in b.removes))

    def _edit(self, node, site: Site, seed: int):
        k = site.kind
        if k in ("drop_term", "drop_stage"):
            if site.detail == "right":
                return node.left
            return N.Neg(node.right) if node.op == "-" else node.right
        if k == "unrepeat":
            return node.left
        if k == "bypass":
            return node.args[0] if isinstance(node, N.Call) else node.arg
        if k == "drop_constraint":
            keep = tuple(c for i, c in enumerate(node.constraints) if i != site.detail)
            return replace(node, constraints=keep)
        if k == "perturb":
            up = random.Random(seed * 1000003 + site.index).random() < 0.5
            v = float(node.text) * (self.perturb_factor if up else 1.0 / self.perturb_factor)
            if re.fullmatch(r"\d+", node.text):
                return N.Num(str(max(1, round(v))))
            text = f"{v:.6g}".replace("e+", "e").replace("e0", "e").replace("e-0", "e-")
            return N.Num(text)
        raise ValueError(k)

    def _rebuild(self, node, path, by_path, prefixes, seed):
        if path not in prefixes:
            return node
        changed = {}
        for f in fields(node):
            v = getattr(node, f.name)
            if is_dataclass(v):
                nv = self._rebuild(v, path + ((f.name, None),), by_path, prefixes, seed)
                if nv is not v:
                    changed[f.name] = nv
            elif isinstance(v, tuple):
                nv = tuple(self._rebuild(x, path + ((f.name, i),), by_path, prefixes, seed)
                           if is_dataclass(x) else x for i, x in enumerate(v))
                if any(a is not b for a, b in zip(nv, v)):
                    changed[f.name] = nv
        if changed:
            node = replace(node, **changed)
        # several constraints may go from one binder: highest index first
        here = sorted(by_path.get(path, ()), key=lambda s: -(s.detail if isinstance(s.detail, int) else 0))
        for s in here:
            node = self._edit(node, s, seed)
        return node

    def apply(self, sites: Iterable[Site], seed: Optional[int] = None) -> tuple:
        """The statement tuple with exactly these sites applied."""
        seed = self.seed if seed is None else seed
        by_path: dict = {}
        prefixes: set = set()
        for s in sites:
            by_path.setdefault(s.path, []).append(s)
            for n in range(1, len(s.path) + 1):
                prefixes.add(s.path[:n])
        out = []
        for i, st in enumerate(self.stmts):
            out.append(self._rebuild(st, (("stmts", i),), by_path, prefixes, seed))
        return tuple(out)

    def _ok(self, sites, seed) -> Optional[tuple]:
        """(tree, source) if the edited program parses back and validates, else None."""
        tree = self.apply(sites, seed)
        try:
            src = sel.to_ascii(list(tree))
            if tuple(sel.parse(src)) != tree:
                return None
        except Exception:
            return None
        if self.validate is not None and not self.validate(src):
            return None
        return tree, src

    def sequence(self, seed: Optional[int] = None) -> tuple:
        """The fixed order of compatible, valid ablations for this seed."""
        seed = self.seed if seed is None else seed
        if seed not in self._sequences:
            order = list(self.sites)
            random.Random(seed).shuffle(order)
            taken: list = []
            for s in order:
                if any(self._clash(s, t) for t in taken):
                    continue
                if self._ok(taken + [s], seed) is None:
                    continue
                taken.append(s)
            self._sequences[seed] = tuple(taken)
        return self._sequences[seed]

    def total_energy(self, seed: Optional[int] = None) -> float:
        """Cost of applying the whole sequence: what energy=1.0 spends."""
        return sum(s.cost for s in self.sequence(seed))

    # ------------------------------------------------------------ public

    def _mutant(self, sites, seed, total) -> Mutant:
        tree, src = self._ok(sites, seed) or (self.stmts, self.original)
        cost = sum(s.cost for s in sites)
        return Mutant(src, tuple(sites), cost / total if total else 0.0, cost, self.original, tree)

    def mutate_sites(self, sites: Iterable[Site], seed: Optional[int] = None) -> Mutant:
        """Build a `Mutant` directly from an explicit sequence of compatible `Site`s."""
        seed = self.seed if seed is None else seed
        site_tuple = tuple(sites)
        checked = self._ok(site_tuple, seed)
        if checked is None:
            raise ValueError(f"Requested sites failed parse/validation: {site_tuple}")
        total = sum(s.cost for s in self.sites) or 1.0
        return self._mutant(site_tuple, seed, total)

    def mutate(self, energy: Optional[float] = None, *, budget: Optional[float] = None,
               seed: Optional[int] = None) -> Mutant:
        """Ablate the program.

        energy   fraction of the available energy to spend, 0 to 1
        budget   or an absolute cost, in the units of `costs`
        seed     order of ablations; defaults to the mutator's seed

        Any energy above zero applies at least one ablation.
        """
        if (energy is None) == (budget is None):
            raise ValueError("give exactly one of energy or budget")
        seed = self.seed if seed is None else seed
        seq = self.sequence(seed)
        total = sum(s.cost for s in seq)
        if budget is None:
            if not 0.0 <= energy <= 1.0:
                raise ValueError("energy must be between 0 and 1")
            budget = energy * total
        chosen, spent = [], 0.0
        for s in seq:
            if spent + s.cost > budget + 1e-9:
                break
            chosen.append(s)
            spent += s.cost
        if not chosen and budget > 0 and seq:
            chosen = [seq[0]]
        return self._mutant(chosen, seed, total)

    def ladder(self, levels: Iterable[float] = (0.1, 0.25, 0.5, 1.0),
               seed: Optional[int] = None) -> list:
        """Nested mutants at rising energy: each contains the edits of the one before."""
        return [self.mutate(e, seed=seed) for e in levels]

    def singles(self) -> list:
        """One mutant per site: the leave-one-out ablation table."""
        total = sum(s.cost for s in self.sites)
        out = []
        for s in self.sites:
            if self._ok([s], self.seed) is not None:
                out.append(self._mutant([s], self.seed, total))
        return out

    def sample(self, energy: float, n: int, seed: Optional[int] = None) -> list:
        """Up to n distinct mutants at one energy, from consecutive seeds."""
        seed = self.seed if seed is None else seed
        seen, out = {hashlib.sha256(self.original.encode()).hexdigest()[:12]}, []
        for k in range(20 * max(n, 1)):
            m = self.mutate(energy, seed=seed + k)
            if m.id not in seen:
                seen.add(m.id)
                out.append(m)
                if len(out) == n:
                    break
        return out

    @staticmethod
    def loads(data: Optional[dict] = None, probe: Optional[str] = None, **program_kwargs):
        """A validator: the program must build as a sel.Program.

        probe   name to evaluate after building, to force shape checks, e.g. "loss"
        """
        def check(source: str) -> bool:
            try:
                p = sel.Program(source, data=data, **program_kwargs)
                if probe is not None:
                    p[probe]
                return True
            except Exception:
                return False
        return check

    @staticmethod
    def compiles(
        sel2metal_bin: str | Path,
        *,
        entry: str = "fit",
        data_npz: Optional[str | Path] = None,
        target: str = "metal",
        precision: str = "f32",
    ) -> Callable[[str], bool]:
        """A validator: the program must parse (and, when `data_npz` is given, lower & emit) in `sel2metal`."""
        exe = str(sel2metal_bin)

        def check(source: str) -> bool:
            with tempfile.TemporaryDirectory() as td:
                sel_p = Path(td) / "cand.sel"
                sel_p.write_text(source + "\n", encoding="utf-8")
                if data_npz is None:
                    r = subprocess.run([exe, "parse", str(sel_p)], capture_output=True, text=True)
                    return r.returncode == 0
                out_p = Path(td) / "cand.out"
                r = subprocess.run(
                    [
                        exe,
                        "emit",
                        str(sel_p),
                        entry,
                        "-o",
                        str(out_p),
                        "--target",
                        target,
                        "--precision",
                        precision,
                        "--data",
                        str(data_npz),
                    ],
                    capture_output=True,
                    text=True,
                )
                return r.returncode == 0

        return check


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Ablate a sel program by energy.")
    ap.add_argument("file")
    ap.add_argument("--energy", type=float, default=None, help="0 to 1; omit to list sites")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--protect", nargs="*", default=())
    ap.add_argument("--kinds", nargs="*", default=DEFAULT_KINDS, choices=ALL_KINDS)
    ap.add_argument("--unicode", action="store_true")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args(argv)
    with open(a.file, encoding="utf-8") as fh:
        m = SelMutator(fh.read(), seed=a.seed, targets=a.targets, protect=a.protect, kinds=a.kinds)
    if a.energy is None:
        for s in m.sites:
            print(s)
        print(f"{len(m.sites)} sites; energy 1.0 spends {m.total_energy():g}")
        return 0
    mut = m.mutate(a.energy)
    text = mut.unicode if a.unicode else mut.source
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(mut)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
