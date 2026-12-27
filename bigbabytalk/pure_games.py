from __future__ import annotations

import ast
from pathlib import Path
import re
import numpy as np


_ALLOWED_CODE_IDENTIFIERS = frozenset(
    {
        "__main__",
        "utf-8",
        "ignore",
        "n",
        "v",
        "a",
        "s",
        "r",
        "A",
        "B",
    }
)


def _has_two_consecutive_letters(text: str) -> bool:
    run = 0
    for ch in text:
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            run += 1
            if run >= 2:
                return True
        else:
            run = 0
    return False


def _is_plain_lower_word(text: str) -> bool:
    if not (3 <= len(text) <= 10):
        return False
    return all("a" <= ch <= "z" for ch in text)


def verify_zero_authored_words(source_path: Path | None = None) -> None:
    path = source_path or Path(__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if val in _ALLOWED_CODE_IDENTIFIERS or val.startswith("/"):
                continue
            if _has_two_consecutive_letters(val):
                violations.append((node.lineno, val))
    if violations:
        raise AssertionError(str(violations))


def _load_wordnet_symbols() -> tuple[
    tuple[str, ...],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
]:
    from nltk.corpus import wordnet as wn

    nouns: set[str] = set()
    synonyms: set[tuple[str, str]] = set()
    antonyms: set[tuple[str, str]] = set()
    hypernyms: set[tuple[str, str]] = set()
    glosses: list[tuple[str, str]] = []
    seen_gloss_words: set[str] = set()

    for syn in wn.all_synsets():
        lemmas = [l.name().lower() for l in syn.lemmas() if _is_plain_lower_word(l.name().lower())]
        if not lemmas:
            continue
        if syn.pos() == "n":
            nouns.update(lemmas)
            for hyp in syn.hypernyms():
                hlemmas = [l.name().lower() for l in hyp.lemmas() if _is_plain_lower_word(l.name().lower())]
                if hlemmas and lemmas[0] != hlemmas[0]:
                    hypernyms.add((lemmas[0], hlemmas[0]))
        if len(lemmas) >= 2 and lemmas[0] != lemmas[1]:
            synonyms.add((lemmas[0], lemmas[1]))
        for lem in syn.lemmas():
            w1 = lem.name().lower()
            if not _is_plain_lower_word(w1):
                continue
            for ant in lem.antonyms():
                w2 = ant.name().lower()
                if _is_plain_lower_word(w2) and w1 != w2:
                    antonyms.add((w1, w2))
        w0 = lemmas[0]
        if w0 not in seen_gloss_words:
            defn = syn.definition().strip()
            if defn and all(32 <= ord(c) < 127 for c in defn):
                seen_gloss_words.add(w0)
                glosses.append((w0, defn))

    return (
        tuple(sorted(nouns)),
        tuple(sorted(synonyms)),
        tuple(sorted(antonyms)),
        tuple(sorted(hypernyms)),
        tuple(sorted(glosses)),
    )


def sample_pure_matrix_episode(rng: np.random.Generator, actions: tuple[str, ...]) -> str:
    idx = rng.choice(len(actions), size=2, replace=False)
    a0, a1 = actions[int(idx[0])], actions[int(idx[1])]
    opts = (a0, a1)

    kind = int(rng.integers(0, 4))
    hi = int(rng.integers(6, 16))
    mid = int(rng.integers(2, 6))
    lo = int(rng.integers(-5, 1))

    if kind == 0:
        # Pure coordination
        mat = (((hi, hi), (lo, lo)), ((lo, lo), (mid, mid)))
    elif kind == 1:
        # Anti-coordination
        mat = (((lo, lo), (hi, hi)), ((mid, mid), (lo, lo)))
    elif kind == 2:
        # Stag hunt
        mat = (((hi, hi), (lo, mid)), ((mid, lo), (mid, mid)))
    else:
        # General normal-form matrix with strict column best responses
        u00 = (int(rng.integers(-4, 15)), int(rng.integers(5, 15)))
        u01 = (int(rng.integers(-4, 15)), int(rng.integers(-5, 4)))
        u10 = (int(rng.integers(-4, 15)), int(rng.integers(-5, 4)))
        u11 = (int(rng.integers(-4, 15)), int(rng.integers(5, 15)))
        if int(rng.integers(0, 2)) == 1:
            u00, u01 = u01, u00
        if int(rng.integers(0, 2)) == 1:
            u10, u11 = u11, u10
        mat = ((u00, u01), (u10, u11))

    lines: list[str] = []
    for i in (0, 1):
        for j in (0, 1):
            u1, u2 = mat[i][j]
            lines.append(f"({opts[i]}, {opts[j]}) -> {u1}, {u2}")

    p1_i = int(rng.integers(0, 2))
    p2_j = 0 if mat[p1_i][0][1] >= mat[p1_i][1][1] else 1
    r1, r2 = mat[p1_i][p2_j]
    lines.append(f"{opts[p1_i]} : {opts[p2_j]} -> {r1}, {r2}")
    return "\n".join(lines) + "\n\n"


def sample_pure_ultimatum_episode(rng: np.random.Generator, actions: tuple[str, ...]) -> str:
    idx = rng.choice(len(actions), size=2, replace=False)
    accept_sym, reject_sym = actions[int(idx[0])], actions[int(idx[1])]
    pot = int(rng.integers(6, 21))
    offer = int(rng.integers(0, pot + 1))
    keep = pot - offer
    lines = [
        f"{accept_sym} -> {keep}, {offer}",
        f"{reject_sym} -> 0, 0",
    ]
    choice = accept_sym if offer > 0 else reject_sym
    out1, out2 = (keep, offer) if offer > 0 else (0, 0)
    lines.append(f"{offer}/{pot} : {choice} -> {out1}, {out2}")
    return "\n".join(lines) + "\n\n"


def sample_pure_arithmetic_episode(rng: np.random.Generator) -> str:
    op = int(rng.integers(0, 3))
    if op == 0:
        x, y = int(rng.integers(0, 200)), int(rng.integers(0, 200))
        return f"{x} + {y} = {x + y}\n\n"
    if op == 1:
        x, y = int(rng.integers(0, 200)), int(rng.integers(0, 200))
        return f"{x} - {y} = {x - y}\n\n"
    x, y = int(rng.integers(2, 25)), int(rng.integers(2, 25))
    return f"{x} * {y} = {x * y}\n\n"


def sample_pure_lexical_episode(
    rng: np.random.Generator,
    synonyms: tuple[tuple[str, str], ...],
    antonyms: tuple[tuple[str, str], ...],
    hypernyms: tuple[tuple[str, str], ...],
    glosses: tuple[tuple[str, str], ...],
) -> str:
    k = int(rng.integers(0, 4))
    if k == 0 and synonyms:
        a, b = synonyms[int(rng.integers(0, len(synonyms)))]
        return f"{a} = {b}\n\n"
    if k == 1 and antonyms:
        a, b = antonyms[int(rng.integers(0, len(antonyms)))]
        return f"{a} != {b}\n\n"
    if k == 2 and hypernyms:
        a, b = hypernyms[int(rng.integers(0, len(hypernyms)))]
        return f"{a} < {b}\n\n"
    a, b = glosses[int(rng.integers(0, len(glosses)))]
    return f"{a} : {b}\n\n"


def generate_pure_procedural_episodes(count: int, seed: int = 0) -> list[str]:
    verify_zero_authored_words()
    nouns, synonyms, antonyms, hypernyms, glosses = _load_wordnet_symbols()
    actions = nouns if len(nouns) >= 16 else ("A", "B")
    rng = np.random.default_rng(seed)
    out: list[str] = []
    for _ in range(count):
        draw = float(rng.random())
        if draw < 0.45:
            out.append(sample_pure_matrix_episode(rng, actions))
        elif draw < 0.65:
            out.append(sample_pure_ultimatum_episode(rng, actions))
        elif draw < 0.80:
            out.append(sample_pure_arithmetic_episode(rng))
        else:
            out.append(sample_pure_lexical_episode(rng, synonyms, antonyms, hypernyms, glosses))
    return out


if __name__ == "__main__":
    verify_zero_authored_words()
    for sample in generate_pure_procedural_episodes(6, seed=42):
        print(sample, end="")
