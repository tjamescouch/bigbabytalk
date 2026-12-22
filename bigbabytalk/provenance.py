"""Exact training-corpus verbatim provenance & greedy LZ77 splice decomposition.

Given any generated passage `s` and normalized training corpus `T`, computes:
  1. For every start index `i`, the exact length `max_at[i]` of the longest
     prefix `s[i : i + l]` occurring verbatim anywhere in `T` (via a linear-
     monotonic two-pointer witness scan with zero suffix-array memory overhead).
  2. Per-character maximum covering verbatim span `cover[k] = max_{i <= k < i + max_at[i]} max_at[i]`,
     highlighting which characters sit inside `< 20`-char glue, `20..31`-char
     phrases, `32..47`-char clauses, or `>= 48`-char verbatim runs (`PLAN.md`'s
     anti-parrot threshold).
  3. Greedy left-to-right maximal verbatim factors (`s = f_1 | f_2 | ... | f_m`),
     where every boundary `|` marks an exact character position at which zero
     training stories continue the preceding factor.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProvenanceFactor:
    start: int
    end: int
    length: int
    count: int
    text: str


@dataclass(frozen=True)
class ProvenanceReport:
    text: str
    corpus_chars: int
    lcs_length: int
    lcs_text: str
    novel_16_ratio: float
    novel_32_ratio: float
    char_max_span: tuple[int, ...]
    factors: tuple[ProvenanceFactor, ...]

    def bucket_counts(self) -> dict[str, int]:
        lt20 = sum(1 for c in self.char_max_span if c < 20)
        b20_31 = sum(1 for c in self.char_max_span if 20 <= c < 32)
        b32_47 = sum(1 for c in self.char_max_span if 32 <= c < 48)
        ge48 = sum(1 for c in self.char_max_span if c >= 48)
        return {
            "lt20": lt20,
            "20_31": b20_31,
            "32_47": b32_47,
            "ge48": ge48,
        }


def flatten_training_whitespace(raw_corpus: str) -> str:
    """Collapse internal newlines/runs of whitespace to single spaces so multi-line
    stories match single-line SFT replies fairly without artificial line-break cuts.
    """
    return " ".join(raw_corpus.split())


def exact_max_matches(text: str, corpus: str) -> tuple[list[int], list[int]]:
    """Return `(max_at, witness_at)` where `max_at[i]` is the exact longest prefix
    of `text[i:]` appearing verbatim in `corpus`.

    Uses monotonicity of `end(i) = i + max_at[i]` (`end(i + 1) >= end(i)` because
    every suffix of a matched substring also occurs in `corpus`) so `end` advances
    at most `len(text)` times total.
    """
    n = len(text)
    cn = len(corpus)
    if n == 0 or cn == 0:
        return [0] * n, [-1] * n

    max_at = [0] * n
    wit_at = [-1] * n
    i = 0
    end = 0
    pos = 0
    pos_is_first = True

    while i < n:
        while end < n:
            cur_len = end - i
            if cur_len > 0 and (pos + cur_len < cn) and corpus[pos + cur_len] == text[end]:
                end += 1
                continue
            start_from = (pos + 1) if (cur_len > 0 and pos_is_first) else 0
            found = corpus.find(text[i : end + 1], start_from)
            if found != -1:
                pos = found
                pos_is_first = True
                end += 1
            else:
                break

        max_at[i] = end - i
        wit_at[i] = pos if end > i else -1
        i += 1
        if end < i:
            end = i
            pos = 0
            pos_is_first = True
        else:
            pos += 1
            pos_is_first = False

    return max_at, wit_at


def trace_text_provenance(
    text: str,
    corpus: str,
    *,
    count_occurrences: bool = True,
    count_cache: dict[str, int] | None = None,
) -> ProvenanceReport:
    """Decompose `text` against `corpus` into exact per-char max spans and greedy LZ77 factors."""
    n = len(text)
    if n == 0:
        return ProvenanceReport(
            text="",
            corpus_chars=len(corpus),
            lcs_length=0,
            lcs_text="",
            novel_16_ratio=1.0,
            novel_32_ratio=1.0,
            char_max_span=(),
            factors=(),
        )

    max_at, _ = exact_max_matches(text, corpus)
    lcs_len = max(max_at, default=0)
    lcs_idx = max_at.index(lcs_len) if lcs_len > 0 else 0
    lcs_str = text[lcs_idx : lcs_idx + lcs_len] if lcs_len > 0 else ""

    cover = [0] * n
    for i, ml in enumerate(max_at):
        stop = i + ml
        for k in range(i, stop):
            if ml > cover[k]:
                cover[k] = ml

    cache = count_cache if count_cache is not None else {}
    factors: list[ProvenanceFactor] = []
    p = 0
    while p < n:
        step = max(1, max_at[p])
        sub = text[p : p + step]
        if max_at[p] == 0:
            cnt = 0
        elif not count_occurrences:
            cnt = 1
        else:
            if sub not in cache:
                cache[sub] = corpus.count(sub)
            cnt = cache[sub]
        factors.append(
            ProvenanceFactor(
                start=p,
                end=p + step,
                length=max_at[p],
                count=cnt,
                text=sub,
            )
        )
        p += step

    if n >= 16:
        tot16 = n - 15
        nov16 = sum(1 for ml in max_at[:tot16] if ml < 16) / float(tot16)
    else:
        nov16 = 1.0 if (max_at[0] < n) else 0.0

    if n >= 32:
        tot32 = n - 31
        nov32 = sum(1 for ml in max_at[:tot32] if ml < 32) / float(tot32)
    else:
        nov32 = 1.0 if (max_at[0] < n) else 0.0

    return ProvenanceReport(
        text=text,
        corpus_chars=len(corpus),
        lcs_length=lcs_len,
        lcs_text=lcs_str,
        novel_16_ratio=nov16,
        novel_32_ratio=nov32,
        char_max_span=tuple(cover),
        factors=tuple(factors),
    )


def _escape_md_inline(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def format_provenance_markdown(
    report: ProvenanceReport,
    *,
    underline_min: int = 20,
    bold_min: int = 48,
    show_counts: bool = True,
) -> str:
    """Render greedy verbatim factors as GitHub-safe inline HTML/Markdown
    (no `style=...` attributes, which GitHub strips):
      - `>= bold_min` (`48` chars): `**<ins>span</ins>**<sub>len·Nx</sub>`
      - `underline_min .. bold_min-1` (`20..47` chars): `<ins>span</ins><sub>len·Nx</sub>`
      - `< underline_min`: plain escaped text + `<sub>len</sub>`
      - ` **∣** ` marks every splice boundary where zero training stories continue.
    """
    pieces: list[str] = []
    for f in report.factors:
        esc = _escape_md_inline(f.text)
        cnt_tag = f"·{f.count}×" if (show_counts and f.count > 0) else ""
        badge = f"<sub>{f.length}c{cnt_tag}</sub>"
        if f.length >= bold_min:
            pieces.append(f"**<ins>{esc}</ins>**{badge}")
        elif f.length >= underline_min:
            pieces.append(f"<ins>{esc}</ins>{badge}")
        else:
            pieces.append(f"{esc}{badge}")
    return " **∣** ".join(pieces)


def format_provenance_terminal(report: ProvenanceReport) -> str:
    """Format a compact multi-line terminal summary for `/trace` inside the chat REPL."""
    b = report.bucket_counts()
    n = max(1, len(report.text))
    segs = " | ".join(
        f"[{f.length}c,{f.count}x] {f.text!r}" if f.count > 0 else f"[0c] {f.text!r}"
        for f in report.factors
    )
    return (
        f"[trace] len={len(report.text)} chars | {len(report.factors)} greedy verbatim factors | "
        f"max verbatim LCS={report.lcs_length} chars ({report.lcs_text!r})\n"
        f"[trace] novel 16-grams={100.0 * report.novel_16_ratio:.1f}% | "
        f"novel 32-grams={100.0 * report.novel_32_ratio:.1f}% | "
        f"span coverage: <20c={100.0 * b['lt20'] / n:.0f}%, "
        f"20-31c={100.0 * b['20_31'] / n:.0f}%, "
        f"32-47c={100.0 * b['32_47'] / n:.0f}%, "
        f">=48c={100.0 * b['ge48'] / n:.0f}%\n"
        f"[trace] {segs}"
    )
