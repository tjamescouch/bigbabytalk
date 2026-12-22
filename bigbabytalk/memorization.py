"""Anti-parrot memorization auditor (docs/PLAN.md: 'No parrots').

Reports:
  1. Exact longest run of consecutive characters each generated sample shares
     with the training corpus (works on strings AND multi-GB uint8 memmaps).
  2. Character k-gram novelty fraction (fraction of generated 16-grams absent
     from the training stream).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class ParrotReport:
    sample_index: int
    sample_length: int
    longest_shared_run: int
    matched_substring: str
    train_offset: int
    novel_16gram_fraction: float
    is_parrot: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _present_kgram_mask(
    samp_bytes: bytes,
    corpus_tokens: np.ndarray,
    k: int = 16,
    chunk_chars: int = 16_000_000,
) -> list[bool]:
    """Return boolean mask `present[i]` indicating whether `samp_bytes[i:i+k]` occurs in `corpus_tokens`."""
    m = len(samp_bytes)
    n = int(corpus_tokens.shape[0])
    if m < k or n < k:
        return []
    total = m - k + 1
    sample_grams = [samp_bytes[i : i + k] for i in range(total)]
    remaining = set(sample_grams)

    overlap = k - 1
    step = max(k, chunk_chars)
    pos = 0
    while pos + k <= n and remaining:
        end = min(n, pos + step + overlap)
        buf = np.asarray(corpus_tokens[pos:end], dtype=np.uint8).tobytes()
        found = {g for g in remaining if buf.find(g) != -1}
        if found:
            remaining -= found
        pos += step

    return [g not in remaining for g in sample_grams]


def longest_common_substring_tokens(
    sample_ids: np.ndarray,
    corpus_tokens: np.ndarray,
    chunk_chars: int = 16_000_000,
    *,
    present_16: list[bool] | None = None,
) -> tuple[int, int, int]:
    """Exact longest contiguous run shared between `sample_ids` (M,) and
    `corpus_tokens` (N,), even when `corpus_tokens` is a multi-GB uint8 memmap.

    Returns (best_length, sample_start_idx, corpus_offset).
    Uses exact 16-gram necessity pruning (`all(present_16[i : i + L - 15])`)
    plus binary search on match length L over overlapping corpus chunks so
    multi-GB corpora verify in a few seconds with zero approximation.
    """
    samp = np.asarray(sample_ids, dtype=np.uint8).ravel()
    m = int(samp.shape[0])
    n = int(corpus_tokens.shape[0])
    if m == 0 or n == 0:
        return 0, 0, -1

    samp_bytes = samp.tobytes()
    if present_16 is None and m >= 16 and n >= 16 and n >= 1_000_000:
        present_16 = _present_kgram_mask(samp_bytes, corpus_tokens, k=16, chunk_chars=chunk_chars)

    # Exact upper bound from 16-gram necessity: a match of length L >= 16 requires
    # L - 15 consecutive present 16-grams in `present_16`.
    hi_bound = min(m, n)
    valid_starts_16: list[int] | None = None
    max_run_16_at: list[int] | None = None
    if present_16 is not None and len(present_16) == max(0, m - 15):
        t16 = len(present_16)
        max_run_16_at = [0] * t16
        run = 0
        max_run = 0
        for idx in range(t16 - 1, -1, -1):
            run = (run + 1) if present_16[idx] else 0
            max_run_16_at[idx] = run
            if run > max_run:
                max_run = run
        if max_run == 0:
            hi_bound = min(hi_bound, 15)
        else:
            hi_bound = min(hi_bound, max_run + 15)
        valid_starts_16 = [idx for idx, ok in enumerate(present_16) if ok]

    def find_len(length: int) -> tuple[int, int] | None:
        if length == 0:
            return 0, 0
        if length > m or length > n:
            return None
        needles: dict[bytes, int] = {}
        if length >= 16 and max_run_16_at is not None and valid_starts_16 is not None:
            need_run = length - 15
            for i in valid_starts_16:
                if i <= m - length and max_run_16_at[i] >= need_run:
                    sub = samp_bytes[i : i + length]
                    if sub not in needles:
                        needles[sub] = i
        else:
            for i in range(m - length + 1):
                sub = samp_bytes[i : i + length]
                if sub not in needles:
                    needles[sub] = i
        if not needles:
            return None

        overlap = max(0, length - 1)
        step = max(length, chunk_chars)
        pos = 0
        while pos + length <= n:
            end = min(n, pos + step + overlap)
            buf = np.asarray(corpus_tokens[pos:end], dtype=np.uint8).tobytes()
            for sub, s_idx in needles.items():
                hit = buf.find(sub)
                if hit != -1:
                    return s_idx, pos + hit
            pos += step
        return None

    lo, hi = 0, hi_bound
    best_len, best_s, best_c = 0, 0, -1
    if valid_starts_16:
        # We already know at least one 16-gram occurs in `corpus_tokens`!
        lo = 16
    while lo <= hi:
        mid = (lo + hi) // 2
        res = find_len(mid)
        if res is not None:
            best_len = mid
            best_s, best_c = res
            lo = mid + 1
        else:
            hi = mid - 1
    return best_len, best_s, best_c


def novel_kgram_fraction(
    sample_ids: np.ndarray,
    corpus_tokens: np.ndarray,
    k: int = 16,
    chunk_chars: int = 16_000_000,
) -> float:
    """Fraction of k-character windows in `sample_ids` that NEVER appear in `corpus_tokens`."""
    samp = np.asarray(sample_ids, dtype=np.uint8).ravel()
    m = int(samp.shape[0])
    n = int(corpus_tokens.shape[0])
    if m < k or n < k:
        return 1.0
    present = _present_kgram_mask(samp.tobytes(), corpus_tokens, k=k, chunk_chars=chunk_chars)
    novel_count = sum(1 for ok in present if not ok)
    return float(novel_count) / float(len(present))


def audit_samples(
    samples: list[str],
    encode_fn,
    decode_fn,
    train_tokens: np.ndarray,
    parrot_threshold: int = 80,
) -> list[ParrotReport]:
    """Audit generated text samples against the training token stream.

    A sample sharing >= `parrot_threshold` verbatim consecutive characters
    with the training corpus is flagged `is_parrot=True`.
    """
    reports: list[ParrotReport] = []
    for idx, text in enumerate(samples):
        s_ids = np.asarray(encode_fn(text), dtype=np.uint8).ravel()
        sb = s_ids.tobytes()
        present_16 = (
            _present_kgram_mask(sb, train_tokens, k=16)
            if (len(sb) >= 16 and int(train_tokens.shape[0]) >= 16)
            else None
        )
        run_len, s_start, c_off = longest_common_substring_tokens(
            s_ids, train_tokens, present_16=present_16
        )
        matched = decode_fn(s_ids[s_start:s_start + run_len]) if run_len > 0 else ""
        if present_16 is not None and len(present_16) > 0:
            novel = sum(1 for ok in present_16 if not ok) / float(len(present_16))
        else:
            novel = novel_kgram_fraction(s_ids, train_tokens, k=16)
        reports.append(ParrotReport(
            sample_index=idx,
            sample_length=len(s_ids),
            longest_shared_run=run_len,
            matched_substring=matched,
            train_offset=c_off,
            novel_16gram_fraction=novel,
            is_parrot=bool(run_len >= parrot_threshold),
        ))
    return reports
