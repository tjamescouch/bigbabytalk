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


def longest_common_substring_tokens(
    sample_ids: np.ndarray,
    corpus_tokens: np.ndarray,
    chunk_chars: int = 8_000_000,
) -> tuple[int, int, int]:
    """Exact longest contiguous run shared between `sample_ids` (M,) and
    `corpus_tokens` (N,), even when `corpus_tokens` is a multi-GB uint8 memmap.

    Returns (best_length, sample_start_idx, corpus_offset).
    Uses binary search on match length L with packed 64-bit rolling / k-mer
    verification over overlapping corpus chunks so peak RAM is O(chunk_chars)
    and runtime on M ~ 300 chars is fast.
    """
    samp = np.asarray(sample_ids, dtype=np.uint8).ravel()
    m = int(samp.shape[0])
    n = int(corpus_tokens.shape[0])
    if m == 0 or n == 0:
        return 0, 0, -1

    samp_bytes = samp.tobytes()

    def find_len(length: int) -> tuple[int, int] | None:
        if length == 0:
            return 0, 0
        if length > m or length > n:
            return None
        # Collect unique byte substrings of size `length` -> earliest sample index
        needles: dict[bytes, int] = {}
        for i in range(m - length + 1):
            sub = samp_bytes[i:i + length]
            if sub not in needles:
                needles[sub] = i

        overlap = max(0, length - 1)
        step = max(length, chunk_chars)
        pos = 0
        while pos + length <= n:
            end = min(n, pos + step + overlap)
            buf = np.asarray(corpus_tokens[pos:end], dtype=np.uint8).tobytes()
            # Probe each distinct candidate substring using C-speed bytes.find
            for sub, s_idx in needles.items():
                hit = buf.find(sub)
                if hit != -1:
                    return s_idx, pos + hit
            pos += step
        return None

    lo, hi = 0, min(m, n)
    best_len, best_s, best_c = 0, 0, -1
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
    chunk_chars: int = 8_000_000,
) -> float:
    """Fraction of k-character windows in `sample_ids` that NEVER appear in `corpus_tokens`."""
    samp = np.asarray(sample_ids, dtype=np.uint8).ravel()
    m = int(samp.shape[0])
    n = int(corpus_tokens.shape[0])
    if m < k or n < k:
        return 1.0
    sb = samp.tobytes()
    total = m - k + 1
    sample_grams = [sb[i:i + k] for i in range(total)]
    remaining = set(sample_grams)

    overlap = k - 1
    step = max(k, chunk_chars)
    pos = 0
    while pos + k <= n and remaining:
        end = min(n, pos + step + overlap)
        buf = np.asarray(corpus_tokens[pos:end], dtype=np.uint8).tobytes()
        found = {g for g in remaining if buf.find(g) != -1}
        remaining -= found
        pos += step

    novel_count = sum(1 for g in sample_grams if g in remaining)
    return float(novel_count) / float(total)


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
        s_ids = np.asarray(encode_fn(text), dtype=np.uint8)
        run_len, s_start, c_off = longest_common_substring_tokens(s_ids, train_tokens)
        matched = decode_fn(s_ids[s_start:s_start + run_len]) if run_len > 0 else ""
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
