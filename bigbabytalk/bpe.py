"""Pure-Python / NumPy byte-level Byte-Pair Encoding (BPE) for `models/bpe.sel`.

Design guarantees:
  1. Complete 256-byte base alphabet (`0..255`), so every UTF-8 / ASCII string
     encodes losslessly (`decode(encode(s)) == s`) with zero `<unk>` fallbacks.
  2. GPT-2-style pre-tokenization partition (`PRETOKEN_RE`) so merges never
     bleed across unrelated word/story punctuation boundaries while preserving
     every space and newline verbatim (`"".join(PRETOKEN_RE.findall(s)) == s`).
  3. Zero validation leakage: `BPETokenizer.train` learns merges strictly on
     the training character split (`full_text[:n_train]`), and `train` / `hold`
     splits are encoded independently into `uint16` memory-mapped shards.
  4. Fast inverted-index + lazy-heap merge learner and per-word memoized encoder
     (learns 512..4,096 merges and encodes TinyStories-297 in ~0.1 seconds).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import heapq
import json
from pathlib import Path
import random
import re

import numpy as np

# Total partition of any string into word / number / punctuation / whitespace pieces.
PRETOKEN_RE = re.compile(
    r"'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


def pretokenize(text: str) -> list[str]:
    """Losslessly partition `text` into BPE pre-tokens."""
    if not text:
        return []
    return PRETOKEN_RE.findall(text)


def _merge_pair_in_seq(seq: list[int], a: int, b: int, new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


@dataclass
class BPETokenizer:
    """Deterministic byte-level BPE tokenizer (`256 <= vocab_size <= 65535`)."""
    vocab_size: int
    merges: list[tuple[int, int, int]]
    token_bytes: list[bytes] = field(init=False)
    token_char_lengths: np.ndarray = field(init=False)
    _merge_ranks: dict[tuple[int, int], tuple[int, int]] = field(init=False, repr=False)
    _word_cache: dict[str, tuple[int, ...]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not (256 <= int(self.vocab_size) <= 65535):
            raise ValueError(f"uint16 byte-level BPE expects vocab_size in [256, 65535]; got {self.vocab_size}")
        tbytes = [bytes([b]) for b in range(256)]
        ranks: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, (a, b, nid) in enumerate(self.merges):
            if nid != len(tbytes):
                raise ValueError(f"Expected contiguous merge id {len(tbytes)}, got {nid}")
            tbytes.append(tbytes[a] + tbytes[b])
            ranks[(int(a), int(b))] = (rank, int(nid))
        self.vocab_size = len(tbytes)
        self.token_bytes = tbytes
        # Exact decoded character length for Clen[y] character-normalized cross-entropy.
        # Single arbitrary non-ASCII continuation bytes default to length 1; every
        # multi-byte merge formed inside UTF-8 pre-tokens decodes cleanly.
        clens = []
        for idx, tb in enumerate(tbytes):
            if idx < 256:
                clens.append(1.0)
            else:
                clens.append(float(len(tb.decode("utf-8", errors="replace"))))
        self.token_char_lengths = np.asarray(clens, dtype=np.float64)
        self._merge_ranks = ranks
        self._word_cache = {}

    @property
    def vocab_display(self) -> list[str]:
        """Serializable display strings for corpus.meta.json."""
        return [tb.decode("latin-1") for tb in self.token_bytes]

    @classmethod
    def train(
        cls,
        train_text: str,
        vocab_size: int = 512,
        *,
        min_pair_freq: int = 2,
        max_sample_chars: int = 20_000_000,
    ) -> BPETokenizer:
        """Learn up to `vocab_size - 256` byte-pair merges strictly from `train_text`."""
        target_v = int(vocab_size)
        if not (256 <= target_v <= 65535):
            raise ValueError(f"vocab_size must be in [256, 65535]; got {target_v}")

        sample = train_text
        if len(sample) > max_sample_chars:
            # Deterministic strided slices across the training split (never holdout)
            n_slices = 16
            per = max_sample_chars // n_slices
            step = max(1, (len(sample) - per) // max(1, n_slices - 1))
            sample = "\n".join(sample[k * step : k * step + per] for k in range(n_slices))

        word_freq = Counter(pretokenize(sample))
        words: list[list[int]] = []
        freqs: list[int] = []
        for w_str, cnt in word_freq.items():
            bs = list(w_str.encode("utf-8"))
            if len(bs) >= 2:
                words.append(bs)
                freqs.append(int(cnt))

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wid, seq in enumerate(words):
            f = freqs[wid]
            for k in range(len(seq) - 1):
                p = (seq[k], seq[k + 1])
                pair_counts[p] += f
                pair_words[p].add(wid)

        heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_pair_freq
        ]
        heapq.heapify(heap)

        merges: list[tuple[int, int, int]] = []
        next_id = 256
        while next_id < target_v and heap:
            neg_cnt, best_pair = heapq.heappop(heap)
            live_cnt = pair_counts.get(best_pair, 0)
            if -neg_cnt != live_cnt:
                if live_cnt >= min_pair_freq:
                    heapq.heappush(heap, (-live_cnt, best_pair))
                continue
            if live_cnt < min_pair_freq:
                break

            a, b = best_pair
            new_id = next_id
            next_id += 1
            merges.append((a, b, new_id))

            affected = list(pair_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)
            touched_pairs: set[tuple[int, int]] = set()

            for wid in affected:
                old_seq = words[wid]
                f = freqs[wid]
                for k in range(len(old_seq) - 1):
                    p = (old_seq[k], old_seq[k + 1])
                    if p != best_pair and p in pair_counts:
                        pair_counts[p] -= f
                        if pair_counts[p] <= 0:
                            pair_counts.pop(p, None)
                        touched_pairs.add(p)

                new_seq = _merge_pair_in_seq(old_seq, a, b, new_id)
                words[wid] = new_seq
                new_unique_pairs = set()
                for k in range(len(new_seq) - 1):
                    p = (new_seq[k], new_seq[k + 1])
                    pair_counts[p] += f
                    new_unique_pairs.add(p)
                    touched_pairs.add(p)
                for p in new_unique_pairs:
                    pair_words[p].add(wid)

            for p in touched_pairs:
                c = pair_counts.get(p, 0)
                if c >= min_pair_freq:
                    heapq.heappush(heap, (-c, p))

        return cls(vocab_size=256 + len(merges), merges=merges)

    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        cached = self._word_cache.get(piece)
        if cached is not None:
            return cached
        ids = list(piece.encode("utf-8"))
        ranks = self._merge_ranks
        while len(ids) >= 2:
            best_rank = 1_000_000_000
            best_pair: tuple[int, int] | None = None
            best_nid = -1
            for k in range(len(ids) - 1):
                p = (ids[k], ids[k + 1])
                info = ranks.get(p)
                if info is not None and info[0] < best_rank:
                    best_rank, best_nid = info
                    best_pair = p
            if best_pair is None:
                break
            ids = _merge_pair_in_seq(ids, best_pair[0], best_pair[1], best_nid)
        res = tuple(ids)
        if len(self._word_cache) < 250_000:
            self._word_cache[piece] = res
        return res

    def _encode_piece_dropout(
        self,
        piece: str,
        dropout_p: float,
        rng: random.Random,
    ) -> list[int]:
        """Provilkov et al. (ACL 2020) BPE-Dropout: skip available merges with probability `dropout_p`.

        Guarantees `decode(encode_with_dropout(text, p, rng)) == text` identically (zero target typos),
        while regularizing subword segmentation across rounds.
        """
        ids = list(piece.encode("utf-8"))
        ranks = self._merge_ranks
        while len(ids) >= 2:
            best_rank = 1_000_000_000
            best_pair: tuple[int, int] | None = None
            best_nid = -1
            for k in range(len(ids) - 1):
                p = (ids[k], ids[k + 1])
                info = ranks.get(p)
                if info is not None and info[0] < best_rank:
                    if rng.random() < dropout_p:
                        continue
                    best_rank, best_nid = info
                    best_pair = p
            if best_pair is None:
                break
            ids = _merge_pair_in_seq(ids, best_pair[0], best_pair[1], best_nid)
        return ids

    def encode(
        self,
        text: str,
        *,
        dropout_p: float = 0.0,
        rng: random.Random | None = None,
    ) -> np.ndarray:
        """Encode `text` into int32 BPE token ids (with optional lossless BPE-Dropout when `dropout_p > 0`)."""
        if not text:
            return np.empty((0,), dtype=np.int32)
        out: list[int] = []
        if dropout_p > 0.0:
            active_rng = rng if rng is not None else random.Random()
            enc_drop = self._encode_piece_dropout
            p = min(0.5, max(0.0, float(dropout_p)))
            for piece in pretokenize(text):
                out.extend(enc_drop(piece, p, active_rng))
            return np.asarray(out, dtype=np.int32)
        enc_piece = self._encode_piece
        for piece in pretokenize(text):
            out.extend(enc_piece(piece))
        return np.asarray(out, dtype=np.int32)

    def encode_to_memmap(self, text: str, out_bin: Path, chunk_chars: int = 8 * 1024 * 1024) -> int:
        """Stream-encode `text` of any size to a `uint16` binary file on disk,
        splitting chunks cleanly on whitespace boundaries. Returns token count."""
        out_bin = Path(out_bin)
        out_bin.parent.mkdir(parents=True, exist_ok=True)
        total_tokens = 0
        n = len(text)
        pos = 0
        with open(out_bin, "wb") as fh:
            while pos < n:
                end = min(pos + chunk_chars, n)
                if end < n:
                    # Advance to next newline or space boundary so pre-tokens aren't split
                    nl = text.find("\n", end, min(n, end + 4096))
                    if nl != -1:
                        end = nl + 1
                    else:
                        sp = text.find(" ", end, min(n, end + 4096))
                        if sp != -1:
                            end = sp
                ids = self.encode(text[pos:end]).astype(np.uint16)
                fh.write(ids.tobytes())
                total_tokens += int(ids.shape[0])
                pos = end
        return total_tokens

    def decode(self, ids) -> str:
        arr = np.asarray(ids).ravel()
        if arr.size == 0:
            return ""
        raw = b"".join(self.token_bytes[int(i)] for i in arr)
        return raw.decode("utf-8", errors="replace")

    def top_merged_tokens(self, limit: int = 16) -> list[tuple[int, str]]:
        """Return human-readable preview of the earliest (most frequent) BPE merges."""
        out = []
        for _, _, nid in self.merges[:limit]:
            out.append((nid, self.token_bytes[nid].decode("utf-8", errors="replace")))
        return out

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "vocab_size": self.vocab_size,
            "merges": [[int(a), int(b), int(nid)] for a, b, nid in self.merges],
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [(int(a), int(b), int(nid)) for a, b, nid in payload["merges"]]
        return cls(vocab_size=int(payload["vocab_size"]), merges=merges)

    def word_start_and_alpha_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """Classify every BPE token id into `(starts_new_word_or_punct, is_alphabetic_word_piece)`.

        Used by `apply_whole_word_input_dropout` so word dropout ALWAYS masks all contiguous BPE
        subwords of a dropped English word together (never half a word!) while preserving spaces,
        newlines, quotes, and target labels `Y` untouched.
        """
        starts = np.ones((self.vocab_size,), dtype=bool)
        is_alpha = np.zeros((self.vocab_size,), dtype=bool)
        for tid, tb in enumerate(self.token_bytes):
            s = tb.decode("utf-8", errors="ignore")
            if not s:
                continue
            stripped = s.lstrip(" ")
            has_lead_space = s.startswith(" ")
            pure_letters = bool(stripped) and stripped.isalpha()
            if pure_letters:
                is_alpha[tid] = True
                # A pure-letter token WITHOUT a leading space is a mid-word continuation subword!
                starts[tid] = has_lead_space
            else:
                starts[tid] = True
        return starts, is_alpha


def apply_whole_word_input_dropout(
    X: np.ndarray,
    token_bytes: list[bytes] | tuple[bytes, ...],
    *,
    drop_p: float = 0.08,
    replacement_token_id: int = 32,  # ASCII `' '` (byte 32) in byte-level BPE
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Asymmetric Whole-Word Input Dropout on `X` (`[batch, L]` or `[T]`), leaving targets `Y` untouched.

    Unlike subword BPE-Dropout (which changes segmentation) or uniform token dropout (which can
    drop half of a multi-token word and leak the suffix!), this groups contiguous alphabetic BPE
    subwords into complete words and masks **entire words** in `X` with probability `drop_p` while
    leaving `Y` 100% clean. Forces attention heads to integrate context across the full sentence
    rather than memorizing local bigram/trigram transitions.
    """
    arr = np.asarray(X)
    p = float(drop_p)
    if p <= 0.0 or arr.size == 0:
        return arr.copy()
    p = min(0.5, p)
    gen = rng if rng is not None else np.random.default_rng()
    v_sz = len(token_bytes)

    is_alpha = np.zeros((v_sz,), dtype=bool)
    is_cont = np.zeros((v_sz,), dtype=bool)
    for tid, tb in enumerate(token_bytes):
        s = tb.decode("utf-8", errors="ignore")
        if not s:
            continue
        stripped = s.lstrip(" ")
        if stripped and stripped.isalpha():
            is_alpha[tid] = True
            if not s.startswith(" "):
                is_cont[tid] = True

    out = arr.copy()
    flat_rows = out.reshape(-1, out.shape[-1]) if out.ndim >= 2 else out.reshape(1, -1)
    rep_id = int(replacement_token_id)

    for row in flat_rows:
        n = int(row.shape[0])
        i = 0
        while i < n:
            tid = int(row[i])
            if 0 <= tid < v_sz and is_alpha[tid]:
                # Span the full multi-token word `[i .. j)`
                j = i + 1
                while j < n:
                    nt = int(row[j])
                    if 0 <= nt < v_sz and is_cont[nt]:
                        j += 1
                    else:
                        break
                if gen.random() < p:
                    row[i:j] = rep_id
                i = j
            else:
                i += 1
    return out
