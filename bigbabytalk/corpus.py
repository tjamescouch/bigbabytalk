"""Corpus pipeline for bigbabytalk (`models/char.sel` and `models/bpe.sel`):
  1. ASCII / typographic folding identical to sel's stories/reference.py.
  2. Exact story-level deduplication against babytalk's 297 validation stories
     (via frozen SHA-256 story hashes so zero leakage occurs).
  3. >2^31-safe memory-mapped binary shards:
     - `char` variant: `train.u8.bin` & `hold.u8.bin` (`uint8`, V <= 255).
     - `bpe` variant: `train.u16.bin` & `hold.u16.bin` (`uint16`, 256 <= V <= 65535)
       with BPE merges learned strictly on `train_text` (never `hold_text`), plus
       companion `train.chars.u8.bin` & `hold.chars.u8.bin` so 1..4-gram character
       yardsticks and 48-character anti-parrot LCS audits apply identically across
       the entire `models/` family.
  4. 64-bit random training minibatch gather and strided L/2 evaluation windows.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .bpe import BPETokenizer

FOLD = {
    "“": '"', "”": '"', "\x93": '"', "\x94": '"',
    "‘": "'", "’": "'", "\x92": "'", "`": "'",
    "–": "-", "—": "-", "…": "...",
    "é": "e", "ñ": "n",
}

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HASH_FILE = PACKAGE_ROOT / "data" / "babytalk_297_sha256.txt"
_SIBLING_BABYTALK = PACKAGE_ROOT.parent / "babytalk" / "corpus.txt"
PARENT_BABYTALK_CORPUS = _SIBLING_BABYTALK if _SIBLING_BABYTALK.exists() else (PACKAGE_ROOT.parent / "corpus.txt")


def normalize_text(raw: str) -> str:
    """Fold typographic punctuation and normalize <|endoftext|> story separators."""
    for a, b in FOLD.items():
        raw = raw.replace(a, b)
    if "<|endoftext|>" in raw:
        parts = [s.strip() for s in raw.split("<|endoftext|>") if s.strip()]
        return "\n\n".join(parts)
    return raw.replace("\r\n", "\n")


def split_stories(normalized_text: str) -> list[str]:
    """Split normalized TinyStories text into individual trimmed stories."""
    return [s.strip() for s in re.split(r"\n\s*\n", normalized_text) if s.strip()]


def story_sha256(story: str) -> str:
    """Canonical whitespace-collapsed SHA-256 of a story so minor spacing
    differences cannot smuggle a validation story past deduplication."""
    canonical = " ".join(story.strip().split())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def freeze_babytalk_exclusions(
    babytalk_corpus: Path = PARENT_BABYTALK_CORPUS,
    out_hash_file: Path = DEFAULT_HASH_FILE,
) -> set[str]:
    """Hash all stories in babytalk/corpus.txt and save to data/babytalk_297_sha256.txt."""
    raw = babytalk_corpus.read_text(encoding="utf-8")
    stories = split_stories(normalize_text(raw))
    hashes = sorted({story_sha256(s) for s in stories})
    out_hash_file.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Frozen SHA-256 hashes of babytalk's {len(stories)} validation stories "
        f"({len(hashes)} unique).\n"
        "# Excluded from bigbabytalk evaluation/training splits per docs/PLAN.md.\n"
    )
    out_hash_file.write_text(header + "\n".join(hashes) + "\n", encoding="utf-8")
    return set(hashes)


def load_excluded_hashes(
    hash_file: Path = DEFAULT_HASH_FILE,
    fallback_corpus: Path | None = PARENT_BABYTALK_CORPUS,
) -> set[str]:
    """Load frozen babytalk story hashes, generating them automatically if needed."""
    if hash_file.exists():
        return {
            line.strip()
            for line in hash_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    if fallback_corpus is not None and fallback_corpus.exists():
        return freeze_babytalk_exclusions(fallback_corpus, hash_file)
    return set()


def filter_excluded_stories(raw_text: str, excluded_hashes: set[str]) -> tuple[str, int, int]:
    """Normalize text and drop any story whose canonical hash is in excluded_hashes."""
    stories = split_stories(normalize_text(raw_text))
    if not excluded_hashes:
        return "\n\n".join(stories), len(stories), 0
    kept: list[str] = []
    dropped = 0
    for s in stories:
        if story_sha256(s) in excluded_hashes:
            dropped += 1
        else:
            kept.append(s)
    return "\n\n".join(kept), len(kept), dropped


def _make_char_encoder(char_vocab: list[str]):
    """Return a fast C-level UTF-8 -> uint8-index bytes encoder covering all Unicode codepoints."""
    if len(char_vocab) > 255:
        raise ValueError(f"uint8 character alphabet expects <= 255 distinct chars; got {len(char_vocab)}")
    trans = {ord(ch): chr(idx_i) for idx_i, ch in enumerate(char_vocab)}

    def encode_bytes(s: str) -> bytes:
        return s.translate(trans).encode("latin-1")

    return encode_bytes


def _write_char_memmap(text: str, encode_bytes_fn, out_bin: Path, chunk_sz: int = 16 * 1024 * 1024) -> None:
    n = len(text)
    mm = np.memmap(out_bin, dtype=np.uint8, mode="w+", shape=(n,))
    pos = 0
    while pos < n:
        end = min(pos + chunk_sz, n)
        mm[pos:end] = np.frombuffer(encode_bytes_fn(text[pos:end]), dtype=np.uint8)
        pos = end
    mm.flush()
    del mm


@dataclass
class ShardedCorpus:
    """Memory-mapped token stream (`uint8` for `char`, `uint16` for `bpe`)."""
    train_bin: Path
    hold_bin: Path
    vocab: list[str]
    train_chars: int
    hold_chars: int
    dropped_stories: int
    kept_stories: int
    sha256_hold: str
    tokenizer: str = "char"          # "char" | "bpe"
    token_dtype: str = "uint8"       # "uint8" | "uint16"
    train_tokens: int = 0
    hold_tokens: int = 0
    token_char_lengths: np.ndarray | None = None
    bpe: BPETokenizer | None = None
    char_vocab: list[str] | None = None
    train_char_bin: Path | None = None
    hold_char_bin: Path | None = None

    def __post_init__(self) -> None:
        if self.train_tokens <= 0:
            self.train_tokens = int(self.train_chars)
        if self.hold_tokens <= 0:
            self.hold_tokens = int(self.hold_chars)
        if self.token_char_lengths is None:
            if self.bpe is not None:
                self.token_char_lengths = self.bpe.token_char_lengths
            else:
                self.token_char_lengths = np.ones((len(self.vocab),), dtype=np.float64)
        if self.char_vocab is None and self.tokenizer == "char":
            self.char_vocab = list(self.vocab)
        if self.train_char_bin is None and self.tokenizer == "char":
            self.train_char_bin = self.train_bin
        if self.hold_char_bin is None and self.tokenizer == "char":
            self.hold_char_bin = self.hold_bin

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def char_vocab_size(self) -> int:
        return len(self.char_vocab) if self.char_vocab is not None else len(self.vocab)

    @property
    def chars_per_token(self) -> float:
        return float(self.train_chars) / max(1.0, float(self.train_tokens))

    @property
    def clen_vector(self) -> np.ndarray:
        assert self.token_char_lengths is not None
        return self.token_char_lengths

    @property
    def index(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.vocab)}

    @property
    def char_index(self) -> dict[str, int]:
        cv = self.char_vocab if self.char_vocab is not None else self.vocab
        return {c: i for i, c in enumerate(cv)}

    def _np_dtype(self):
        return np.uint16 if self.token_dtype == "uint16" else np.uint8

    def open_train(self) -> np.memmap:
        return np.memmap(self.train_bin, dtype=self._np_dtype(), mode="r", shape=(self.train_tokens,))

    def open_hold(self) -> np.memmap:
        return np.memmap(self.hold_bin, dtype=self._np_dtype(), mode="r", shape=(self.hold_tokens,))

    def open_train_chars(self) -> np.memmap:
        p = self.train_char_bin or self.train_bin
        return np.memmap(p, dtype=np.uint8, mode="r", shape=(self.train_chars,))

    def open_hold_chars(self) -> np.memmap:
        p = self.hold_char_bin or self.hold_bin
        return np.memmap(p, dtype=np.uint8, mode="r", shape=(self.hold_chars,))

    def encode(
        self,
        text: str,
        *,
        fallback: str | None = None,
        bpe_dropout: float = 0.0,
        rng=None,
    ) -> np.ndarray:
        norm = normalize_text(text)
        if self.tokenizer == "bpe":
            if self.bpe is None:
                raise ValueError("BPE ShardedCorpus is missing loaded BPETokenizer")
            return self.bpe.encode(norm, dropout_p=float(bpe_dropout), rng=rng)
        idx = self.index
        if fallback is not None:
            fb_id = idx.get(fallback, 0)
            return np.array([idx.get(c, fb_id) for c in norm], dtype=np.int32)
        missing = [c for c in norm if c not in idx]
        if missing:
            raise ValueError(f"Characters outside vocabulary ({self.vocab_size}): {sorted(set(missing))[:5]}")
        return np.array([idx[c] for c in norm], dtype=np.int32)

    def decode(self, ids) -> str:
        if self.tokenizer == "bpe":
            if self.bpe is None:
                raise ValueError("BPE ShardedCorpus is missing loaded BPETokenizer")
            return self.bpe.decode(ids)
        return "".join(self.vocab[int(i)] for i in np.asarray(ids).ravel())

    def encode_chars(self, text: str, *, fallback: str | None = " ") -> np.ndarray:
        """Encode `text` into the corpus's character vocabulary (for character LCS audits)."""
        idx = self.char_index
        norm = normalize_text(text)
        if fallback is not None:
            fb_id = idx.get(fallback, 0)
            return np.array([idx.get(c, fb_id) for c in norm], dtype=np.int32)
        return np.array([idx[c] for c in norm], dtype=np.int32)

    def decode_chars(self, ids) -> str:
        cv = self.char_vocab if self.char_vocab is not None else self.vocab
        return "".join(cv[int(i)] for i in np.asarray(ids).ravel())


def _iter_stories_streaming(
    paths: list[Path],
    excluded_hashes: set[str],
    *,
    chunk_bytes: int = 8 * 1024 * 1024,
):
    """Stream normalized stories across `paths` in O(1) RAM, yielding `None` for dropped leaks."""
    for src_path in paths:
        carry = ""
        saw_eot = False
        with open(src_path, "rb") as fh:
            while True:
                raw_b = fh.read(chunk_bytes)
                if not raw_b:
                    break
                txt = carry + raw_b.decode("utf-8", errors="replace").replace("\r\n", "\n")
                for a, b in FOLD.items():
                    if a in txt:
                        txt = txt.replace(a, b)
                if "<|endoftext|>" in txt:
                    saw_eot = True
                    parts = txt.split("<|endoftext|>")
                elif not saw_eot:
                    parts = re.split(r"\n\s*\n", txt)
                else:
                    carry = txt
                    continue
                carry = parts[-1]
                for piece in parts[:-1]:
                    st = piece.strip()
                    if not st:
                        continue
                    if excluded_hashes and story_sha256(st) in excluded_hashes:
                        yield None
                    else:
                        yield st
        if carry.strip():
            st = carry.strip()
            if excluded_hashes and story_sha256(st) in excluded_hashes:
                yield None
            else:
                yield st


def _prepare_sharded_corpus_streaming(
    paths: list[Path],
    out_dir: Path,
    hold_chars: int,
    excluded_hashes: set[str],
    *,
    tok_mode: str,
    bpe_vocab_size: int,
) -> ShardedCorpus:
    """Two-pass constant-RAM sharder for multi-GB corpora (e.g. 2.23 GB TinyStories)."""
    from collections import deque

    total_bytes = sum(p.stat().st_size for p in paths)
    bpe_char_cap = 12_000_000
    sample_every = max(1, int(total_bytes // max(1, bpe_char_cap)))

    tail_stories: deque[str] = deque()
    tail_chars = 0
    bpe_sample_stories: list[str] = []
    bpe_sample_chars = 0
    char_set: set[str] = {"\n"}
    kept_count = 0
    dropped_count = 0
    total_chars = 0

    for item in _iter_stories_streaming(paths, excluded_hashes):
        if item is None:
            dropped_count += 1
            continue
        char_set.update(item)
        total_chars += len(item) + (2 if kept_count > 0 else 0)
        kept_count += 1
        tail_stories.append(item)
        tail_chars += len(item) + (2 if len(tail_stories) > 1 else 0)
        while len(tail_stories) > 1 and (tail_chars - len(tail_stories[0]) - 2) >= hold_chars:
            evicted = tail_stories.popleft()
            tail_chars -= len(evicted) + 2
            if tok_mode == "bpe" and bpe_sample_chars < bpe_char_cap and (kept_count % sample_every == 0):
                bpe_sample_stories.append(evicted)
                bpe_sample_chars += len(evicted) + 2

    if total_chars <= hold_chars + 128:
        raise ValueError(f"Streaming corpus too small ({total_chars} chars) for hold_chars={hold_chars}")

    char_vocab = sorted(char_set)
    _encode_chars_bytes = _make_char_encoder(char_vocab)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tail_joined = "\n\n".join(tail_stories)
    extra_train_prefix = ""
    if len(tail_joined) > hold_chars:
        cut = len(tail_joined) - hold_chars
        extra_train_prefix = tail_joined[:cut]
        hold_text = tail_joined[cut:]
    else:
        hold_text = tail_joined
    eff_hold_chars = len(hold_text)
    n_train_stories_full = kept_count - len(tail_stories)

    bpe: BPETokenizer | None = None
    if tok_mode == "bpe":
        if not bpe_sample_stories and extra_train_prefix:
            bpe_sample_txt = extra_train_prefix
        else:
            bpe_sample_txt = "\n\n".join(bpe_sample_stories)
        bpe = BPETokenizer.train(bpe_sample_txt, vocab_size=int(bpe_vocab_size), max_sample_chars=bpe_char_cap)
        bpe.save(out_dir / "bpe.json")

    if tok_mode == "char":
        train_bin = out_dir / "train.u8.bin"
        hold_bin = out_dir / "hold.u8.bin"
        n_train_chars = 0
        seen = 0
        batch: list[str] = []
        with open(train_bin, "wb") as f_tr:
            for item in _iter_stories_streaming(paths, excluded_hashes):
                if item is None:
                    continue
                if seen >= n_train_stories_full:
                    break
                seen += 1
                batch.append(item)
                if len(batch) >= 2500:
                    chunk_s = "\n\n".join(batch) + "\n\n"
                    f_tr.write(_encode_chars_bytes(chunk_s))
                    n_train_chars += len(chunk_s)
                    batch.clear()
            if batch:
                sep = "\n\n" if extra_train_prefix else ""
                chunk_s = "\n\n".join(batch) + sep
                f_tr.write(_encode_chars_bytes(chunk_s))
                n_train_chars += len(chunk_s)
                batch.clear()
            elif n_train_stories_full > 0 and extra_train_prefix:
                f_tr.write(_encode_chars_bytes("\n\n"))
                n_train_chars += 2
            if extra_train_prefix:
                f_tr.write(_encode_chars_bytes(extra_train_prefix))
                n_train_chars += len(extra_train_prefix)

        _write_char_memmap(hold_text, _encode_chars_bytes, hold_bin)
        sha_hold = hashlib.sha256(hold_bin.read_bytes()).hexdigest()
        meta = {
            "tokenizer": "char",
            "token_dtype": "uint8",
            "vocab": char_vocab,
            "train_chars": n_train_chars,
            "hold_chars": eff_hold_chars,
            "train_tokens": n_train_chars,
            "hold_tokens": eff_hold_chars,
            "kept_stories": kept_count,
            "dropped_stories": dropped_count,
            "sha256_hold": sha_hold,
        }
        (out_dir / "corpus.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ShardedCorpus(
            train_bin=train_bin,
            hold_bin=hold_bin,
            vocab=char_vocab,
            train_chars=n_train_chars,
            hold_chars=eff_hold_chars,
            dropped_stories=dropped_count,
            kept_stories=kept_count,
            sha256_hold=sha_hold,
            tokenizer="char",
            token_dtype="uint8",
            train_tokens=n_train_chars,
            hold_tokens=eff_hold_chars,
        )

    assert bpe is not None
    train_bin = out_dir / "train.u16.bin"
    hold_bin = out_dir / "hold.u16.bin"
    train_char_bin = out_dir / "train.chars.u8.bin"
    hold_char_bin = out_dir / "hold.chars.u8.bin"
    n_train_chars = 0
    n_train_toks = 0
    seen = 0
    batch = []
    with open(train_bin, "wb") as f_tok, open(train_char_bin, "wb") as f_ch:
        for item in _iter_stories_streaming(paths, excluded_hashes):
            if item is None:
                continue
            if seen >= n_train_stories_full:
                break
            seen += 1
            batch.append(item)
            if len(batch) >= 2500:
                chunk_s = "\n\n".join(batch) + "\n\n"
                f_ch.write(_encode_chars_bytes(chunk_s))
                t_ids = bpe.encode(chunk_s).astype(np.uint16)
                f_tok.write(t_ids.tobytes())
                n_train_chars += len(chunk_s)
                n_train_toks += int(t_ids.shape[0])
                batch.clear()
        if batch:
            sep = "\n\n" if extra_train_prefix else ""
            chunk_s = "\n\n".join(batch) + sep
            f_ch.write(_encode_chars_bytes(chunk_s))
            t_ids = bpe.encode(chunk_s).astype(np.uint16)
            f_tok.write(t_ids.tobytes())
            n_train_chars += len(chunk_s)
            n_train_toks += int(t_ids.shape[0])
            batch.clear()
        elif n_train_stories_full > 0 and extra_train_prefix:
            f_ch.write(_encode_chars_bytes("\n\n"))
            t_ids = bpe.encode("\n\n").astype(np.uint16)
            f_tok.write(t_ids.tobytes())
            n_train_chars += 2
            n_train_toks += int(t_ids.shape[0])
        if extra_train_prefix:
            f_ch.write(_encode_chars_bytes(extra_train_prefix))
            t_ids = bpe.encode(extra_train_prefix).astype(np.uint16)
            f_tok.write(t_ids.tobytes())
            n_train_chars += len(extra_train_prefix)
            n_train_toks += int(t_ids.shape[0])

    n_hold_toks = bpe.encode_to_memmap(hold_text, hold_bin)
    _write_char_memmap(hold_text, _encode_chars_bytes, hold_char_bin)
    sha_hold = hashlib.sha256(hold_bin.read_bytes()).hexdigest()
    meta = {
        "tokenizer": "bpe",
        "token_dtype": "uint16",
        "vocab_size": bpe.vocab_size,
        "vocab": bpe.vocab_display,
        "char_vocab": char_vocab,
        "token_char_lengths": bpe.token_char_lengths.tolist(),
        "train_chars": n_train_chars,
        "hold_chars": eff_hold_chars,
        "train_tokens": n_train_toks,
        "hold_tokens": n_hold_toks,
        "chars_per_token": float(n_train_chars) / max(1.0, float(n_train_toks)),
        "kept_stories": kept_count,
        "dropped_stories": dropped_count,
        "sha256_hold": sha_hold,
    }
    (out_dir / "corpus.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ShardedCorpus(
        train_bin=train_bin,
        hold_bin=hold_bin,
        vocab=bpe.vocab_display,
        train_chars=n_train_chars,
        hold_chars=eff_hold_chars,
        dropped_stories=dropped_count,
        kept_stories=kept_count,
        sha256_hold=sha_hold,
        tokenizer="bpe",
        token_dtype="uint16",
        train_tokens=n_train_toks,
        hold_tokens=n_hold_toks,
        token_char_lengths=bpe.token_char_lengths,
        bpe=bpe,
        char_vocab=char_vocab,
        train_char_bin=train_char_bin,
        hold_char_bin=hold_char_bin,
    )


def prepare_sharded_corpus(
    source_paths: list[Path] | Path,
    out_dir: Path,
    hold_chars: int = 524_288,
    excluded_hashes: set[str] | None = None,
    *,
    tokenizer: str = "char",
    bpe_vocab_size: int = 512,
) -> ShardedCorpus:
    """Build memory-mapped train & held-out shards (`char` uint8 or `bpe` uint16).
    Drops babytalk's 297 stories first so held-out comparisons never leak.
    """
    tok_mode = tokenizer.strip().lower()
    if tok_mode not in ("char", "bpe"):
        raise ValueError(f"tokenizer must be 'char' or 'bpe', got {tokenizer!r}")

    paths = [Path(source_paths)] if isinstance(source_paths, (str, Path)) else [Path(p) for p in source_paths]
    if excluded_hashes is None:
        excluded_hashes = load_excluded_hashes()

    total_bytes = sum(p.stat().st_size for p in paths)
    if total_bytes > 64_000_000:
        return _prepare_sharded_corpus_streaming(
            paths,
            Path(out_dir),
            int(hold_chars),
            excluded_hashes,
            tok_mode=tok_mode,
            bpe_vocab_size=int(bpe_vocab_size),
        )

    kept_all: list[str] = []
    kept_count = 0
    dropped_count = 0
    for p in paths:
        clean, k_cnt, d_cnt = filter_excluded_stories(p.read_text(encoding="utf-8"), excluded_hashes)
        if clean:
            kept_all.append(clean)
        kept_count += k_cnt
        dropped_count += d_cnt

    full_text = "\n\n".join(kept_all)
    if len(full_text) <= hold_chars + 128:
        hold_chars = max(64, len(full_text) // 10)

    char_vocab = sorted(set(full_text))
    encode_chars_fn = _make_char_encoder(char_vocab)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_total = len(full_text)
    n_train = n_total - hold_chars
    train_text = full_text[:n_train]
    hold_text = full_text[n_train:]

    if tok_mode == "char":
        train_bin = out_dir / "train.u8.bin"
        hold_bin = out_dir / "hold.u8.bin"
        _write_char_memmap(train_text, encode_chars_fn, train_bin)
        _write_char_memmap(hold_text, encode_chars_fn, hold_bin)
        hold_bytes = hold_bin.read_bytes()
        sha_hold = hashlib.sha256(hold_bytes).hexdigest()
        meta = {
            "tokenizer": "char",
            "token_dtype": "uint8",
            "vocab": char_vocab,
            "train_chars": n_train,
            "hold_chars": hold_chars,
            "train_tokens": n_train,
            "hold_tokens": hold_chars,
            "kept_stories": kept_count,
            "dropped_stories": dropped_count,
            "sha256_hold": sha_hold,
        }
        (out_dir / "corpus.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ShardedCorpus(
            train_bin=train_bin,
            hold_bin=hold_bin,
            vocab=char_vocab,
            train_chars=n_train,
            hold_chars=hold_chars,
            dropped_stories=dropped_count,
            kept_stories=kept_count,
            sha256_hold=sha_hold,
            tokenizer="char",
            token_dtype="uint8",
            train_tokens=n_train,
            hold_tokens=hold_chars,
        )

    # Byte-level BPE variant: train merges STRICTLY on train_text (zero holdout peek!)
    bpe = BPETokenizer.train(train_text, vocab_size=int(bpe_vocab_size))
    bpe.save(out_dir / "bpe.json")

    train_bin = out_dir / "train.u16.bin"
    hold_bin = out_dir / "hold.u16.bin"
    n_train_toks = bpe.encode_to_memmap(train_text, train_bin)
    n_hold_toks = bpe.encode_to_memmap(hold_text, hold_bin)

    # Also write companion uint8 character streams so character n-grams and
    # 48-character anti-parrot LCS work identically on BPE runs.
    train_char_bin = out_dir / "train.chars.u8.bin"
    hold_char_bin = out_dir / "hold.chars.u8.bin"
    _write_char_memmap(train_text, encode_chars_fn, train_char_bin)
    _write_char_memmap(hold_text, encode_chars_fn, hold_char_bin)

    sha_hold = hashlib.sha256(hold_bin.read_bytes()).hexdigest()
    meta = {
        "tokenizer": "bpe",
        "token_dtype": "uint16",
        "vocab_size": bpe.vocab_size,
        "vocab": bpe.vocab_display,
        "char_vocab": char_vocab,
        "token_char_lengths": bpe.token_char_lengths.tolist(),
        "train_chars": n_train,
        "hold_chars": hold_chars,
        "train_tokens": n_train_toks,
        "hold_tokens": n_hold_toks,
        "chars_per_token": float(n_train) / max(1.0, float(n_train_toks)),
        "kept_stories": kept_count,
        "dropped_stories": dropped_count,
        "sha256_hold": sha_hold,
    }
    (out_dir / "corpus.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ShardedCorpus(
        train_bin=train_bin,
        hold_bin=hold_bin,
        vocab=bpe.vocab_display,
        train_chars=n_train,
        hold_chars=hold_chars,
        dropped_stories=dropped_count,
        kept_stories=kept_count,
        sha256_hold=sha_hold,
        tokenizer="bpe",
        token_dtype="uint16",
        train_tokens=n_train_toks,
        hold_tokens=n_hold_toks,
        token_char_lengths=bpe.token_char_lengths,
        bpe=bpe,
        char_vocab=char_vocab,
        train_char_bin=train_char_bin,
        hold_char_bin=hold_char_bin,
    )


def load_sharded_corpus(out_dir: Path) -> ShardedCorpus:
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "corpus.meta.json").read_text(encoding="utf-8"))
    tok_mode = meta.get("tokenizer", "char")
    if tok_mode == "bpe":
        bpe = BPETokenizer.load(out_dir / "bpe.json")
        clens = (
            np.asarray(meta["token_char_lengths"], dtype=np.float64)
            if "token_char_lengths" in meta
            else bpe.token_char_lengths
        )
        return ShardedCorpus(
            train_bin=out_dir / "train.u16.bin",
            hold_bin=out_dir / "hold.u16.bin",
            vocab=meta.get("vocab", bpe.vocab_display),
            train_chars=int(meta["train_chars"]),
            hold_chars=int(meta["hold_chars"]),
            dropped_stories=int(meta["dropped_stories"]),
            kept_stories=int(meta["kept_stories"]),
            sha256_hold=meta["sha256_hold"],
            tokenizer="bpe",
            token_dtype="uint16",
            train_tokens=int(meta["train_tokens"]),
            hold_tokens=int(meta["hold_tokens"]),
            token_char_lengths=clens,
            bpe=bpe,
            char_vocab=meta.get("char_vocab"),
            train_char_bin=out_dir / "train.chars.u8.bin",
            hold_char_bin=out_dir / "hold.chars.u8.bin",
        )

    return ShardedCorpus(
        train_bin=out_dir / "train.u8.bin",
        hold_bin=out_dir / "hold.u8.bin",
        vocab=meta["vocab"],
        train_chars=int(meta["train_chars"]),
        hold_chars=int(meta["hold_chars"]),
        dropped_stories=int(meta["dropped_stories"]),
        kept_stories=int(meta["kept_stories"]),
        sha256_hold=meta["sha256_hold"],
        tokenizer="char",
        token_dtype="uint8",
        train_tokens=int(meta.get("train_tokens", meta["train_chars"])),
        hold_tokens=int(meta.get("hold_tokens", meta["hold_chars"])),
    )


def sample_batch_64(tokens: np.ndarray, width: int, batch_size: int, step_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """64-bit index gather from a uint8/uint16/int32 token stream of ANY length (>2^31 safe)."""
    n_total = int(tokens.shape[0])
    n_windows = n_total - int(width)
    if n_windows <= 0:
        raise ValueError(f"Token stream of length {n_total} is too short for window width {width}")
    rng = np.random.default_rng(step_seed)
    starts = rng.integers(0, n_windows, size=int(batch_size), dtype=np.int64)
    offsets = np.arange(int(width) + 1, dtype=np.int64)[None, :]
    spans = np.asarray(tokens[starts[:, None] + offsets], dtype=np.int32)
    return spans[:, :-1], spans[:, 1:]


def make_eval_windows(
    hold_tokens: np.ndarray,
    width: int,
    max_windows: int | None = 512,
    stride: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct deterministic strided evaluation windows (Xte, Yte)."""
    n_total = int(hold_tokens.shape[0])
    width = int(width)
    if n_total <= width:
        raise ValueError(f"Held-out stream ({n_total}) must exceed window width ({width})")
    step = max(1, (width // 2) if stride is None else int(stride))
    starts = np.arange(0, n_total - width, step, dtype=np.int64)
    if max_windows is not None and len(starts) > max_windows:
        pick = np.linspace(0, len(starts) - 1, int(max_windows), dtype=np.int64)
        starts = starts[pick]
    offsets = np.arange(width + 1, dtype=np.int64)[None, :]
    spans = np.asarray(hold_tokens[starts[:, None] + offsets], dtype=np.int32)
    return spans[:, :-1], spans[:, 1:]
