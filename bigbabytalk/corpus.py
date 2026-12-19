"""Corpus pipeline for bigbabytalk:
  1. ASCII / typographic folding identical to sel's stories/reference.py.
  2. Exact story-level deduplication against babytalk's 297 validation stories
     (via frozen SHA-256 story hashes so zero leakage occurs even after
     bigbabytalk migrates to its own standalone repository).
  3. >2^31-character safe uint8 memory-mapped binary shards (`corpus.u8.bin`),
     keeping startup RAM near zero and avoiding signed 32-bit index overflow.
  4. 64-bit random training minibatch gather and strided L/2 evaluation windows.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np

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
    """Hash all stories in babytalk/corpus.txt and save to data/babytalk_297_sha256.txt.
    Once frozen, bigbabytalk needs zero file access to the parent babytalk repo."""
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
    """Load frozen babytalk story hashes, generating them automatically if
    still co-located inside the babytalk repo."""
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
    """Normalize text and drop any story whose canonical hash is in excluded_hashes.
    Returns (clean_joined_text, kept_count, dropped_count)."""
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


@dataclass
class ShardedCorpus:
    """Memory-mapped uint8 character stream supporting corpora well past 2^31 chars."""
    train_bin: Path
    hold_bin: Path
    vocab: list[str]
    train_chars: int
    hold_chars: int
    dropped_stories: int
    kept_stories: int
    sha256_hold: str

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def index(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.vocab)}

    def open_train(self) -> np.memmap:
        return np.memmap(self.train_bin, dtype=np.uint8, mode="r", shape=(self.train_chars,))

    def open_hold(self) -> np.memmap:
        return np.memmap(self.hold_bin, dtype=np.uint8, mode="r", shape=(self.hold_chars,))

    def encode(self, text: str, *, fallback: str | None = None) -> np.ndarray:
        idx = self.index
        norm = normalize_text(text)
        if fallback is not None:
            fb_id = idx.get(fallback, 0)
            return np.array([idx.get(c, fb_id) for c in norm], dtype=np.int32)
        missing = [c for c in norm if c not in idx]
        if missing:
            raise ValueError(f"Characters outside vocabulary ({self.vocab_size}): {sorted(set(missing))[:5]}")
        return np.array([idx[c] for c in norm], dtype=np.int32)

    def decode(self, ids) -> str:
        return "".join(self.vocab[int(i)] for i in np.asarray(ids).ravel())


def prepare_sharded_corpus(
    source_paths: list[Path] | Path,
    out_dir: Path,
    hold_chars: int = 524_288,
    excluded_hashes: set[str] | None = None,
) -> ShardedCorpus:
    """Build uint8 memory-mapped train & held-out shards from one or more text files.
    Drops babytalk's 297 stories first so held-out comparisons never leak.
    """
    paths = [Path(source_paths)] if isinstance(source_paths, (str, Path)) else [Path(p) for p in source_paths]
    if excluded_hashes is None:
        excluded_hashes = load_excluded_hashes()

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
        # Automatically scale held-out tail for tiny smoke corpora
        hold_chars = max(64, len(full_text) // 10)

    vocab = sorted(set(full_text))
    if len(vocab) > 255:
        raise ValueError(f"uint8 shard expects <= 255 distinct characters after normalization; got {len(vocab)}")
    lut = np.zeros(65536, dtype=np.uint8)
    for idx_i, ch in enumerate(vocab):
        lut[ord(ch)] = idx_i

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train.u8.bin"
    hold_bin = out_dir / "hold.u8.bin"

    n_total = len(full_text)
    n_train = n_total - hold_chars

    # Stream encode in 16 MB chunks so peak memory stays tiny even on 10+ GB files
    chunk_sz = 16 * 1024 * 1024
    tr_mm = np.memmap(train_bin, dtype=np.uint8, mode="w+", shape=(n_train,))
    pos = 0
    while pos < n_train:
        end = min(pos + chunk_sz, n_train)
        codes = np.fromiter((ord(c) for c in full_text[pos:end]), dtype=np.uint16, count=end - pos)
        tr_mm[pos:end] = lut[codes]
        pos = end
    tr_mm.flush()
    del tr_mm

    hold_slice = full_text[n_train:]
    hold_codes = np.fromiter((ord(c) for c in hold_slice), dtype=np.uint16, count=hold_chars)
    hold_arr = lut[hold_codes]
    ho_mm = np.memmap(hold_bin, dtype=np.uint8, mode="w+", shape=(hold_chars,))
    ho_mm[:] = hold_arr
    ho_mm.flush()
    del ho_mm

    sha_hold = hashlib.sha256(hold_arr.tobytes()).hexdigest()
    meta = {
        "vocab": vocab,
        "train_chars": n_train,
        "hold_chars": hold_chars,
        "kept_stories": kept_count,
        "dropped_stories": dropped_count,
        "sha256_hold": sha_hold,
    }
    (out_dir / "corpus.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ShardedCorpus(
        train_bin=train_bin,
        hold_bin=hold_bin,
        vocab=vocab,
        train_chars=n_train,
        hold_chars=hold_chars,
        dropped_stories=dropped_count,
        kept_stories=kept_count,
        sha256_hold=sha_hold,
    )


def load_sharded_corpus(out_dir: Path) -> ShardedCorpus:
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "corpus.meta.json").read_text(encoding="utf-8"))
    return ShardedCorpus(
        train_bin=out_dir / "train.u8.bin",
        hold_bin=out_dir / "hold.u8.bin",
        vocab=meta["vocab"],
        train_chars=int(meta["train_chars"]),
        hold_chars=int(meta["hold_chars"]),
        dropped_stories=int(meta["dropped_stories"]),
        kept_stories=int(meta["kept_stories"]),
        sha256_hold=meta["sha256_hold"],
    )


def sample_batch_64(tokens: np.ndarray, width: int, batch_size: int, step_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """64-bit index gather from a uint8/int32 token stream of ANY length (>2^31 safe).
    Deterministic in `step_seed` so resumed runs draw the exact next minibatches."""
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
    """Construct deterministic strided evaluation windows (Xte, Yte).

    Default stride = width // 2 (L/2): pairing this with `tail_loss` (which
    scores offsets L/2 .. L-1) evaluates contiguous, non-overlapping target
    spans where every scored character has >= L/2 characters of context.
    """
    n_total = int(hold_tokens.shape[0])
    width = int(width)
    if n_total <= width:
        raise ValueError(f"Held-out stream ({n_total}) must exceed window width ({width})")
    step = max(1, (width // 2) if stride is None else int(stride))
    starts = np.arange(0, n_total - width, step, dtype=np.int64)
    if max_windows is not None and len(starts) > max_windows:
        # Evenly cover the entire held-out tail
        pick = np.linspace(0, len(starts) - 1, int(max_windows), dtype=np.int64)
        starts = starts[pick]
    offsets = np.arange(width + 1, dtype=np.int64)[None, :]
    spans = np.asarray(hold_tokens[starts[:, None] + offsets], dtype=np.int32)
    return spans[:, :-1], spans[:, 1:]
