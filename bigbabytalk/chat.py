"""1-hour training + interactive streaming chat harness for `bigbabytalk`'s top
prototyping variant (`r2_08`: `alibi_rmsnorm_swiglu` + 3-stage WSD schedule).

Key capabilities:
  1. Auto-downloads and SHA-256 verifies the pinned 22.5 MB TinyStories corpus
     (`TinyStoriesV2-GPT4-valid.txt`, 27,630 stories), strips all 297 frozen
     `babytalk` validation leaks, splits into disjoint `train` / `val` / `test`
     story sets, and trains a byte-level BPE tokenizer strictly on `train`.
  2. Synthesizes a deterministic conversational **Story-Chat SFT** shard
     (`User: ...\nBaby: ...\n<|end|>`) directly from the training stories
     (greetings, persona Q&A, topic/character story requests, 2-turn cliffhanger
     continuations, comprehension follow-ups) with zero external API calls.
  3. Trains the 1-page Selection Calculus `alibi_rmsnorm_swiglu` (`.sel`) model
     for a wall-clock target (`--minutes 60` by default) across two phases:
       - Phase 1 (0%..80% wall time): Raw TinyStories pretraining under WSD
         warmup + steady peak LR (0..64%) + 0.33x first cooldown (64..80%).
       - Phase 2 (80%..100% wall time): Story-Chat SFT cosine cooldown so the
         exact same `.sel` model learns crisp `User:` / `Baby:` turn-taking.
     Supports native Apple Silicon Metal (`sel2metal --backend metal-f32`),
     PyTorch (`cuda` / `mps` / `cpu`), JAX (`jit`), `sel2metal` CPU, and NumPy.
  4. Launches an exact KV-cached incremental float32 streaming chat REPL
     (`> 3,000 tok/s` token generation on CPU) with rolling multi-turn context,
     repetition penalty, nucleus (`top_p`) sampling, and `/raw` completion mode.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time
import urllib.request

import numpy as np

from .bpe import BPETokenizer
from .checkpoint import latest_checkpoint_path, load_checkpoint, save_checkpoint
from .corpus import (
    PACKAGE_ROOT,
    load_excluded_hashes,
    make_eval_windows,
    normalize_text,
    sample_batch_64,
    split_stories,
    story_sha256,
)
from .metal import (
    EVAL_TARGETS,
    build_sel2metal_data,
    find_sel2metal,
    has_sel2metal,
    parse_sel2metal_backend_flag,
    sel2metal_info,
)
from .rungs import RungSpec, nats_to_bpc, param_shapes

# Pinned TinyStories corpora at revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64:
#   - 'valid': 22.5 MB (27,630 stories, identical to sel/src/sel/data.py)
#   - 'train' / 'full': 2.23 GB (2,227,753,162 bytes, ~2.7M GPT-4 stories for single-pass runs)
TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
    "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-valid.txt"
)
TINYSTORIES_SHA256 = "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"
TINYSTORIES_EXPECTED_BYTES = 22_502_601

TINYSTORIES_TRAIN_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
    "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-train.txt"
)
TINYSTORIES_TRAIN_SHA256 = "6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443"
TINYSTORIES_TRAIN_EXPECTED_BYTES = 2_227_753_162

CORPUS_TIERS: dict[str, dict] = {
    "valid": {
        "filename": "tinystories.txt",
        "url": TINYSTORIES_URL,
        "sha256": TINYSTORIES_SHA256,
        "bytes": TINYSTORIES_EXPECTED_BYTES,
        "label": "TinyStoriesV2-GPT4-valid (22.5 MB, ~27.6k stories, CDLA-Sharing-1.0)",
    },
    "train": {
        "filename": "tinystories_train.txt",
        "url": TINYSTORIES_TRAIN_URL,
        "sha256": TINYSTORIES_TRAIN_SHA256,
        "bytes": TINYSTORIES_TRAIN_EXPECTED_BYTES,
        "label": "TinyStoriesV2-GPT4-train (2.23 GB, ~2.7M stories, CDLA-Sharing-1.0)",
    },
    "oasst2": {
        "filename": "2023-11-05_oasst2_ready.trees.jsonl.gz",
        "url": "https://huggingface.co/datasets/OpenAssistant/oasst2",
        "sha256": None,
        "bytes": 54_400_000,
        "label": "OpenAssistant OASST2 (100% human multi-turn Q&A/reasoning, Apache-2.0)",
    },
    "simplewiki": {
        "filename": "simplewiki-latest-pages-articles.xml.bz2",
        "url": "https://dumps.wikimedia.org/simplewiki/latest/",
        "sha256": None,
        "bytes": 362_000_000,
        "label": "SimpleWiki + OASST2 + Dolly-15k (100% human explanatory + Q&A, CC-BY-SA + Apache-2.0)",
    },
}

CHAT_END_TAG = "<|end|>"
STOP_STRINGS: tuple[str, ...] = (CHAT_END_TAG, "\nUser:", "\nYou:")

_OBJ_RE = re.compile(r"objective:\s*([-+0-9.eE]+)")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CAP_WORD_RE = re.compile(r"\b([A-Z][a-z]{2,11})\b")
_WORD_RE = re.compile(r"\b([a-z]{3,12})\b")

_STOP_CAP_WORDS = frozenset({
    "The", "One", "Once", "There", "They", "Then", "When", "While", "After",
    "Before", "Every", "Soon", "Suddenly", "Finally", "Today", "Tomorrow",
    "Yesterday", "Sometimes", "Always", "Never", "Maybe", "Please", "Thank",
    "Sorry", "Hello", "Yes", "But", "And", "For", "With", "From", "Into",
    "Out", "His", "Her", "She", "Him", "Its", "Our", "Your", "Their", "This",
    "That", "These", "Those", "What", "Where", "Why", "How", "Who", "Some",
    "Many", "All", "Both", "Each", "Little", "Big", "Old", "New", "Good",
    "Happy", "Sad", "Very", "Just", "Now", "Here", "Look", "Come", "Let",
})

_STORY_THEMES = (
    "dog", "puppy", "cat", "kitten", "frog", "bird", "bear", "rabbit", "bunny",
    "fox", "mouse", "dragon", "fish", "duck", "owl", "lion", "tiger", "monkey",
    "turtle", "squirrel", "horse", "butterfly", "bee", "spider", "dinosaur",
    "kite", "ball", "boat", "ship", "car", "truck", "train", "bike", "airplane",
    "robot", "doll", "teddy", "balloon", "drum", "guitar", "book", "crayon",
    "cake", "cookie", "apple", "ice cream", "soup", "sandwich", "candy",
    "tree", "forest", "park", "garden", "river", "pond", "lake", "beach", "sea",
    "mountain", "cave", "castle", "house", "school", "farm", "zoo", "bridge",
    "box", "key", "treasure", "crown", "ring", "coin", "mirror", "hat", "coat",
    "star", "moon", "sun", "cloud", "rain", "snow", "wind", "rainbow",
    "magic", "princess", "prince", "king", "queen", "wizard", "fairy",
)


@dataclass(frozen=True)
class ChatPreset:
    name: str
    L: int
    DM: int
    NH: int
    DK: int
    DH: int
    NL: int
    vocab_size: int
    batch: int
    peak_lr: float
    grad_clip: float
    weight_decay: float
    summary: str

    @property
    def DHG(self) -> int:
        return swiglu_hidden_dim(self.DH)

    def to_rung_spec(self) -> RungSpec:
        return RungSpec(
            name=f"chat_{self.name}",
            stage="chat",
            L=self.L,
            DM=self.DM,
            DK=self.DK,
            NH=self.NH,
            DH=self.DH,
            NL=self.NL,
            lr=self.peak_lr,
            weight_decay=self.weight_decay,
            grad_clip=self.grad_clip,
            batch=self.batch,
            passes=1.0,
            target_chars=self.L * self.batch * 10_000,
            warmup_steps=200,
            dtype="f32",
            predicted_nats=0.90,
            gate_rule="r2_08 conversational storyteller",
        )


CHAT_PRESETS: dict[str, ChatPreset] = {
    "tiny": ChatPreset(
        name="tiny",
        L=64,
        DM=64,
        NH=4,
        DK=16,
        DH=256,
        NL=2,
        vocab_size=512,
        batch=24,
        peak_lr=6.0e-3,
        grad_clip=1.0,
        weight_decay=0.01,
        summary="165K-param fast smoke-test preset (L=64 BPE tokens, ~180 chars context)",
    ),
    "a0": ChatPreset(
        name="a0",
        L=128,
        DM=192,
        NH=4,
        DK=48,
        DH=768,
        NL=3,
        vocab_size=1024,
        batch=32,
        peak_lr=3.5e-3,
        grad_clip=1.0,
        weight_decay=0.01,
        summary="1.72M-param high-throughput preset (L=128 BPE tokens, ~380 chars context)",
    ),
    "medium": ChatPreset(
        name="medium",
        L=192,
        DM=192,
        NH=4,
        DK=48,
        DH=768,
        NL=4,
        vocab_size=1024,
        batch=32,
        peak_lr=3.0e-3,
        grad_clip=1.0,
        weight_decay=0.01,
        summary="2.17M-param balanced 1-hour preset (L=192 BPE tokens, ~570 chars context)",
    ),
    "large": ChatPreset(
        name="large",
        L=256,
        DM=256,
        NH=4,
        DK=64,
        DH=1024,
        NL=4,
        vocab_size=2048,
        batch=32,
        peak_lr=2.5e-3,
        grad_clip=1.0,
        weight_decay=0.01,
        summary="4.20M-param deep-context preset (L=256 BPE tokens, ~800 chars context)",
    ),
    "xlarge": ChatPreset(
        name="xlarge",
        L=256,
        DM=384,
        NH=6,
        DK=64,
        DH=1536,
        NL=6,
        vocab_size=2048,
        batch=32,
        peak_lr=2.0e-3,
        grad_clip=1.0,
        weight_decay=0.01,
        summary="10.9M-param CUDA/high-compute preset (L=256 BPE tokens, ~800 chars context)",
    ),
}


def swiglu_hidden_dim(dh: int) -> int:
    """Iso-parameter SwiGLU hidden width (`3 * DHG ~= 2 * DH`)."""
    return max(8, int(round((2.0 * float(dh)) / 3.0)))


def render_r2_08_sel(model: str = "bpe") -> str:
    """Return the exact 1-page Selection Calculus program for `r2_08`
    (`alibi_rmsnorm_swiglu`: compile-time ALiBi + RMSNorm + iso-param SwiGLU).
    """
    if model not in ("bpe", "char"):
        raise ValueError(f"model must be 'bpe' or 'char', got {model!r}")
    if model == "bpe":
        eval_tail = (
            "tok_loss      = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L\n"
            "tok_tail_loss = E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i]) / (L - L2)\n"
            "full_chars = E[(x, y) ~ Dte] +[i] Clen[y[i]]\n"
            "tail_chars = E[(x, y) ~ Dte] +[i: L2..L-1] Clen[y[i]]\n"
            "loss       = (E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i])) / full_chars\n"
            "tail_loss  = (E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i])) / tail_chars\n"
        )
    else:
        eval_tail = (
            "loss      = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L\n"
            "tail_loss = E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i]) / (L - L2)\n"
        )

    return (
        "Dtr = windows(Str, L)\n"
        "Dte = data(Xte, Yte)\n\n"
        "pos = linspace(0, L - 1, L)\n"
        "M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)\n"
        "slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)\n"
        "alibi[h, i, j] = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])\n\n"
        "rms(x) = x / sqrt(mean(x * x) + 1e-5)\n"
        "silu(u) = u * sigmoid(u)\n\n"
        "embed(v, d) ? Em[v, d] = \\x. Em[x]\n\n"
        "attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \\xs. y\n"
        "  where q[h, i] = Wq[h] rms(xs[i]),\n"
        "        k[h, j] = Wk[h] rms(xs[j]),\n"
        "        v[h, j] = Wv[h] rms(xs[j]),\n"
        "        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (alibi[h, i, j] - q[h, i] . k[h, j])] v[h, j]\n\n"
        "ffn(dm, dhg) ? Wg[dhg, dm], bg[dhg], Wu[dhg, dm], bu[dhg], W2[dm, dhg], b2[dm] =\n"
        "  map(\\x. (\\nx. x + W2 (silu(Wg nx + bg) * (Wu nx + bu)) + b2) (rms(x)))\n"
        "out(dm, v)  ? Wo[v, dm] = map(\\x. Wo rms(x))\n\n"
        "block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)\n"
        "net = embed(V, DM) >> (block(DM, DK, NH, DHG) ** NL) >> out(DM, V)\n\n"
        "fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L\n"
        "fit via adam(0.001, 1000) batch 64 warmup 100 decay cosine measure 1024\n\n"
        f"{eval_tail}"
    )


def r2_08_param_shapes(spec: RungSpec, vocab_size: int) -> dict[str, tuple[int, ...]]:
    """Exact module parameter shapes for `r2_08` (`alibi_rmsnorm_swiglu`)."""
    base = param_shapes(
        V=vocab_size, L=spec.L, DM=spec.DM, DK=spec.DK,
        NH=spec.NH, DH=spec.DH, NL=spec.NL,
    )
    shapes = dict(base)
    shapes.pop("posenc0.P", None)
    dhg = swiglu_hidden_dim(spec.DH)
    for b in range(spec.NL):
        for old_k in ("W1", "b1", "W2", "b2"):
            shapes.pop(f"ffn{b}.{old_k}", None)
        shapes[f"ffn{b}.Wg"] = (dhg, spec.DM)
        shapes[f"ffn{b}.bg"] = (dhg,)
        shapes[f"ffn{b}.Wu"] = (dhg, spec.DM)
        shapes[f"ffn{b}.bu"] = (dhg,)
        shapes[f"ffn{b}.W2"] = (spec.DM, dhg)
        shapes[f"ffn{b}.b2"] = (spec.DM,)
    return shapes


def r2_08_param_count(spec: RungSpec, vocab_size: int) -> int:
    return int(sum(math.prod(sh) for sh in r2_08_param_shapes(spec, vocab_size).values()))


def init_r2_08_params(spec: RungSpec, vocab_size: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Deterministic `fan_in` + `1/sqrt(2*NL)` residual-scaled float32 initialization for `r2_08`."""
    from . import reference

    base = reference.init_params_numpy(spec, vocab_size, seed=seed)
    base.pop("posenc0.P", None)
    # Mild residual scaling keeps deeper NL >= 3 networks clean at high WSD learning rates
    res_mult = 1.0 / math.sqrt(2.0 * max(1, spec.NL)) if spec.NL >= 3 else 1.0
    for b in range(spec.NL):
        base[f"attn{b}.Wo"] = base[f"attn{b}.Wo"] * res_mult
        for old_k in ("W1", "b1", "W2", "b2"):
            base.pop(f"ffn{b}.{old_k}", None)

    dhg = swiglu_hidden_dim(spec.DH)
    for b in range(spec.NL):
        grng = np.random.default_rng(seed + 1777 + b)
        s_in = 1.0 / math.sqrt(float(spec.DM))
        s_out = res_mult / math.sqrt(float(dhg))
        base[f"ffn{b}.Wg"] = grng.standard_normal((dhg, spec.DM)) * s_in
        base[f"ffn{b}.bg"] = np.zeros((dhg,), dtype=np.float64)
        base[f"ffn{b}.Wu"] = grng.standard_normal((dhg, spec.DM)) * s_in
        base[f"ffn{b}.bu"] = np.zeros((dhg,), dtype=np.float64)
        base[f"ffn{b}.W2"] = grng.standard_normal((spec.DM, dhg)) * s_out
        base[f"ffn{b}.b2"] = np.zeros((spec.DM,), dtype=np.float64)
    return {k: np.asarray(v, dtype=np.float32) for k, v in base.items()}


# ------------------------------------------------------------------ Corpus download & Story-Chat SFT synthesis

def normalize_corpus_tier(corpus_tier: str = "valid") -> str:
    key = (corpus_tier or "valid").strip().lower()
    if key == "full":
        return "train"
    if key == "instruct":
        return "simplewiki"
    if key not in CORPUS_TIERS:
        raise ValueError(
            f"Unknown --corpus {corpus_tier!r}; expected 'valid', 'train', 'full', 'oasst2', or 'simplewiki'"
        )
    return key


def ensure_tinystories_file(
    explicit_input: str | Path | None = None,
    cache_path: Path | None = None,
    *,
    corpus_tier: str = "valid",
    max_mb: float | None = None,
) -> Path:
    """Locate or auto-download TinyStories (`valid` 22.5 MB or `train` 2.23 GB).

    When `max_mb` is set on `train` and the full 2.23 GB file is not yet cached,
    streams only the first `max_mb` megabytes via HTTP `Range` and trims cleanly
    at the last `<|endoftext|>` boundary so single-pass 1-hour runs start in seconds.
    """
    if explicit_input is not None:
        p = Path(explicit_input).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"--input corpus not found: {p}")
        return p

    tier = normalize_corpus_tier(corpus_tier)
    spec = CORPUS_TIERS[tier]
    cache_root = Path(os.environ.get("SEL_DATA_DIR", str(Path.home() / ".cache" / "sel"))).expanduser()
    full_cache = cache_root / spec["filename"]

    max_bytes = int(round(float(max_mb) * 1_000_000)) if (max_mb is not None and float(max_mb) > 0) else None
    if max_bytes is not None and max_bytes >= int(spec["bytes"]):
        max_bytes = None

    # If the full file is already on disk, return it directly (sharding will cap at max_bytes).
    if cache_path is None and full_cache.exists() and full_cache.stat().st_size >= int(spec["bytes"]) - 1024:
        return full_cache

    if max_bytes is not None:
        mb_tag = int(round(max_bytes / 1_000_000))
        stem = Path(spec["filename"]).stem
        default_target = cache_root / f"{stem}_{mb_tag}mb.txt"
        target = Path(cache_path).expanduser() if cache_path is not None else default_target
        if target.exists() and target.stat().st_size >= int(max_bytes * 0.90):
            return target

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(".part")
        print(
            f"[corpus] streaming first {max_bytes / 1e6:.1f} MB of {spec['label']} -> {target}",
            flush=True,
        )
        headers = {
            "User-Agent": "bigbabytalk/0.1 (Selection Calculus chat trainer)",
            "Range": f"bytes=0-{max_bytes - 1}",
        }
        req = urllib.request.Request(spec["url"], headers=headers)
        downloaded = 0
        last_print = 0.0
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
            while downloaded < max_bytes:
                want = min(256 * 1024, max_bytes - downloaded)
                chunk = resp.read(want)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if now - last_print >= 1.0:
                    pct = 100.0 * downloaded / max(1, max_bytes)
                    mb_s = (downloaded / 1e6) / max(1e-3, now - t0)
                    print(
                        f"         {downloaded / 1e6:6.1f} / {max_bytes / 1e6:.1f} MB ({pct:4.1f}%, {mb_s:.1f} MB/s)",
                        flush=True,
                    )
                    last_print = now

        # Trim incomplete trailing story cleanly at the last <|endoftext|> marker
        with open(tmp_path, "rb+") as fh:
            fh.seek(max(0, downloaded - 65536))
            tail_start = fh.tell()
            tail_bytes = fh.read()
            marker = b"<|endoftext|>"
            cut = tail_bytes.rfind(marker)
            if cut != -1:
                fh.truncate(tail_start + cut + len(marker))
        os.replace(tmp_path, target)
        print(
            f"[corpus] saved story-aligned slice ({target.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s",
            flush=True,
        )
        return target

    target = Path(cache_path).expanduser() if cache_path is not None else full_cache
    candidates = [target, full_cache]
    if tier == "valid":
        candidates.append(PACKAGE_ROOT / "artifacts" / "chat_r2_08" / "tinystories.txt")
    for cand in candidates:
        if cand.exists() and cand.stat().st_size >= int(spec["bytes"]) - 1024:
            return cand

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".part")
    exp_bytes = int(spec["bytes"])
    print(
        f"[corpus] downloading {spec['label']} ({exp_bytes / 1e6:.1f} MB) -> {target}",
        flush=True,
    )
    req = urllib.request.Request(
        spec["url"],
        headers={"User-Agent": "bigbabytalk/0.1 (Selection Calculus chat trainer)"},
    )
    hasher = hashlib.sha256()
    downloaded = 0
    last_print = 0.0
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
        total_hdr = int(resp.headers.get("Content-Length") or exp_bytes)
        while True:
            chunk = resp.read(512 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
            hasher.update(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last_print >= 1.5:
                pct = 100.0 * downloaded / max(1, total_hdr)
                mb_s = (downloaded / 1e6) / max(1e-3, now - t0)
                print(
                    f"         {downloaded / 1e6:6.1f} / {total_hdr / 1e6:.1f} MB ({pct:4.1f}%, {mb_s:.1f} MB/s)",
                    flush=True,
                )
                last_print = now

    digest = hasher.hexdigest()
    if digest != spec["sha256"]:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch on downloaded {tier} TinyStories: expected {spec['sha256']}, got {digest}"
        )
    os.replace(tmp_path, target)
    print(f"[corpus] verified SHA-256 ({digest[:16]}...) in {time.time() - t0:.1f}s", flush=True)
    return target


def _extract_story_metadata(story: str) -> tuple[list[str], list[str]]:
    """Extract likely character names and story themes from a normalized story."""
    # Remove sentence-initial words so regular capitalized sentence starts aren't treated as names
    stripped_starts = re.sub(r"(?:^|(?<=[.!?]\s)|(?<=\"\s))[A-Z][a-z]+", " ", story)
    names: list[str] = []
    for m in _CAP_WORD_RE.finditer(stripped_starts):
        w = m.group(1)
        if w not in _STOP_CAP_WORDS and w not in names:
            names.append(w)
            if len(names) >= 3:
                break

    low = story.lower()
    words_set = set(_WORD_RE.findall(low))
    themes: list[str] = []
    for th in _STORY_THEMES:
        if (" " in th and th in low) or (th in words_set):
            themes.append(th)
            if len(themes) >= 3:
                break
    return names, themes


def _topic_phrase(names: list[str], themes: list[str], rng: np.random.Generator) -> str:
    if names and themes:
        if rng.random() < 0.65:
            return f"{names[0]} and a {themes[0]}"
        if len(names) >= 2:
            return f"{names[0]}, {names[1]}, and the {themes[0]}"
        return f"a {themes[0]}"
    if len(names) >= 2:
        return f"{names[0]} and {names[1]}"
    if names:
        return f"a kid named {names[0]}"
    if len(themes) >= 2:
        return f"a {themes[0]} and a {themes[1]}"
    if themes:
        return f"a little {themes[0]}"
    return "a playful adventure"


_STORY_PROMPT_TEMPLATES: tuple[str, ...] = (
    "Tell me a story about {topic}.",
    "Can you tell me a short story about {topic}?",
    "I want to hear a story about {topic}.",
    "Make up a story with {topic}.",
    "Tell me a bedtime story about {topic}.",
    "Please tell me a story about {topic}!",
    "Do you know a story about {topic}?",
)

_GREETING_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "Hi!",
        "Hi there! I am Baby, a tiny Selection Calculus storyteller. What kind of story would you like to hear?",
    ),
    (
        "Hello! Who are you?",
        "Hello! I am Baby, a small transformer written in one page of Selection Calculus and trained on stories. Ask me for a story about any animal, friend, or adventure!",
    ),
    (
        "How are you today?",
        "I am doing great and ready to tell stories! Give me a character, an animal, or an opening line to continue.",
    ),
    (
        "What can we talk about?",
        "We can make up stories together, continue a story from your opening sentence, or chat about what happened to the characters!",
    ),
    (
        "Hey Baby!",
        "Hey! Tell me who should be in our next story, or ask me to surprise you with one.",
    ),
    (
        "Can you surprise me with a story?",
        "Of course! Here is a story for you.",
    ),
)

_SURPRISE_PROMPTS: tuple[str, ...] = (
    "Tell me a fun story!",
    "Surprise me with a short story.",
    "Tell me your favorite story.",
    "Can you tell me another story?",
)


def synthesize_story_chat_blocks(stories: list[str], *, seed: int = 0) -> list[str]:
    """Deterministically transform plain TinyStories into natural multi-turn
    `User: ...\nBaby: ...\n<|end|>` conversational blocks (plus 12% raw stories).
    """
    rng = np.random.default_rng(seed)
    blocks: list[str] = []

    for idx, raw_story in enumerate(stories):
        # Collapse internal blank lines inside a single Baby turn so multi-paragraph stories flow cleanly
        clean_story = " ".join(ln.strip() for ln in raw_story.splitlines() if ln.strip())
        if len(clean_story) < 60:
            continue

        names, themes = _extract_story_metadata(clean_story)
        topic = _topic_phrase(names, themes, rng)
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(clean_story) if s.strip()]
        roll = float(rng.random())

        if roll < 0.12:
            # Keep 12% pure narrative stories so base story perplexity stays anchored
            blocks.append(clean_story)
            continue

        if roll < 0.20:
            # Multi-turn greeting / persona intro -> story request -> story
            g_user, g_baby = _GREETING_PAIRS[int(rng.integers(0, len(_GREETING_PAIRS)))]
            if "Here is a story" in g_baby:
                blocks.append(f"User: {g_user}\nBaby: {g_baby} {clean_story}\n{CHAT_END_TAG}")
            else:
                tmpl = _STORY_PROMPT_TEMPLATES[int(rng.integers(0, len(_STORY_PROMPT_TEMPLATES)))]
                req = tmpl.format(topic=topic)
                blocks.append(
                    f"User: {g_user}\nBaby: {g_baby}\nUser: {req}\nBaby: {clean_story}\n{CHAT_END_TAG}"
                )
            continue

        if roll < 0.52 or len(sents) < 4:
            # Direct story request (varied phrasing or surprise request)
            if rng.random() < 0.12:
                req = _SURPRISE_PROMPTS[int(rng.integers(0, len(_SURPRISE_PROMPTS)))]
            else:
                tmpl = _STORY_PROMPT_TEMPLATES[int(rng.integers(0, len(_STORY_PROMPT_TEMPLATES)))]
                req = tmpl.format(topic=topic)
            blocks.append(f"User: {req}\nBaby: {clean_story}\n{CHAT_END_TAG}")
            continue

        if roll < 0.78:
            # Interactive continuation or 2-turn cliffhanger ("What happened next?")
            split_k = min(len(sents) - 2, int(rng.integers(1, min(3, len(sents) - 1)) + 0))
            split_k = max(1, split_k)
            opening = " ".join(sents[:split_k])
            rest = " ".join(sents[split_k:])
            if rng.random() < 0.5:
                prompt_open = (
                    f"Continue this story: {opening}"
                    if rng.random() < 0.65
                    else f"What happens next in this story? {opening}"
                )
                blocks.append(f"User: {prompt_open}\nBaby: {rest}\n{CHAT_END_TAG}")
            else:
                follow_q = (
                    "What happened next?"
                    if rng.random() < 0.6
                    else "Keep going! How does it end?"
                )
                blocks.append(
                    f"User: Start a short story about {topic}.\n"
                    f"Baby: {opening}\n"
                    f"User: {follow_q}\n"
                    f"Baby: {rest}\n{CHAT_END_TAG}"
                )
            continue

        # Multi-turn story + grounded follow-up Q&A ("Who was in that story?" / "How did it end?")
        tmpl = _STORY_PROMPT_TEMPLATES[int(rng.integers(0, len(_STORY_PROMPT_TEMPLATES)))]
        req = tmpl.format(topic=topic)
        ending = " ".join(sents[-2:]) if len(sents[-1]) < 45 and len(sents) >= 2 else sents[-1]
        if names and rng.random() < 0.55:
            if len(names) == 1:
                who_ans = f"That story was about {names[0]}. {ending}"
            else:
                who_ans = f"That story was about {', '.join(names[:-1])} and {names[-1]}. {ending}"
            q_follow = "Who was in that story?" if rng.random() < 0.5 else f"What happened to {names[0]} at the end?"
            blocks.append(
                f"User: {req}\nBaby: {clean_story}\nUser: {q_follow}\nBaby: {who_ans}\n{CHAT_END_TAG}"
            )
        else:
            q_follow = "How did the story end?" if rng.random() < 0.5 else "Was it a happy ending?"
            blocks.append(
                f"User: {req}\nBaby: {clean_story}\nUser: {q_follow}\nBaby: {ending}\n{CHAT_END_TAG}"
            )

    # Also add standalone friendly short chat exchanges (greetings / goodnight / thanks)
    short_Dialogues = [
        (
            "User: Thank you! That was a cute story.\n"
            f"Baby: You are very welcome! Ask me anytime you want another story.\n{CHAT_END_TAG}"
        ),
        (
            "User: Goodnight Baby!\n"
            f"Baby: Goodnight! Sleep tight and dream of fun adventures.\n{CHAT_END_TAG}"
        ),
        (
            "User: Tell me about yourself.\n"
            "Baby: I am Baby, a compact transformer written in Selection Calculus with ALiBi attention, "
            f"RMSNorm, and SwiGLU layers. I love making up short stories and chatting with you!\n{CHAT_END_TAG}"
        ),
    ]
    stride = max(1, len(blocks) // max(1, len(short_Dialogues) * 16))
    for k in range(0, len(blocks), stride):
        blocks.insert(k, short_Dialogues[(k // stride) % len(short_Dialogues)])

    return blocks


@dataclass
class PreparedChatWorkspace:
    work_dir: Path
    bpe: BPETokenizer
    train_bin: Path
    val_bin: Path
    test_bin: Path
    chat_train_bin: Path
    chat_val_bin: Path
    train_tokens: int
    val_tokens: int
    test_tokens: int
    chat_train_tokens: int
    chat_val_tokens: int
    train_chars: int
    val_chars: int
    test_chars: int
    chars_per_token: float
    kept_stories: int
    dropped_leaks: int

    def open_stream(self, path: Path, n_tokens: int) -> np.memmap:
        return np.memmap(path, dtype=np.uint16, mode="r", shape=(int(n_tokens),))


def _iter_clean_stories_streaming(
    src_path: Path,
    excluded_hashes: set[str],
    *,
    max_bytes: int | None = None,
    apply_leak_filter: bool = True,
    chunk_bytes: int = 8 * 1024 * 1024,
):
    """Stream normalized, deduplicated stories from arbitrarily large (2.23 GB+) files in O(1) RAM."""
    from .corpus import FOLD

    bytes_read = 0
    carry = ""
    saw_eot = False
    with open(src_path, "rb") as fh:
        while True:
            if max_bytes is not None and bytes_read >= max_bytes:
                break
            to_read = chunk_bytes if max_bytes is None else min(chunk_bytes, max_bytes - bytes_read)
            raw_b = fh.read(to_read)
            if not raw_b:
                break
            bytes_read += len(raw_b)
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
                if apply_leak_filter and excluded_hashes and story_sha256(st) in excluded_hashes:
                    yield None
                else:
                    yield st

    # Flush final trailing story only when reading to physical EOF (never half-cut max_bytes tail)
    if carry.strip() and (max_bytes is None or bytes_read < max_bytes):
        st = carry.strip()
        if apply_leak_filter and excluded_hashes and story_sha256(st) in excluded_hashes:
            yield None
        else:
            yield st


def _resolve_shards_subdir(
    work_dir: Path,
    *,
    vocab_size: int,
    corpus_tier: str,
    max_mb: float | None,
    explicit_input: str | Path | None,
) -> Path:
    """Choose a collision-free shard directory (preserving `shards_v{V}` for default `valid`)."""
    tier = normalize_corpus_tier(corpus_tier)
    mb_suffix = f"_{int(round(float(max_mb)))}mb" if (max_mb is not None and float(max_mb) > 0) else ""
    if explicit_input is not None:
        p = Path(explicit_input).expanduser().resolve()
        h8 = hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:8]
        return work_dir / f"shards_{p.stem[:16]}_{h8}{mb_suffix}_v{int(vocab_size)}"
    if tier == "valid" and not mb_suffix:
        return work_dir / f"shards_v{int(vocab_size)}"
    return work_dir / f"shards_{tier}{mb_suffix}_v{int(vocab_size)}"


def prepare_chat_workspace(
    *,
    work_dir: Path,
    vocab_size: int = 1024,
    explicit_input: str | Path | None = None,
    corpus_tier: str = "valid",
    max_mb: float | None = None,
    val_stories_target: int = 400,
    test_stories_target: int = 400,
    seed: int = 0,
) -> PreparedChatWorkspace:
    """Prepare or reload cached leak-free `train`, `val`, `test`, and `chat_sft` uint16 shards.

    Automatically switches to a two-pass O(1)-memory streaming encoder for large
    corpora (`> 64 MB`, such as `--corpus train` up to 2.23 GB).
    """
    work_dir = Path(work_dir)
    tier = normalize_corpus_tier(corpus_tier)
    shards_dir = _resolve_shards_subdir(
        work_dir,
        vocab_size=vocab_size,
        corpus_tier=tier,
        max_mb=max_mb,
        explicit_input=explicit_input,
    )
    meta_path = shards_dir / "workspace.meta.json"
    bpe_path = shards_dir / "bpe.json"

    if meta_path.exists() and bpe_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        req_files = (
            "train.u16.bin",
            "val.u16.bin",
            "test.u16.bin",
            "chat_train.u16.bin",
            "chat_val.u16.bin",
        )
        if all((shards_dir / fn).exists() for fn in req_files):
            bpe = BPETokenizer.load(bpe_path)
            return PreparedChatWorkspace(
                work_dir=shards_dir,
                bpe=bpe,
                train_bin=shards_dir / "train.u16.bin",
                val_bin=shards_dir / "val.u16.bin",
                test_bin=shards_dir / "test.u16.bin",
                chat_train_bin=shards_dir / "chat_train.u16.bin",
                chat_val_bin=shards_dir / "chat_val.u16.bin",
                train_tokens=int(meta["train_tokens"]),
                val_tokens=int(meta["val_tokens"]),
                test_tokens=int(meta["test_tokens"]),
                chat_train_tokens=int(meta["chat_train_tokens"]),
                chat_val_tokens=int(meta["chat_val_tokens"]),
                train_chars=int(meta["train_chars"]),
                val_chars=int(meta["val_chars"]),
                test_chars=int(meta["test_chars"]),
                chars_per_token=float(meta["chars_per_token"]),
                kept_stories=int(meta["kept_stories"]),
                dropped_leaks=int(meta["dropped_leaks"]),
            )

    t0 = time.time()
    shards_dir.mkdir(parents=True, exist_ok=True)
    train_bin = shards_dir / "train.u16.bin"
    val_bin = shards_dir / "val.u16.bin"
    test_bin = shards_dir / "test.u16.bin"
    chat_train_bin = shards_dir / "chat_train.u16.bin"
    chat_val_bin = shards_dir / "chat_val.u16.bin"

    if explicit_input is None and tier in ("oasst2", "simplewiki"):
        from .instruct_corpora import (
            INSTRUCT_LICENSE_SPECS,
            ensure_instruct_raw_files,
            iter_simplewiki_articles_bz2,
            parse_dolly_jsonl,
            parse_oasst2_trees_gz,
        )

        raw_files = ensure_instruct_raw_files(tier, max_mb=max_mb)
        lic_spec = INSTRUCT_LICENSE_SPECS[tier]
        print(f"[prep] parsing human-authored OASST2 English conversation trees from {raw_files['oasst2']} ...", flush=True)
        bundles = parse_oasst2_trees_gz(raw_files["oasst2"], lang="en")
        if len(bundles) < 12:
            raise ValueError(f"Too few valid English OASST2 trees ({len(bundles)}) in {raw_files['oasst2']}")

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(bundles))
        bundles = [bundles[int(i)] for i in perm]
        n_val_t = min(val_stories_target, max(2, len(bundles) // 20))
        n_test_t = min(test_stories_target, max(2, len(bundles) // 20))
        n_tr_t = len(bundles) - n_val_t - n_test_t
        tr_bundles = bundles[:n_tr_t]
        va_bundles = bundles[n_tr_t : n_tr_t + n_val_t]
        te_bundles = bundles[n_tr_t + n_val_t :]

        chat_tr_blocks: list[str] = [b.primary_dialogue for b in tr_bundles]
        all_oasst_tr: list[str] = []
        for b in tr_bundles:
            all_oasst_tr.append(b.primary_dialogue)
            all_oasst_tr.extend(b.extra_dialogues)
        chat_va_blocks: list[str] = [b.primary_dialogue for b in va_bundles]
        te_blocks: list[str] = [b.primary_dialogue for b in te_bundles]

        if tier == "oasst2":
            train_text = "\n\n".join(all_oasst_tr)
            val_text = "\n\n".join(chat_va_blocks)
            test_text = "\n\n".join(te_blocks)
            chat_train_text = "\n\n".join(chat_tr_blocks)
            chat_val_text = val_text
            bpe = BPETokenizer.train(train_text, vocab_size=int(vocab_size), max_sample_chars=12_000_000)
            bpe.save(bpe_path)
            n_tr_tok = bpe.encode_to_memmap(train_text, train_bin)
            n_va_tok = bpe.encode_to_memmap(val_text, val_bin)
            n_te_tok = bpe.encode_to_memmap(test_text, test_bin)
            n_ctr_tok = bpe.encode_to_memmap(chat_train_text, chat_train_bin)
            n_cva_tok = bpe.encode_to_memmap(chat_val_text, chat_val_bin)
            n_tr_chars = len(train_text)
            n_va_chars = len(val_text)
            n_te_chars = len(test_text)
            kept_total = len(bundles)
            src_desc = str(raw_files["oasst2"])
        else:
            dolly_blocks = parse_dolly_jsonl(raw_files["dolly"])
            d_perm = rng.permutation(len(dolly_blocks))
            dolly_blocks = [dolly_blocks[int(i)] for i in d_perm]
            d_val = min(200, max(2, len(dolly_blocks) // 25)) if len(dolly_blocks) >= 10 else 0
            d_test = min(200, max(2, len(dolly_blocks) // 25)) if len(dolly_blocks) >= 10 else 0
            d_tr = dolly_blocks[: len(dolly_blocks) - d_val - d_test]
            d_va = dolly_blocks[len(d_tr) : len(d_tr) + d_val]
            d_te = dolly_blocks[len(d_tr) + d_val :]

            sft_tr_all = chat_tr_blocks + d_tr
            rng.shuffle(sft_tr_all)
            chat_va_all = chat_va_blocks + d_va
            chat_te_all = te_blocks + d_te

            max_wiki_bytes = int(round(float(max_mb) * 1_000_000)) if (max_mb is not None and float(max_mb) > 0) else None
            print(f"[prep] streaming plain-English articles from {raw_files['simplewiki']} ...", flush=True)
            wiki_val_hold: list[str] = []
            wiki_test_hold: list[str] = []
            bpe_wiki_sample: list[str] = []
            bpe_wiki_chars = 0
            wiki_count = 0
            for art in iter_simplewiki_articles_bz2(raw_files["simplewiki"], max_text_bytes=max_wiki_bytes):
                wiki_count += 1
                if len(wiki_val_hold) < 200 and (wiki_count % 7 == 1):
                    wiki_val_hold.append(art)
                elif len(wiki_test_hold) < 200 and (wiki_count % 7 == 2):
                    wiki_test_hold.append(art)
                elif bpe_wiki_chars < 6_000_000:
                    bpe_wiki_sample.append(art)
                    bpe_wiki_chars += len(art) + 2
                if bpe_wiki_chars >= 6_000_000 and len(wiki_val_hold) >= 200 and len(wiki_test_hold) >= 200:
                    break

            sft_sample_txt = "\n\n".join(sft_tr_all[:2500])
            bpe_train_txt = "\n\n".join(bpe_wiki_sample) + "\n\n" + sft_sample_txt
            bpe = BPETokenizer.train(bpe_train_txt, vocab_size=int(vocab_size), max_sample_chars=12_000_000)
            bpe.save(bpe_path)

            val_hold_set = set(wiki_val_hold) | set(wiki_test_hold)
            n_tr_tok = 0
            n_tr_chars = 0
            art_batch: list[str] = []
            art_seen = 0
            sft_cursor = 0
            with open(train_bin, "wb") as f_tr:
                for art in iter_simplewiki_articles_bz2(raw_files["simplewiki"], max_text_bytes=max_wiki_bytes):
                    if art in val_hold_set:
                        continue
                    art_seen += 1
                    art_batch.append(art)
                    # Interleave 1 human Q&A/dialogue every 4 articles in Phase 1 so dialog syntax warms up early
                    if art_seen % 4 == 0 and sft_tr_all:
                        art_batch.append(sft_tr_all[sft_cursor % len(sft_tr_all)])
                        sft_cursor += 1
                    if len(art_batch) >= 600:
                        chunk_s = "\n\n".join(art_batch) + "\n\n"
                        n_tr_chars += len(chunk_s)
                        ids = bpe.encode(chunk_s).astype(np.uint16)
                        f_tr.write(ids.tobytes())
                        n_tr_tok += int(ids.shape[0])
                        art_batch.clear()
                # Append remaining human dialogues so Phase 1 always covers full reasoning + article mix
                while sft_cursor < len(all_oasst_tr):
                    art_batch.append(all_oasst_tr[sft_cursor])
                    sft_cursor += 1
                for d_item in d_tr:
                    art_batch.append(d_item)
                if art_batch:
                    chunk_s = "\n\n".join(art_batch)
                    n_tr_chars += len(chunk_s)
                    ids = bpe.encode(chunk_s).astype(np.uint16)
                    f_tr.write(ids.tobytes())
                    n_tr_tok += int(ids.shape[0])
                    art_batch.clear()

            val_text = "\n\n".join(wiki_val_hold + chat_va_all[:100])
            test_text = "\n\n".join(wiki_test_hold + chat_te_all[:100])
            chat_train_text = "\n\n".join(sft_tr_all)
            chat_val_text = "\n\n".join(chat_va_all)
            n_va_tok = bpe.encode_to_memmap(val_text, val_bin)
            n_te_tok = bpe.encode_to_memmap(test_text, test_bin)
            n_ctr_tok = bpe.encode_to_memmap(chat_train_text, chat_train_bin)
            n_cva_tok = bpe.encode_to_memmap(chat_val_text, chat_val_bin)
            n_va_chars = len(val_text)
            n_te_chars = len(test_text)
            kept_total = art_seen + len(bundles) + len(dolly_blocks)
            src_desc = f"{raw_files['simplewiki']} + {raw_files['oasst2']} + {raw_files['dolly']}"

        cpt = float(n_tr_chars) / max(1.0, float(n_tr_tok))
        meta = {
            "corpus_tier": tier,
            "max_mb": max_mb,
            "vocab_size": bpe.vocab_size,
            "license": lic_spec["license"],
            "share_alike": lic_spec["share_alike"],
            "human_authored": lic_spec["human_authored"],
            "llm_distilled": lic_spec["llm_distilled"],
            "attribution": lic_spec["attribution"],
            "upstream_urls": lic_spec["urls"],
            "kept_stories": kept_total,
            "dropped_leaks": 0,
            "train_chars": n_tr_chars,
            "val_chars": n_va_chars,
            "test_chars": n_te_chars,
            "train_tokens": n_tr_tok,
            "val_tokens": n_va_tok,
            "test_tokens": n_te_tok,
            "chat_train_tokens": n_ctr_tok,
            "chat_val_tokens": n_cva_tok,
            "chars_per_token": cpt,
            "source_file": src_desc,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[prep] ready in {time.time() - t0:.1f}s ({tier}, license={lic_spec['license']}): "
            f"{kept_total:,} items, V={bpe.vocab_size} ({cpt:.2f} chars/tok), "
            f"{n_tr_tok:,} pretrain + {n_ctr_tok:,} human-SFT tokens",
            flush=True,
        )
        return PreparedChatWorkspace(
            work_dir=shards_dir,
            bpe=bpe,
            train_bin=train_bin,
            val_bin=val_bin,
            test_bin=test_bin,
            chat_train_bin=chat_train_bin,
            chat_val_bin=chat_val_bin,
            train_tokens=n_tr_tok,
            val_tokens=n_va_tok,
            test_tokens=n_te_tok,
            chat_train_tokens=n_ctr_tok,
            chat_val_tokens=n_cva_tok,
            train_chars=n_tr_chars,
            val_chars=n_va_chars,
            test_chars=n_te_chars,
            chars_per_token=cpt,
            kept_stories=kept_total,
            dropped_leaks=0,
        )

    src_path = ensure_tinystories_file(explicit_input, corpus_tier=tier, max_mb=max_mb)
    max_bytes = int(round(float(max_mb) * 1_000_000)) if (max_mb is not None and float(max_mb) > 0) else None
    eff_bytes = min(src_path.stat().st_size, max_bytes) if max_bytes is not None else src_path.stat().st_size
    excluded = load_excluded_hashes()

    # Fast streaming O(1)-RAM path for large corpora (> 64 MB, e.g. 2.23 GB TinyStories train)
    if eff_bytes > 64_000_000:
        from collections import deque

        print(
            f"[prep] streaming {eff_bytes / 1e6:.1f} MB from {src_path} (pass 1/2: leak filter & BPE sample) ...",
            flush=True,
        )
        hold_total = val_stories_target + test_stories_target
        tail_ring: deque[str] = deque(maxlen=hold_total)
        bpe_sample_stories: list[str] = []
        bpe_sample_chars = 0
        bpe_char_cap = 10_000_000
        sample_every = max(1, int(eff_bytes // max(1, bpe_char_cap)))
        kept_count = 0
        dropped = 0
        for item in _iter_clean_stories_streaming(src_path, excluded, max_bytes=max_bytes, apply_leak_filter=True):
            if item is None:
                dropped += 1
                continue
            if len(tail_ring) == hold_total:
                evicted = tail_ring.popleft()
                if bpe_sample_chars < bpe_char_cap and (kept_count % sample_every == 0):
                    bpe_sample_stories.append(evicted)
                    bpe_sample_chars += len(evicted) + 2
            tail_ring.append(item)
            kept_count += 1

        if kept_count < hold_total + 30:
            raise ValueError(f"Corpus slice has too few stories ({kept_count}) for holdout={hold_total}")

        n_train_stories = kept_count - hold_total
        tail_list = list(tail_ring)
        val_stories = tail_list[:val_stories_target]
        test_stories = tail_list[val_stories_target:]
        val_text = "\n\n".join(val_stories)
        test_text = "\n\n".join(test_stories)

        print(
            f"[prep] learning byte-level BPE (V={vocab_size}) on {bpe_sample_chars:,}-char strided train sample ...",
            flush=True,
        )
        sample_chat = synthesize_story_chat_blocks(bpe_sample_stories[:1500], seed=seed)
        bpe_sample_txt = "\n\n".join(bpe_sample_stories) + "\n\n" + "\n\n".join(sample_chat[:1500])
        bpe = BPETokenizer.train(bpe_sample_txt, vocab_size=int(vocab_size), max_sample_chars=12_000_000)
        bpe.save(bpe_path)

        print(
            f"[prep] pass 2/2: streaming {n_train_stories:,} train stories -> uint16 pretrain & Story-Chat SFT shards ...",
            flush=True,
        )
        n_tr_tok = 0
        n_ctr_tok = 0
        n_tr_chars = 0
        batch_stories: list[str] = []
        seen_kept = 0
        batch_idx = 0
        last_log = time.time()
        with open(train_bin, "wb") as f_tr, open(chat_train_bin, "wb") as f_ctr:
            for item in _iter_clean_stories_streaming(src_path, excluded, max_bytes=max_bytes, apply_leak_filter=True):
                if item is None:
                    continue
                if seen_kept >= n_train_stories:
                    break
                seen_kept += 1
                batch_stories.append(item)
                if len(batch_stories) >= 2500:
                    raw_chunk = "\n\n".join(batch_stories) + "\n\n"
                    n_tr_chars += len(raw_chunk)
                    tr_ids = bpe.encode(raw_chunk).astype(np.uint16)
                    f_tr.write(tr_ids.tobytes())
                    n_tr_tok += int(tr_ids.shape[0])

                    c_blocks = synthesize_story_chat_blocks(batch_stories, seed=seed + batch_idx)
                    c_chunk = "\n\n".join(c_blocks) + "\n\n"
                    ctr_ids = bpe.encode(c_chunk).astype(np.uint16)
                    f_ctr.write(ctr_ids.tobytes())
                    n_ctr_tok += int(ctr_ids.shape[0])
                    batch_stories.clear()
                    batch_idx += 1
                    now = time.time()
                    if now - last_log >= 2.5:
                        pct = 100.0 * seen_kept / max(1, n_train_stories)
                        print(
                            f"         encoded {seen_kept:>9,} / {n_train_stories:,} stories ({pct:4.1f}%, {n_tr_tok / 1e6:.1f}M tok)",
                            flush=True,
                        )
                        last_log = now

            if batch_stories:
                raw_chunk = "\n\n".join(batch_stories)
                n_tr_chars += len(raw_chunk)
                tr_ids = bpe.encode(raw_chunk).astype(np.uint16)
                f_tr.write(tr_ids.tobytes())
                n_tr_tok += int(tr_ids.shape[0])
                c_blocks = synthesize_story_chat_blocks(batch_stories, seed=seed + batch_idx)
                ctr_ids = bpe.encode("\n\n".join(c_blocks)).astype(np.uint16)
                f_ctr.write(ctr_ids.tobytes())
                n_ctr_tok += int(ctr_ids.shape[0])
                batch_stories.clear()

        chat_val_text = "\n\n".join(synthesize_story_chat_blocks(val_stories, seed=seed + 1))
        n_va_tok = bpe.encode_to_memmap(val_text, val_bin)
        n_te_tok = bpe.encode_to_memmap(test_text, test_bin)
        n_cva_tok = bpe.encode_to_memmap(chat_val_text, chat_val_bin)
        cpt = float(n_tr_chars) / max(1.0, float(n_tr_tok))
        meta = {
            "corpus_tier": tier,
            "max_mb": max_mb,
            "vocab_size": bpe.vocab_size,
            "train_stories": n_train_stories,
            "val_stories": len(val_stories),
            "test_stories": len(test_stories),
            "kept_stories": kept_count,
            "dropped_leaks": dropped,
            "train_chars": n_tr_chars,
            "val_chars": len(val_text),
            "test_chars": len(test_text),
            "train_tokens": n_tr_tok,
            "val_tokens": n_va_tok,
            "test_tokens": n_te_tok,
            "chat_train_tokens": n_ctr_tok,
            "chat_val_tokens": n_cva_tok,
            "chars_per_token": cpt,
            "source_file": str(src_path),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[prep] ready in {time.time() - t0:.1f}s: {n_train_stories:,} train / {len(val_stories):,} val / "
            f"{len(test_stories):,} test stories (dropped {dropped} babytalk leaks), "
            f"V={bpe.vocab_size} ({cpt:.2f} chars/tok), {n_tr_tok:,} pretrain + {n_ctr_tok:,} chat-SFT tokens",
            flush=True,
        )
        return PreparedChatWorkspace(
            work_dir=shards_dir,
            bpe=bpe,
            train_bin=train_bin,
            val_bin=val_bin,
            test_bin=test_bin,
            chat_train_bin=chat_train_bin,
            chat_val_bin=chat_val_bin,
            train_tokens=n_tr_tok,
            val_tokens=n_va_tok,
            test_tokens=n_te_tok,
            chat_train_tokens=n_ctr_tok,
            chat_val_tokens=n_cva_tok,
            train_chars=n_tr_chars,
            val_chars=len(val_text),
            test_chars=len(test_text),
            chars_per_token=cpt,
            kept_stories=kept_count,
            dropped_leaks=dropped,
        )

    print(f"[prep] reading and filtering leaks from {src_path} ...", flush=True)
    with open(src_path, "rb") as fh:
        raw_bytes = fh.read(max_bytes) if max_bytes is not None else fh.read()
    if max_bytes is not None and len(raw_bytes) == max_bytes:
        cut = raw_bytes.rfind(b"<|endoftext|>")
        if cut != -1:
            raw_bytes = raw_bytes[:cut]
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    all_stories = split_stories(normalize_text(raw_text))
    # Only drop frozen babytalk stories when training on an external corpus (not babytalk itself)
    kept: list[str] = []
    dropped = 0
    for st in all_stories:
        if excluded and len(all_stories) > 500 and story_sha256(st) in excluded:
            dropped += 1
        else:
            kept.append(st)

    if len(kept) < 30:
        raise ValueError(f"Corpus has too few stories ({len(kept)}) after filtering")

    # Deterministic story-level train / val / test split (disjoint stories!)
    n_total = len(kept)
    n_val = min(val_stories_target, max(2, n_total // 20))
    n_test = min(test_stories_target, max(2, n_total // 20))
    n_train = n_total - n_val - n_test
    train_stories = kept[:n_train]
    val_stories = kept[n_train : n_train + n_val]
    test_stories = kept[n_train + n_val :]

    train_text = "\n\n".join(train_stories)
    val_text = "\n\n".join(val_stories)
    test_text = "\n\n".join(test_stories)

    print(
        f"[prep] synthesizing Story-Chat SFT dialogues from {len(train_stories):,} train stories ...",
        flush=True,
    )
    chat_train_blocks = synthesize_story_chat_blocks(train_stories, seed=seed)
    chat_val_blocks = synthesize_story_chat_blocks(val_stories, seed=seed + 1)
    chat_train_text = "\n\n".join(chat_train_blocks)
    chat_val_text = "\n\n".join(chat_val_blocks)

    print(
        f"[prep] learning byte-level BPE (V={vocab_size}) strictly on train split ({len(train_text):,} chars) ...",
        flush=True,
    )
    bpe_train_sample = train_text + "\n\n" + "\n\n".join(chat_train_blocks[: min(1500, len(chat_train_blocks))])
    bpe = BPETokenizer.train(bpe_train_sample, vocab_size=int(vocab_size), max_sample_chars=12_000_000)
    bpe.save(bpe_path)

    print("[prep] encoding memory-mapped uint16 token shards ...", flush=True)
    n_tr_tok = bpe.encode_to_memmap(train_text, train_bin)
    n_va_tok = bpe.encode_to_memmap(val_text, val_bin)
    n_te_tok = bpe.encode_to_memmap(test_text, test_bin)
    n_ctr_tok = bpe.encode_to_memmap(chat_train_text, chat_train_bin)
    n_cva_tok = bpe.encode_to_memmap(chat_val_text, chat_val_bin)

    cpt = float(len(train_text)) / max(1.0, float(n_tr_tok))
    meta = {
        "corpus_tier": tier,
        "max_mb": max_mb,
        "vocab_size": bpe.vocab_size,
        "train_stories": len(train_stories),
        "val_stories": len(val_stories),
        "test_stories": len(test_stories),
        "kept_stories": len(kept),
        "dropped_leaks": dropped,
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "test_chars": len(test_text),
        "train_tokens": n_tr_tok,
        "val_tokens": n_va_tok,
        "test_tokens": n_te_tok,
        "chat_train_tokens": n_ctr_tok,
        "chat_val_tokens": n_cva_tok,
        "chars_per_token": cpt,
        "source_file": str(src_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[prep] ready in {time.time() - t0:.1f}s: {len(train_stories):,} train / {len(val_stories):,} val / "
        f"{len(test_stories):,} test stories (dropped {dropped} babytalk leaks), "
        f"V={bpe.vocab_size} ({cpt:.2f} chars/tok), {n_tr_tok:,} pretrain + {n_ctr_tok:,} chat-SFT tokens",
        flush=True,
    )
    return PreparedChatWorkspace(
        work_dir=shards_dir,
        bpe=bpe,
        train_bin=train_bin,
        val_bin=val_bin,
        test_bin=test_bin,
        chat_train_bin=chat_train_bin,
        chat_val_bin=chat_val_bin,
        train_tokens=n_tr_tok,
        val_tokens=n_va_tok,
        test_tokens=n_te_tok,
        chat_train_tokens=n_ctr_tok,
        chat_val_tokens=n_cva_tok,
        train_chars=len(train_text),
        val_chars=len(val_text),
        test_chars=len(test_text),
        chars_per_token=cpt,
        kept_stories=len(kept),
        dropped_leaks=dropped,
    )


# ------------------------------------------------------------------ Independent float64/float32 NumPy forward & Exact KV-Cache Decoder

def _rmsnorm_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps)


def forward_r2_08_numpy(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    *,
    nl: int | None = None,
    dtype=np.float64,
) -> np.ndarray:
    """Exact pure-NumPy forward pass for `r2_08` (`alibi_rmsnorm_swiglu`)."""
    X_i = np.asarray(X, dtype=np.int64)
    single = X_i.ndim == 1
    if single:
        X_i = X_i[None, :]
    n_layers = (
        int(nl)
        if nl is not None
        else sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    )
    p = {k: np.asarray(v, dtype=dtype) for k, v in params.items()}
    h = p["embed0.Em"][X_i]
    L = int(X_i.shape[1])
    future = np.triu(np.ones((L, L), dtype=bool), 1)[None, None, :, :]
    pos_idx = np.arange(L, dtype=dtype)
    dist = np.maximum(pos_idx[:, None] - pos_idx[None, :], dtype(0.0))

    for b in range(n_layers):
        Wq = p[f"attn{b}.Wq"]
        Wk = p[f"attn{b}.Wk"]
        Wv = p[f"attn{b}.Wv"]
        Wo = p[f"attn{b}.Wo"]
        nh, dk, _ = Wq.shape
        inv_sqrt_dk = dtype(1.0 / math.sqrt(float(dk)))
        slopes = (2.0 ** (-8.0 * (np.arange(nh, dtype=np.float64) + 1.0) / float(nh))).astype(dtype)

        n1 = _rmsnorm_np(h)
        q = np.einsum("hkd,bid->bhik", Wq, n1)
        k = np.einsum("hkd,bjd->bhjk", Wk, n1)
        v = np.einsum("hkd,bjd->bhjk", Wv, n1)
        dots = np.einsum("bhik,bhjk->bhij", q, k) * inv_sqrt_dk
        scores = dots - slopes[None, :, None, None] * dist[None, None, :, :] - dtype(1e9) * future
        mx = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - mx)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        att = np.einsum("bhij,bhjk->bhik", probs, v)
        h = h + np.einsum("hdk,bhik->bid", Wo, att)

        n2 = _rmsnorm_np(h)
        Wg = p[f"ffn{b}.Wg"]
        bg = p[f"ffn{b}.bg"]
        Wu = p[f"ffn{b}.Wu"]
        bu = p[f"ffn{b}.bu"]
        W2 = p[f"ffn{b}.W2"]
        b2 = p[f"ffn{b}.b2"]
        ug = np.einsum("ud,bid->biu", Wg, n2) + bg
        uu = np.einsum("ud,bid->biu", Wu, n2) + bu
        act = (ug / (dtype(1.0) + np.exp(-np.clip(ug, -40.0, 40.0)))) * uu
        h = h + np.einsum("du,biu->bid", W2, act) + b2

    nf = _rmsnorm_np(h)
    logits = np.einsum("vd,bid->biv", p["out0.Wo"], nf)
    return logits[0] if single else logits


def eval_r2_08_loss_numpy(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    *,
    token_char_lengths: np.ndarray,
    start_pos: int = 0,
    batch_chunk: int = 32,
    dtype=np.float64,
) -> float:
    """Exact character-normalized cross-entropy (`nats/char`) for `r2_08`."""
    X_i = np.asarray(X, dtype=np.int64)
    Y_i = np.asarray(Y, dtype=np.int64)
    n = len(X_i)
    nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    total_tok_xent = 0.0
    for s in range(0, n, batch_chunk):
        xb = X_i[s : s + batch_chunk]
        yb = Y_i[s : s + batch_chunk, start_pos:]
        logits = forward_r2_08_numpy(params, xb, nl=nl, dtype=dtype)[:, start_pos:, :]
        mx = np.max(logits, axis=-1, keepdims=True)
        logp = logits - mx - np.log(np.sum(np.exp(logits - mx), axis=-1, keepdims=True))
        picked = np.take_along_axis(logp, yb[:, :, None], axis=-1)[..., 0]
        total_tok_xent += float((-picked).mean(axis=-1).sum())
    tok_loss = total_tok_xent / max(1, n)
    clen = np.asarray(token_char_lengths, dtype=np.float64)
    mean_cpt = float(clen[Y_i[:, start_pos:]].mean())
    return tok_loss / max(1e-12, mean_cpt)


class ALiBiSwiGLUDecoder:
    """Fast, exact KV-cached autoregressive decoder for `r2_08` (`alibi_rmsnorm_swiglu`).

    Prefills prompts with a vectorized batch pass and steps token-by-token in O(t)
    using per-layer `(K, V)` caches (~0.15 ms/token on CPU for 2.2M parameters).
    """

    def __init__(self, params: dict[str, np.ndarray], *, max_seq: int = 512, dtype=np.float32) -> None:
        self.dtype = dtype
        self.nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
        self.Em = np.ascontiguousarray(params["embed0.Em"], dtype=dtype)
        self.Wo_out = np.ascontiguousarray(params["out0.Wo"], dtype=dtype)
        self.vocab_size, self.dm = self.Em.shape
        self.nh, self.dk, _ = params["attn0.Wq"].shape
        self.inv_sqrt_dk = dtype(1.0 / math.sqrt(float(self.dk)))
        self.slopes = (
            2.0 ** (-8.0 * (np.arange(self.nh, dtype=np.float64) + 1.0) / float(self.nh))
        ).astype(dtype)

        self.Wq = [np.ascontiguousarray(params[f"attn{b}.Wq"], dtype=dtype) for b in range(self.nl)]
        self.Wk = [np.ascontiguousarray(params[f"attn{b}.Wk"], dtype=dtype) for b in range(self.nl)]
        self.Wv = [np.ascontiguousarray(params[f"attn{b}.Wv"], dtype=dtype) for b in range(self.nl)]
        self.Wo = [np.ascontiguousarray(params[f"attn{b}.Wo"], dtype=dtype) for b in range(self.nl)]

        self.Wg = [np.ascontiguousarray(params[f"ffn{b}.Wg"], dtype=dtype) for b in range(self.nl)]
        self.bg = [np.ascontiguousarray(params[f"ffn{b}.bg"], dtype=dtype) for b in range(self.nl)]
        self.Wu = [np.ascontiguousarray(params[f"ffn{b}.Wu"], dtype=dtype) for b in range(self.nl)]
        self.bu = [np.ascontiguousarray(params[f"ffn{b}.bu"], dtype=dtype) for b in range(self.nl)]
        self.W2 = [np.ascontiguousarray(params[f"ffn{b}.W2"], dtype=dtype) for b in range(self.nl)]
        self.b2 = [np.ascontiguousarray(params[f"ffn{b}.b2"], dtype=dtype) for b in range(self.nl)]

        self.max_seq = int(max_seq)
        self.k_cache = [np.zeros((self.nh, self.max_seq, self.dk), dtype=dtype) for _ in range(self.nl)]
        self.v_cache = [np.zeros((self.nh, self.max_seq, self.dk), dtype=dtype) for _ in range(self.nl)]
        self.pos = 0

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.max_seq:
            return
        new_cap = max(needed + 64, self.max_seq * 2)
        for b in range(self.nl):
            nk = np.zeros((self.nh, new_cap, self.dk), dtype=self.dtype)
            nv = np.zeros((self.nh, new_cap, self.dk), dtype=self.dtype)
            nk[:, : self.pos, :] = self.k_cache[b][:, : self.pos, :]
            nv[:, : self.pos, :] = self.v_cache[b][:, : self.pos, :]
            self.k_cache[b] = nk
            self.v_cache[b] = nv
        self.max_seq = new_cap

    def reset(self) -> None:
        self.pos = 0

    def prefill(self, token_ids: np.ndarray | list[int]) -> np.ndarray:
        """Reset cache, run vectorized causal prefill on `token_ids`, and return final-token logits `[V]`."""
        ids = np.asarray(token_ids, dtype=np.int64).ravel()
        T = int(ids.shape[0])
        if T == 0:
            raise ValueError("prefill expects at least 1 token")
        self.pos = 0
        self._ensure_capacity(T + 256)
        dt = self.dtype

        h = self.Em[ids]  # [T, DM]
        future = np.triu(np.ones((T, T), dtype=bool), 1)[None, :, :]
        p_idx = np.arange(T, dtype=dt)
        dist = np.maximum(p_idx[:, None] - p_idx[None, :], dt(0.0))

        for b in range(self.nl):
            n1 = _rmsnorm_np(h)
            q = np.einsum("hkd,id->hik", self.Wq[b], n1)
            k = np.einsum("hkd,jd->hjk", self.Wk[b], n1)
            v = np.einsum("hkd,jd->hjk", self.Wv[b], n1)
            self.k_cache[b][:, :T, :] = k
            self.v_cache[b][:, :T, :] = v

            dots = np.einsum("hik,hjk->hij", q, k) * self.inv_sqrt_dk
            scores = dots - self.slopes[:, None, None] * dist[None, :, :] - dt(1e9) * future
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            att = np.einsum("hij,hjk->hik", probs, v)
            h = h + np.einsum("hdk,hik->id", self.Wo[b], att)

            n2 = _rmsnorm_np(h)
            ug = n2 @ self.Wg[b].T + self.bg[b]
            uu = n2 @ self.Wu[b].T + self.bu[b]
            act = (ug / (dt(1.0) + np.exp(-np.clip(ug, -40.0, 40.0)))) * uu
            h = h + act @ self.W2[b].T + self.b2[b]

        self.pos = T
        nf = _rmsnorm_np(h[-1])
        return self.Wo_out @ nf

    def step_token(self, token_id: int) -> np.ndarray:
        """Append one token at `self.pos` using cached K/V and return logits `[V]`."""
        t = self.pos
        self._ensure_capacity(t + 1)
        dt = self.dtype
        h = self.Em[int(token_id)].copy()  # [DM]
        dist = np.arange(t, -1, -1, dtype=dt)  # [t+1]: t - j for j = 0..t

        for b in range(self.nl):
            n1 = _rmsnorm_np(h)
            q = np.einsum("hkd,d->hk", self.Wq[b], n1)
            k_t = np.einsum("hkd,d->hk", self.Wk[b], n1)
            v_t = np.einsum("hkd,d->hk", self.Wv[b], n1)
            self.k_cache[b][:, t, :] = k_t
            self.v_cache[b][:, t, :] = v_t

            K_slice = self.k_cache[b][:, : t + 1, :]  # [NH, t+1, DK]
            V_slice = self.v_cache[b][:, : t + 1, :]
            dots = np.einsum("hk,hjk->hj", q, K_slice) * self.inv_sqrt_dk
            scores = dots - self.slopes[:, None] * dist[None, :]
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            att = np.einsum("hj,hjk->hk", probs, V_slice)
            h = h + np.einsum("hdk,hk->d", self.Wo[b], att)

            n2 = _rmsnorm_np(h)
            ug = self.Wg[b] @ n2 + self.bg[b]
            uu = self.Wu[b] @ n2 + self.bu[b]
            act = (ug / (dt(1.0) + np.exp(-np.clip(ug, -40.0, 40.0)))) * uu
            h = h + self.W2[b] @ act + self.b2[b]

        self.pos = t + 1
        nf = _rmsnorm_np(h)
        return self.Wo_out @ nf


def sample_next_token(
    logits: np.ndarray,
    rng: np.random.Generator,
    *,
    temperature: float = 0.72,
    top_p: float = 0.90,
    top_k: int = 50,
    recent_ids: list[int] | None = None,
    repetition_penalty: float = 1.12,
) -> int:
    """Sample a single token with repetition penalty, top-k, and nucleus (`top_p`) filtering."""
    arr = np.asarray(logits, dtype=np.float64).copy()
    if recent_ids and repetition_penalty > 1.0:
        for tid in set(recent_ids[-96:]):
            if 0 <= tid < arr.shape[0]:
                if arr[tid] > 0:
                    arr[tid] /= repetition_penalty
                else:
                    arr[tid] *= repetition_penalty

    if temperature <= 1e-5:
        return int(np.argmax(arr))

    arr = arr / float(temperature)
    if top_k > 0 and top_k < arr.shape[0]:
        kth = np.partition(arr, -top_k)[-top_k]
        arr[arr < kth] = -1e30

    mx = float(np.max(arr))
    probs = np.exp(arr - mx)
    probs /= np.sum(probs)

    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        csum = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(csum, top_p, side="left")) + 1
        keep = order[: max(1, cutoff)]
        mask = np.zeros_like(probs)
        mask[keep] = probs[keep]
        probs = mask / np.sum(mask)

    return int(rng.choice(arr.shape[0], p=probs))


def generate_reply(
    decoder: ALiBiSwiGLUDecoder,
    bpe: BPETokenizer,
    prompt_text: str,
    *,
    context_limit: int,
    max_new_tokens: int = 200,
    temperature: float = 0.72,
    top_p: float = 0.90,
    top_k: int = 50,
    repetition_penalty: float = 1.12,
    stop_strings: tuple[str, ...] = STOP_STRINGS,
    strip_leading_space: bool = False,
    seed: int | None = None,
    stream_to=None,
) -> str:
    """Generate and optionally live-stream a reply while trimming stop markers cleanly."""
    rng = np.random.default_rng(seed)
    p_ids = bpe.encode(prompt_text)
    if len(p_ids) == 0:
        p_ids = bpe.encode(" ")
    # Keep prompt inside trained ALiBi horizon with headroom for the generated reply
    keep_prompt = max(16, int(context_limit) - min(int(context_limit) // 3, int(max_new_tokens) // 2))
    if len(p_ids) > keep_prompt:
        p_ids = p_ids[-keep_prompt:]

    logits = decoder.prefill(p_ids)
    gen_ids: list[int] = []
    history_ids: list[int] = [int(x) for x in p_ids]
    emitted_chars = 0
    holdback = max((len(s) for s in stop_strings), default=0) + 2

    for step_i in range(int(max_new_tokens)):
        # If total KV length exceeds 1.5x context_limit, slide window cleanly
        if decoder.pos >= int(context_limit * 1.5):
            slide_ids = history_ids[-int(context_limit) :]
            logits = decoder.prefill(slide_ids)

        nxt = sample_next_token(
            logits,
            rng,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            recent_ids=history_ids,
            repetition_penalty=repetition_penalty,
        )
        gen_ids.append(nxt)
        history_ids.append(nxt)
        raw_decoded = bpe.decode(gen_ids)
        decoded = raw_decoded.lstrip(" ") if strip_leading_space else raw_decoded

        # Check stop strings
        hit_pos: int | None = None
        for st in stop_strings:
            idx = decoded.find(st)
            if idx != -1 and (hit_pos is None or idx < hit_pos):
                hit_pos = idx
        if hit_pos is not None:
            final_txt = decoded[:hit_pos].rstrip()
            if stream_to is not None and len(final_txt) > emitted_chars:
                stream_to.write(final_txt[emitted_chars:])
                stream_to.flush()
            return final_txt

        if stream_to is not None:
            safe_end = max(0, len(decoded) - holdback)
            if safe_end > emitted_chars:
                stream_to.write(decoded[emitted_chars:safe_end])
                stream_to.flush()
                emitted_chars = safe_end

        if step_i + 1 < int(max_new_tokens):
            logits = decoder.step_token(nxt)

    raw_final = bpe.decode(gen_ids)
    final_txt = (raw_final.lstrip(" ") if strip_leading_space else raw_final).rstrip()
    for st in stop_strings:
        idx = final_txt.find(st)
        if idx != -1:
            final_txt = final_txt[:idx].rstrip()
    if stream_to is not None and len(final_txt) > emitted_chars:
        stream_to.write(final_txt[emitted_chars:])
        stream_to.flush()
    return final_txt


# ------------------------------------------------------------------ Multi-Backend Chunked WSD-3 Trainer

def detect_best_backend(requested: str = "auto", sel2metal_bin: str | None = None) -> tuple[str, str]:
    """Select the fastest available compute backend (`(backend_kind, detail_label)`).

    Priority under `--backend auto`:
      1. `sel2metal` (`metal-f32`) when Apple Silicon Metal GPU is visible
      2. `torch` when CUDA or MPS GPU is available
      3. `jax` when JAX is installed
      4. `torch` (CPU) when PyTorch is installed
      5. `sel2metal` (`cpu` / Accelerate) when `sel2metal` is installed
      6. `numpy`
    """
    req = requested.strip().lower()
    if req in ("metal-f32", "sel2metal-f32", "f32", "metal"):
        info = sel2metal_info(sel2metal_bin)
        if "no" in info["gpu"].lower():
            raise RuntimeError(
                f"Metal GPU is not visible in this process ({info['gpu']}). "
                "Run directly in your macOS terminal or pass --backend auto / cpu."
            )
        return "sel2metal", "metal-f32"
    if req in ("metal-df64", "sel2metal-df64", "df64"):
        return "sel2metal", "metal-df64"
    if req in ("sel2metal-cpu", "cpu"):
        if has_sel2metal(sel2metal_bin):
            return "sel2metal", "cpu"
        return "numpy", "numpy-cpu"
    if req == "torch":
        import torch
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        return "torch", dev
    if req == "jax":
        import jax
        return "jax", f"jax-{jax.default_backend()}"
    if req == "numpy":
        return "numpy", "numpy-cpu"
    if req != "auto":
        raise ValueError(
            f"Unknown --backend {requested!r}; expected auto, metal-f32, torch, jax, cpu, or numpy"
        )

    if has_sel2metal(sel2metal_bin):
        try:
            info = sel2metal_info(sel2metal_bin)
            if "yes" in info["gpu"].lower():
                return "sel2metal", "metal-f32"
        except Exception:
            pass

    try:
        import torch
        if torch.cuda.is_available():
            return "torch", f"cuda ({torch.cuda.get_device_name(0)})"
        if torch.backends.mps.is_available():
            return "torch", "mps"
    except ImportError:
        pass

    try:
        import jax
        return "jax", f"jax-{jax.default_backend()}"
    except ImportError:
        pass

    try:
        import torch  # noqa: F401
        return "torch", "cpu"
    except ImportError:
        pass

    if has_sel2metal(sel2metal_bin):
        return "sel2metal", "cpu"
    return "numpy", "numpy-cpu"


def wsd3_phase_and_lr(
    progress: float,
    peak_lr: float,
) -> tuple[str, str, float]:
    """Map normalized `[0, 1]` training progress to `(data_phase, stage_label, lr)`.

    Schedule:
      - `0.00 .. 0.04`: Phase 1 (`pretrain`) linear warmup `0.15 * peak_lr -> peak_lr`
      - `0.04 .. 0.64`: Phase 1 (`pretrain`) steady peak `peak_lr`
      - `0.64 .. 0.80`: Phase 1 (`pretrain`) first WSD cooldown `0.33 * peak_lr`
      - `0.80 .. 1.00`: Phase 2 (`chat_sft`) cosine SFT cooldown `0.22 * peak_lr -> 0.04 * peak_lr`
    """
    p = max(0.0, min(1.0, float(progress)))
    if p < 0.04:
        frac = p / 0.04
        return "pretrain", "P1-warmup", peak_lr * (0.15 + 0.85 * frac)
    if p < 0.64:
        return "pretrain", "P1-peak", peak_lr
    if p < 0.80:
        return "pretrain", "P1-cool", peak_lr * 0.33
    sft_prog = (p - 0.80) / 0.20
    hi = peak_lr * 0.22
    lo = peak_lr * 0.04
    lr = lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * sft_prog))
    return "chat_sft", "P2-chat-sft", lr


class _Sel2MetalChunkRunner:
    """Executes multi-step GPU/CPU Adam chunks of `bpe_alibi_rmsnorm_swiglu.sel` via `sel2metal`."""

    def __init__(
        self,
        *,
        exe: Path,
        s2m_backend: str,
        sel_path: Path,
        spec: RungSpec,
        vocab_size: int,
        clen: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        params: dict[str, np.ndarray],
        opt_m: dict[str, np.ndarray],
        opt_v: dict[str, np.ndarray],
        cur_step: int,
        seed: int,
    ) -> None:
        self.exe = exe
        self.s2m_backend = parse_sel2metal_backend_flag(s2m_backend)
        self.sel_path = sel_path
        self.spec = spec
        self.vocab_size = vocab_size
        self.clen = np.asarray(clen, dtype=np.float64)
        self.X_val = np.asarray(X_val, dtype=np.int32)
        self.Y_val = np.asarray(Y_val, dtype=np.int32)
        self.shapes = r2_08_param_shapes(spec, vocab_size)
        self.dhg = float(swiglu_hidden_dim(spec.DH))
        self.params = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
        self.opt_m = {
            k: np.array(opt_m[k], dtype=np.float64, copy=True)
            if k in opt_m
            else np.zeros(sh, dtype=np.float64)
            for k, sh in self.shapes.items()
        }
        self.opt_v = {
            k: np.array(opt_v[k], dtype=np.float64, copy=True)
            if k in opt_v
            else np.zeros(sh, dtype=np.float64)
            for k, sh in self.shapes.items()
        }
        self.cur_step = int(cur_step)
        self.seed = int(seed)
        self.chunk_idx = 0

    def run_chunk(self, stream: np.ndarray, steps: int, lr: float) -> tuple[float, float]:
        import subprocess

        steps = max(1, int(steps))
        measure_rows = min(64, max(self.spec.batch, len(self.X_val)))
        via_clause = f"adam({float(lr):.8g}, {steps}) batch {self.spec.batch} measure {measure_rows}"
        # Cap step_offset at 36,000 (where 1 - 0.999^g_step == 1.0 in IEEE-754 double)
        # and vary chunk seed deterministically so RNG skip-ahead stays O(1) over 100k+ steps.
        eff_opt_step = min(self.cur_step, 36_000)
        slice_idx = self.chunk_idx
        chunk_seed = (self.seed * 100_003) + slice_idx + (self.cur_step % 997)
        self.chunk_idx += 1

        # Rotate an 8M-token (~25 MB text) window across arbitrarily large memmap shards
        # (up to 705M+ tokens on 2.23 GB TinyStories) so chunk I/O stays < 40 ms while
        # sweeping 100% of the corpus without cycling.
        window_cap = 8_000_000
        n_stream = int(stream.shape[0])
        if n_stream > window_cap:
            stride = 6_000_000
            max_start = n_stream - window_cap
            n_windows = max(1, (max_start // stride) + 1)
            win_start = min(max_start, ((slice_idx % n_windows) * stride))
            stream_slice = np.asarray(stream[win_start : win_start + window_cap])
        else:
            stream_slice = stream

        payload = build_sel2metal_data(
            model="bpe",
            spec=self.spec,
            vocab_size=self.vocab_size,
            stream=stream_slice,
            Xte=self.X_val,
            Yte=self.Y_val,
            clen=self.clen,
            params=self.params,
            opt_m=self.opt_m,
            opt_v=self.opt_v,
            opt_step=eff_opt_step,
            max_stream_tokens=window_cap,
            eval_windows=len(self.X_val),
        )
        payload["DHG"] = np.asarray(self.dhg, dtype=np.float64)
        eval_tgts = list(EVAL_TARGETS["bpe"])
        first_pname = next(iter(self.shapes))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_npz = td_p / "chunk_in.npz"
            out_npz = td_p / "chunk_out.npz"
            np.savez(in_npz, **payload)
            proc = subprocess.run(
                [
                    str(self.exe),
                    "run",
                    str(self.sel_path),
                    "fit",
                    *eval_tgts,
                    "--data",
                    str(in_npz),
                    "--via",
                    f"fit via {via_clause}",
                    "--seed",
                    str(chunk_seed),
                    "--backend",
                    self.s2m_backend,
                    "--out",
                    str(out_npz),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"sel2metal chunk failed (exit {proc.returncode}):\n"
                    f"{(proc.stderr or proc.stdout).strip()}"
                )
            m_obj = _OBJ_RE.search(proc.stdout)
            with np.load(out_npz, allow_pickle=False) as z:
                self.params = {
                    pname: np.asarray(z[f"fit.{pname}"], dtype=np.float64).reshape(pshape)
                    for pname, pshape in self.shapes.items()
                }
                if f"fit.opt_m.{first_pname}" in z.files:
                    self.opt_m = {
                        pname: np.asarray(z[f"fit.opt_m.{pname}"], dtype=np.float64).reshape(pshape)
                        for pname, pshape in self.shapes.items()
                    }
                    self.opt_v = {
                        pname: np.asarray(z[f"fit.opt_v.{pname}"], dtype=np.float64).reshape(pshape)
                        for pname, pshape in self.shapes.items()
                    }
                val_tail = float(np.asarray(z["tail_loss"]).reshape(-1)[0])

        self.cur_step += steps
        cpt = float(self.clen[self.Y_val].mean())
        tr_tok = float(m_obj.group(1)) if m_obj else (val_tail * cpt)
        return tr_tok / max(1e-12, cpt), val_tail


class _TorchChunkRunner:
    """PyTorch (CUDA / MPS / CPU) chunk runner for `r2_08` (`alibi_rmsnorm_swiglu`),
    enabling seamless training on Linux CUDA GPU hosts (`ssh inference`) as well.
    """

    def __init__(
        self,
        *,
        spec: RungSpec,
        vocab_size: int,
        clen: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        params: dict[str, np.ndarray],
        opt_m: dict[str, np.ndarray],
        opt_v: dict[str, np.ndarray],
        cur_step: int,
        seed: int,
    ) -> None:
        import torch
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.spec = spec
        self.vocab_size = vocab_size
        self.clen = np.asarray(clen, dtype=np.float64)
        self.X_val_np = np.asarray(X_val, dtype=np.int64)
        self.Y_val_np = np.asarray(Y_val, dtype=np.int64)
        self.val_tail_cpt = float(self.clen[self.Y_val_np[:, spec.L2 :]].mean())
        self.cur_step = int(cur_step)
        self.seed = int(seed)

        dev_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(dev_str)
        self.t_params: dict[str, torch.Tensor] = {
            k: torch.tensor(np.asarray(v, dtype=np.float32), device=self.device, requires_grad=True)
            for k, v in params.items()
        }
        self.opt = torch.optim.AdamW(
            [
                {
                    "params": [t for k, t in self.t_params.items() if t.ndim >= 2],
                    "weight_decay": float(spec.weight_decay),
                },
                {
                    "params": [t for k, t in self.t_params.items() if t.ndim < 2],
                    "weight_decay": 0.0,
                },
            ],
            lr=float(spec.lr),
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        # Restore saved moments if resuming
        if opt_m and cur_step > 0:
            for k, t in self.t_params.items():
                if k in opt_m and k in opt_v:
                    self.opt.state[t] = {
                        "step": torch.tensor(float(cur_step)),
                        "exp_avg": torch.tensor(np.asarray(opt_m[k], dtype=np.float32), device=self.device),
                        "exp_avg_sq": torch.tensor(np.asarray(opt_v[k], dtype=np.float32), device=self.device),
                    }

        L = spec.L
        slopes = 2.0 ** (-8.0 * (np.arange(spec.NH, dtype=np.float32) + 1.0) / float(spec.NH))
        pos = np.arange(L, dtype=np.float32)
        dist = np.maximum(pos[:, None] - pos[None, :], 0.0)
        future = np.triu(np.ones((L, L), dtype=np.float32), 1)
        bias_np = -slopes[:, None, None] * dist[None, :, :] - 1e9 * future[None, :, :]
        self.attn_bias = torch.tensor(bias_np[None, :, :, :], device=self.device)
        self.inv_sqrt_dk = 1.0 / math.sqrt(float(spec.DK))
        self.X_val_t = torch.tensor(self.X_val_np, dtype=torch.long, device=self.device)
        self.Y_val_t = torch.tensor(self.Y_val_np, dtype=torch.long, device=self.device)
        self.use_cuda_bf16 = bool(
            self.device.type == "cuda" and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
        )
        if self.device.type == "cuda" and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    def _forward(self, X_t):
        torch = self.torch
        F = self.F
        p = self.t_params
        h = F.embedding(X_t, p["embed0.Em"])
        for b in range(self.spec.NL):
            n1 = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-5)
            q = torch.einsum("hkd,bid->bhik", p[f"attn{b}.Wq"], n1)
            k = torch.einsum("hkd,bjd->bhjk", p[f"attn{b}.Wk"], n1)
            v = torch.einsum("hkd,bjd->bhjk", p[f"attn{b}.Wv"], n1)
            scores = (torch.einsum("bhik,bhjk->bhij", q, k).float() * self.inv_sqrt_dk) + self.attn_bias
            probs = torch.softmax(scores, dim=-1).to(v.dtype)
            att = torch.einsum("bhij,bhjk->bhik", probs, v)
            h = h + torch.einsum("hdk,bhik->bid", p[f"attn{b}.Wo"], att)

            n2 = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-5)
            ug = F.linear(n2, p[f"ffn{b}.Wg"], p[f"ffn{b}.bg"])
            uu = F.linear(n2, p[f"ffn{b}.Wu"], p[f"ffn{b}.bu"])
            act = F.silu(ug) * uu
            h = h + F.linear(act, p[f"ffn{b}.W2"], p[f"ffn{b}.b2"])
        nf = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-5)
        return F.linear(nf, p["out0.Wo"]).float()

    def run_chunk(self, stream: np.ndarray, steps: int, lr: float) -> tuple[float, float]:
        import contextlib

        torch = self.torch
        F = self.F
        for pg in self.opt.param_groups:
            pg["lr"] = float(lr)

        amp_ctx = (
            (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
            if self.use_cuda_bf16
            else contextlib.nullcontext
        )
        losses: list[float] = []
        last_cpt = float(self.val_tail_cpt)
        for _ in range(max(1, int(steps))):
            self.cur_step += 1
            step_seed = (self.seed * 1_000_003) + self.cur_step
            Xb, Yb = sample_batch_64(stream, self.spec.L, self.spec.batch, step_seed)
            xt = torch.tensor(Xb, dtype=torch.long, device=self.device)
            yt = torch.tensor(Yb, dtype=torch.long, device=self.device)
            self.opt.zero_grad(set_to_none=True)
            with amp_ctx():
                logits = self._forward(xt)
                loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), yt.reshape(-1))
            loss.backward()
            if self.spec.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(list(self.t_params.values()), float(self.spec.grad_clip))
            self.opt.step()
            losses.append(float(loss.detach().cpu().item()))
            last_cpt = float(self.clen[Yb].mean())

        with torch.no_grad():
            val_tok = 0.0
            n_val = len(self.X_val_t)
            for s in range(0, n_val, 32):
                xv = self.X_val_t[s : s + 32]
                yv = self.Y_val_t[s : s + 32, self.spec.L2 :]
                lv = self._forward(xv)[:, self.spec.L2 :, :]
                ce = F.cross_entropy(lv.reshape(-1, self.vocab_size), yv.reshape(-1), reduction="none")
                val_tok += float(ce.view(len(xv), -1).mean(dim=-1).sum().cpu().item())
            val_tail = (val_tok / max(1, n_val)) / max(1e-12, self.val_tail_cpt)

        tr_char = (sum(losses[-min(8, len(losses)) :]) / min(8, len(losses))) / max(1e-12, last_cpt)
        return tr_char, val_tail

    @property
    def params(self) -> dict[str, np.ndarray]:
        return {k: t.detach().cpu().numpy().astype(np.float32) for k, t in self.t_params.items()}

    @property
    def opt_m(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, t in self.t_params.items():
            st = self.opt.state.get(t, {})
            if "exp_avg" in st:
                out[k] = st["exp_avg"].detach().cpu().numpy().astype(np.float32)
        return out

    @property
    def opt_v(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, t in self.t_params.items():
            st = self.opt.state.get(t, {})
            if "exp_avg_sq" in st:
                out[k] = st["exp_avg_sq"].detach().cpu().numpy().astype(np.float32)
        return out


class _JaxChunkRunner:
    """Compiled `jax.jit` chunk runner for `r2_08` (`alibi_rmsnorm_swiglu`)."""

    def __init__(
        self,
        *,
        spec: RungSpec,
        vocab_size: int,
        clen: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        params: dict[str, np.ndarray],
        opt_m: dict[str, np.ndarray],
        opt_v: dict[str, np.ndarray],
        cur_step: int,
        seed: int,
    ) -> None:
        import jax
        import jax.numpy as jnp

        self.jax = jax
        self.jnp = jnp
        self.spec = spec
        self.clen = np.asarray(clen, dtype=np.float64)
        self.X_val = np.asarray(X_val, dtype=np.int32)
        self.Y_val = np.asarray(Y_val, dtype=np.int32)
        self.val_tail_cpt = float(self.clen[self.Y_val[:, spec.L2 :]].mean())
        self.cur_step = int(cur_step)
        self.seed = int(seed)

        self.j_params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()}
        self.j_m = {
            k: jnp.asarray(opt_m[k], dtype=jnp.float32) if k in opt_m else jnp.zeros_like(v)
            for k, v in self.j_params.items()
        }
        self.j_v = {
            k: jnp.asarray(opt_v[k], dtype=jnp.float32) if k in opt_v else jnp.zeros_like(v)
            for k, v in self.j_params.items()
        }

        L = spec.L
        slopes = 2.0 ** (-8.0 * (np.arange(spec.NH, dtype=np.float32) + 1.0) / float(spec.NH))
        pos = np.arange(L, dtype=np.float32)
        dist = np.maximum(pos[:, None] - pos[None, :], 0.0)
        future = np.triu(np.ones((L, L), dtype=np.float32), 1)
        attn_bias = jnp.asarray((-slopes[:, None, None] * dist[None, :, :] - 1e9 * future[None, :, :])[None, ...])
        inv_sqrt_dk = 1.0 / math.sqrt(float(spec.DK))
        decay_mask = {k: (np.ndim(v) >= 2) for k, v in params.items()}

        def fwd(p, X):
            h = p["embed0.Em"][X]
            for b in range(spec.NL):
                n1 = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-5)
                q = jnp.einsum("hkd,bid->bhik", p[f"attn{b}.Wq"], n1)
                k = jnp.einsum("hkd,bjd->bhjk", p[f"attn{b}.Wk"], n1)
                v = jnp.einsum("hkd,bjd->bhjk", p[f"attn{b}.Wv"], n1)
                scores = jnp.einsum("bhik,bhjk->bhij", q, k) * inv_sqrt_dk + attn_bias
                probs = jax.nn.softmax(scores, axis=-1)
                att = jnp.einsum("bhij,bhjk->bhik", probs, v)
                h = h + jnp.einsum("hdk,bhik->bid", p[f"attn{b}.Wo"], att)

                n2 = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-5)
                ug = jnp.einsum("ud,bid->biu", p[f"ffn{b}.Wg"], n2) + p[f"ffn{b}.bg"]
                uu = jnp.einsum("ud,bid->biu", p[f"ffn{b}.Wu"], n2) + p[f"ffn{b}.bu"]
                act = jax.nn.silu(ug) * uu
                h = h + jnp.einsum("du,biu->bid", p[f"ffn{b}.W2"], act) + p[f"ffn{b}.b2"]
            nf = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-5)
            return jnp.einsum("vd,bid->biv", p["out0.Wo"], nf)

        def loss_fn(p, X, Y, start_pos: int = 0):
            logits = fwd(p, X)[:, start_pos:, :]
            logp = jax.nn.log_softmax(logits, axis=-1)
            ys = Y[:, start_pos:]
            picked = jnp.take_along_axis(logp, ys[:, :, None], axis=-1)[..., 0]
            return -jnp.mean(picked)

        vg = jax.value_and_grad(lambda p, X, Y: loss_fn(p, X, Y, 0))

        @jax.jit
        def step_fn(p, m, v, X, Y, step_f, lr_f):
            lv, grads = vg(p, X, Y)
            sq = sum(jnp.sum(g * g) for g in grads.values())
            gnorm = jnp.sqrt(sq)
            scale = jnp.where(spec.grad_clip > 0, jnp.minimum(1.0, spec.grad_clip / (gnorm + 1e-12)), 1.0)
            bc1 = 1.0 - (0.9 ** step_f)
            bc2 = 1.0 - (0.999 ** step_f)
            np_d, nm_d, nv_d = {}, {}, {}
            for k in p:
                g = grads[k] * scale
                mk = 0.9 * m[k] + 0.1 * g
                vk = 0.999 * v[k] + 0.001 * (g * g)
                nm_d[k] = mk
                nv_d[k] = vk
                upd = (mk / bc1) / (jnp.sqrt(vk / bc2) + 1e-8)
                pk = p[k] * (1.0 - lr_f * spec.weight_decay) if (spec.weight_decay > 0 and decay_mask[k]) else p[k]
                np_d[k] = pk - lr_f * upd
            return np_d, nm_d, nv_d, lv

        @jax.jit
        def eval_tail_fn(p, X, Y):
            return loss_fn(p, X, Y, spec.L2)

        self._step_fn = step_fn
        self._eval_tail_fn = eval_tail_fn

    def run_chunk(self, stream: np.ndarray, steps: int, lr: float) -> tuple[float, float]:
        jnp = self.jnp
        lr_j = jnp.asarray(float(lr), dtype=jnp.float32)
        losses: list[float] = []
        last_cpt = self.val_tail_cpt
        for _ in range(max(1, int(steps))):
            self.cur_step += 1
            step_seed = (self.seed * 1_000_003) + self.cur_step
            Xb, Yb = sample_batch_64(stream, self.spec.L, self.spec.batch, step_seed)
            self.j_params, self.j_m, self.j_v, lv = self._step_fn(
                self.j_params,
                self.j_m,
                self.j_v,
                Xb,
                Yb,
                jnp.asarray(float(self.cur_step), dtype=jnp.float32),
                lr_j,
            )
            losses.append(float(lv))
            last_cpt = float(self.clen[Yb].mean())

        val_tok = float(self._eval_tail_fn(self.j_params, self.X_val, self.Y_val))
        val_tail = val_tok / max(1e-12, self.val_tail_cpt)
        tr_char = (sum(losses[-min(8, len(losses)) :]) / min(8, len(losses))) / max(1e-12, last_cpt)
        return tr_char, val_tail

    @property
    def params(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=np.float32) for k, v in self.j_params.items()}

    @property
    def opt_m(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=np.float32) for k, v in self.j_m.items()}

    @property
    def opt_v(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=np.float32) for k, v in self.j_v.items()}


def _fmt_mmss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def draw_chat_training_curve(history: list[dict], out_png: Path, *, title: str) -> Path | None:
    """Render a 2-panel training & LR schedule summary figure if matplotlib is available."""
    if not history:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    mins = [float(h["elapsed_s"]) / 60.0 for h in history]
    tr = [float(h["train_nats_per_char"]) for h in history]
    va = [float(h["val_tail_nats_per_char"]) for h in history]
    cva = [h.get("chat_val_tail_nats_per_char") for h in history]
    lrs = [float(h["lr"]) * 1e3 for h in history]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.5, 6.2), dpi=160, gridspec_kw={"height_ratios": [2.4, 1.0]}, sharex=True
    )
    ax1.plot(mins, tr, color="#94a3b8", lw=1.4, alpha=0.85, label="Train batch loss (nats/char)")
    ax1.plot(mins, va, color="#0f766e", lw=2.2, marker="o", ms=3.2, label="Story val tail loss (nats/char)")
    cva_pts = [(m, v) for m, v in zip(mins, cva) if v is not None]
    if cva_pts:
        ax1.plot(
            [p[0] for p in cva_pts],
            [p[1] for p in cva_pts],
            color="#c2410c",
            lw=2.0,
            ls="--",
            marker="s",
            ms=3.0,
            label="Chat-SFT val tail loss (nats/char)",
        )

    # Shade Phase 2 Chat-SFT window from the start of the first SFT chunk to the end
    sft_idxs = [i for i, h in enumerate(history) if h.get("phase") == "chat_sft"]
    if sft_idxs:
        first_i = sft_idxs[0]
        sft_start = mins[first_i - 1] if first_i > 0 else 0.0
        ax1.axvspan(sft_start, max(mins), color="#ffedd5", alpha=0.45, label="Phase 2: Story-Chat SFT")
        ax2.axvspan(sft_start, max(mins), color="#ffedd5", alpha=0.45)

    ax1.set_ylabel("Cross-entropy (nats / char)")
    ax1.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.8)

    ax2.plot(mins, lrs, color="#1d4ed8", lw=1.9)
    ax2.set_ylabel("LR (x 1e-3)")
    ax2.set_xlabel("Training wall-clock time (minutes)")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


@dataclass
class ChatTrainSummary:
    ckpt_dir: Path
    preset: str
    backend: str
    step: int
    tokens_seen: int
    chars_seen: int
    elapsed_s: float
    val_tail_nats_per_char: float
    chat_val_tail_nats_per_char: float
    test_tail_nats_per_char: float
    test_tail_bpc: float
    weights_sha256: str
    interrupted: bool
    figure_path: Path | None


def train_r2_08_for_chat(
    *,
    preset_name: str = "medium",
    minutes: float = 60.0,
    max_steps: int | None = None,
    ckpt_dir: Path,
    work_dir: Path,
    explicit_input: str | Path | None = None,
    corpus_tier: str = "valid",
    max_mb: float | None = None,
    backend: str = "auto",
    sel2metal_bin: str | None = None,
    vocab_override: int | None = None,
    batch_override: int | None = None,
    lr_override: float | None = None,
    context_override: int | None = None,
    eval_windows: int = 96,
    sample_every_chunks: int = 3,
    resume: bool = True,
    seed: int = 0,
) -> tuple[ChatTrainSummary, PreparedChatWorkspace, RungSpec, dict[str, np.ndarray]]:
    """Train `r2_08` (`alibi_rmsnorm_swiglu`) for `minutes` wall-clock minutes (or `max_steps`)
    with frequent live telemetry, sample replies, atomic checkpoints, and Ctrl+C safety.
    """
    if preset_name not in CHAT_PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; choose from {sorted(CHAT_PRESETS)}")
    preset = CHAT_PRESETS[preset_name]
    vocab_target = int(vocab_override) if vocab_override is not None else preset.vocab_size
    spec = preset.to_rung_spec()
    if context_override is not None:
        spec = replace(spec, L=int(context_override))
    if batch_override is not None:
        spec = replace(spec, batch=int(batch_override))
    if lr_override is not None:
        spec = replace(spec, lr=float(lr_override))

    ws = prepare_chat_workspace(
        work_dir=work_dir,
        vocab_size=vocab_target,
        explicit_input=explicit_input,
        corpus_tier=corpus_tier,
        max_mb=max_mb,
        seed=seed,
    )
    vocab_size = ws.bpe.vocab_size
    n_params = r2_08_param_count(spec, vocab_size)

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Save self-contained 1-page .sel source & BPE tokenizer inside checkpoint dir
    sel_path = ckpt_dir / "bpe_alibi_rmsnorm_swiglu.sel"
    sel_path.write_text(render_r2_08_sel("bpe"), encoding="utf-8")
    ws.bpe.save(ckpt_dir / "bpe.json")

    backend_kind, backend_detail = detect_best_backend(backend, sel2metal_bin)

    cur_step = 0
    prior_elapsed_s = 0.0
    history: list[dict] = []
    sha = ""
    if resume and latest_checkpoint_path(ckpt_dir) is not None:
        st = load_checkpoint(ckpt_dir)
        # Verify architecture compatibility before resuming
        expected_shapes = r2_08_param_shapes(spec, vocab_size)
        if set(st.params.keys()) == set(expected_shapes.keys()) and all(
            tuple(st.params[k].shape) == expected_shapes[k] for k in expected_shapes
        ):
            params = st.params
            opt_m = st.opt_m
            opt_v = st.opt_v
            cur_step = st.step
            history = st.history
            sha = st.weights_sha256
            prior_elapsed_s = float(st.extra.get("elapsed_s", 0.0))
            print(
                f"[resume] loaded step {cur_step:,} ({_fmt_mmss(prior_elapsed_s)} prior wall time, "
                f"sha256={sha[:12]}...) from {ckpt_dir}",
                flush=True,
            )
        else:
            print(
                f"[init] existing checkpoint in {ckpt_dir} has different architecture; starting fresh",
                flush=True,
            )
            params = init_r2_08_params(spec, vocab_size, seed=seed)
            opt_m, opt_v = {}, {}
    else:
        params = init_r2_08_params(spec, vocab_size, seed=seed)
        opt_m, opt_v = {}, {}

    train_mm = ws.open_stream(ws.train_bin, ws.train_tokens)
    chat_train_mm = ws.open_stream(ws.chat_train_bin, ws.chat_train_tokens)
    val_mm = ws.open_stream(ws.val_bin, ws.val_tokens)
    chat_val_mm = ws.open_stream(ws.chat_val_bin, ws.chat_val_tokens)
    test_mm = ws.open_stream(ws.test_bin, ws.test_tokens)

    X_val, Y_val = make_eval_windows(val_mm, spec.L, max_windows=eval_windows, stride=spec.L2)
    X_cval, Y_cval = make_eval_windows(chat_val_mm, spec.L, max_windows=min(64, eval_windows), stride=spec.L2)
    X_test, Y_test = make_eval_windows(test_mm, spec.L, max_windows=max(128, eval_windows), stride=spec.L2)
    clen = ws.bpe.token_char_lengths

    if backend_kind == "sel2metal":
        exe = find_sel2metal(sel2metal_bin)
        s2m_info = sel2metal_info(exe)
        runner = _Sel2MetalChunkRunner(
            exe=exe,
            s2m_backend=backend_detail,
            sel_path=sel_path,
            spec=spec,
            vocab_size=vocab_size,
            clen=clen,
            X_val=X_val,
            Y_val=Y_val,
            params=params,
            opt_m=opt_m,
            opt_v=opt_v,
            cur_step=cur_step,
            seed=seed,
        )
        backend_banner = f"{backend_detail} ({s2m_info['gpu']})"
    elif backend_kind == "torch":
        runner = _TorchChunkRunner(
            spec=spec,
            vocab_size=vocab_size,
            clen=clen,
            X_val=X_val,
            Y_val=Y_val,
            params=params,
            opt_m=opt_m,
            opt_v=opt_v,
            cur_step=cur_step,
            seed=seed,
        )
        backend_banner = f"torch ({backend_detail})"
    elif backend_kind == "jax":
        runner = _JaxChunkRunner(
            spec=spec,
            vocab_size=vocab_size,
            clen=clen,
            X_val=X_val,
            Y_val=Y_val,
            params=params,
            opt_m=opt_m,
            opt_v=opt_v,
            cur_step=cur_step,
            seed=seed,
        )
        backend_banner = f"jax ({backend_detail})"
    else:
        raise RuntimeError(
            "Pure-NumPy training is forward-only for r2_08; install sel2metal, PyTorch, or JAX."
        )

    target_s = max(1.0, float(minutes) * 60.0)
    use_step_budget = max_steps is not None and int(max_steps) > 0
    chunk_target_s = min(32.0, max(2.0, target_s / 24.0))

    print("\n" + "=" * 86, flush=True)
    print(
        f"Training r2_08 (alibi_rmsnorm_swiglu) | preset={preset.name} | params={n_params:,} | "
        f"L={spec.L} tok (~{int(round(spec.L * ws.chars_per_token))} chars) | DM={spec.DM}, NL={spec.NL}, DHG={preset.DHG}",
        flush=True,
    )
    print(f"Backend  : {backend_banner}", flush=True)
    if use_step_budget:
        print(f"Budget   : {int(max_steps):,} total steps (batch={spec.batch}, peak_lr={spec.lr:g})", flush=True)
    else:
        print(
            f"Budget   : {minutes:g} min ({_fmt_mmss(target_s)}) wall-clock "
            f"[80% TinyStories pretrain -> 20% Story-Chat SFT cooldown] | batch={spec.batch}, peak_lr={spec.lr:g}",
            flush=True,
        )
    print(f"Checkpts : {ckpt_dir} (press Ctrl+C anytime to save & jump straight into chat)", flush=True)
    print("=" * 86 + "\n", flush=True)

    # Install graceful single-Ctrl+C handler so stopping early never loses work and opens chat
    interrupted = False
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_sigint(_signum, _frame):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            print(
                "\n[Ctrl+C] finishing current chunk, saving atomic checkpoint, and opening chat "
                "(press Ctrl+C again to abort immediately) ...",
                flush=True,
            )
        else:
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _on_sigint)

    session_t0 = time.time()
    ema_steps_per_s: float | None = None
    chunk_num = 0
    val_tail = float("nan")
    chat_val_tail = float("nan")
    sample_prompts = (
        "User: Hi! Tell me a short story about a brave little frog.\nBaby:",
        "User: Can you tell me a story about Lily and a red kite?\nBaby:",
        "User: Hello! Who are you?\nBaby:",
    )

    if not use_step_budget and prior_elapsed_s >= target_s - 0.5:
        print(
            f"[resume] checkpoint already completed {_fmt_mmss(prior_elapsed_s)} (>= target {_fmt_mmss(target_s)}); "
            "skipping directly to evaluation & chat (pass --no-resume to retrain or increase --minutes)",
            flush=True,
        )

    try:
        while not interrupted:
            now_elapsed = prior_elapsed_s + (time.time() - session_t0)
            if use_step_budget:
                assert max_steps is not None
                if runner.cur_step >= int(max_steps):
                    break
                progress = float(runner.cur_step) / float(max(1, int(max_steps)))
                rem_steps = int(max_steps) - runner.cur_step
            else:
                if now_elapsed >= target_s:
                    break
                progress = now_elapsed / target_s
                rem_steps = None

            # Decide chunk step count from live measured throughput
            if ema_steps_per_s is None:
                # Fast initial calibration probe (~1-2s)
                calib_guess = 16 if (target_s >= 30.0 and backend_detail != "cpu") else 4
                chunk_steps = min(calib_guess, rem_steps) if rem_steps is not None else calib_guess
            else:
                if use_step_budget:
                    assert rem_steps is not None and max_steps is not None
                    target_chunk = max(4, min(int(round(ema_steps_per_s * chunk_target_s)), int(max_steps) // 4 or 4))
                    chunk_steps = min(rem_steps, target_chunk)
                else:
                    rem_s = max(0.5, target_s - now_elapsed)
                    eff_s = min(chunk_target_s, rem_s)
                    chunk_steps = max(2, int(round(ema_steps_per_s * eff_s)))

            # Mid-chunk progress for smooth LR evaluation
            est_dt = (chunk_steps / ema_steps_per_s) if ema_steps_per_s else 1.5
            mid_prog = (
                (runner.cur_step + 0.5 * chunk_steps) / float(max(1, int(max_steps)))
                if use_step_budget and max_steps
                else min(1.0, (now_elapsed + 0.5 * est_dt) / target_s)
            )
            data_phase, stage_label, lr_now = wsd3_phase_and_lr(mid_prog, spec.lr)
            active_stream = chat_train_mm if data_phase == "chat_sft" else train_mm

            c_t0 = time.time()
            tr_loss, val_tail = runner.run_chunk(active_stream, chunk_steps, lr_now)
            c_dt = max(1e-6, time.time() - c_t0)
            obs_sps = chunk_steps / c_dt
            ema_steps_per_s = obs_sps if ema_steps_per_s is None else (0.35 * obs_sps + 0.65 * ema_steps_per_s)
            chunk_num += 1

            total_elapsed = prior_elapsed_s + (time.time() - session_t0)
            tokens_seen = runner.cur_step * spec.batch * spec.L
            chars_seen = int(round(tokens_seen * ws.chars_per_token))

            # Evaluate chat validation loss during Phase 2 or periodically in Phase 1
            do_chat_eval = (data_phase == "chat_sft") or (chunk_num == 1) or (chunk_num % max(1, sample_every_chunks) == 0)
            if do_chat_eval:
                chat_val_tail = eval_r2_08_loss_numpy(
                    runner.params,
                    X_cval,
                    Y_cval,
                    token_char_lengths=clen,
                    start_pos=spec.L2,
                    dtype=np.float32,
                )

            rec = {
                "chunk": chunk_num,
                "step": runner.cur_step,
                "phase": data_phase,
                "stage": stage_label,
                "lr": lr_now,
                "tokens_seen": tokens_seen,
                "chars_seen": chars_seen,
                "train_nats_per_char": tr_loss,
                "val_tail_nats_per_char": val_tail,
                "val_tail_bpc": nats_to_bpc(val_tail),
                "chat_val_tail_nats_per_char": chat_val_tail if not math.isnan(chat_val_tail) else None,
                "ms_per_step": 1000.0 * c_dt / max(1, chunk_steps),
                "elapsed_s": total_elapsed,
            }
            history.append(rec)

            extra_meta = {
                "arch": "alibi_rmsnorm_swiglu",
                "variant_id": "r2_08",
                "preset": preset.name,
                "backend": backend_banner,
                "vocab_size": vocab_size,
                "chars_per_token": ws.chars_per_token,
                "L": spec.L,
                "DM": spec.DM,
                "NH": spec.NH,
                "DK": spec.DK,
                "DH": spec.DH,
                "DHG": preset.DHG,
                "NL": spec.NL,
                "batch": spec.batch,
                "peak_lr": spec.lr,
                "elapsed_s": total_elapsed,
                "shards_dir": str(ws.work_dir),
                "val_tail_nats_per_char": val_tail,
                "chat_val_tail_nats_per_char": chat_val_tail if not math.isnan(chat_val_tail) else None,
            }
            _, sha = save_checkpoint(
                ckpt_dir,
                rung=spec.name,
                step=runner.cur_step,
                chars_seen=chars_seen,
                seed=seed,
                params=runner.params,
                opt_m=runner.opt_m,
                opt_v=runner.opt_v,
                history=history,
                extra=extra_meta,
                keep_last=3,
            )

            if use_step_budget and max_steps:
                rem_st = max(0, int(max_steps) - runner.cur_step)
                eta_s = rem_st / max(1e-6, ema_steps_per_s)
                clock_str = f"step {runner.cur_step:>6,}/{int(max_steps):,} | ETA {_fmt_mmss(eta_s)}"
            else:
                eta_s = max(0.0, target_s - total_elapsed)
                clock_str = f"{_fmt_mmss(total_elapsed)} / {_fmt_mmss(target_s)} | ETA {_fmt_mmss(eta_s)}"

            cval_str = f" | chat_val={chat_val_tail:.4f}" if not math.isnan(chat_val_tail) else ""
            passes_done = float(chars_seen) / max(1.0, float(ws.train_chars))
            print(
                f"[{clock_str}] step {runner.cur_step:>7,} | {stage_label:<11} lr={lr_now:.2e} | "
                f"train={tr_loss:.4f} | val={val_tail:.4f} nats/c ({nats_to_bpc(val_tail):.3f} bpc)"
                f"{cval_str} | {chars_seen / 1e6:5.1f}M ch ({passes_done:.2f}x) | {rec['ms_per_step']:.1f} ms/st",
                flush=True,
            )

            if sample_every_chunks > 0 and (chunk_num % sample_every_chunks == 0):
                dec = ALiBiSwiGLUDecoder(runner.params, max_seq=spec.L * 2)
                sp = sample_prompts[(chunk_num // sample_every_chunks - 1) % len(sample_prompts)]
                preview = generate_reply(
                    dec,
                    ws.bpe,
                    sp,
                    context_limit=spec.L,
                    max_new_tokens=56,
                    temperature=0.70,
                    top_p=0.90,
                    seed=seed + chunk_num,
                )
                one_line = " ".join(preview.split())[:155]
                q_line = sp.splitlines()[0]
                print(f"      sample | {q_line} -> Baby: {one_line}", flush=True)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)

    final_params = runner.params
    total_elapsed = prior_elapsed_s + (time.time() - session_t0)
    tokens_seen = runner.cur_step * spec.batch * spec.L
    chars_seen = int(round(tokens_seen * ws.chars_per_token))

    # Final untouched test evaluation in float64 NumPy referee
    print("\n[eval] scoring untouched test split in independent float64 NumPy referee ...", flush=True)
    test_tail_f64 = eval_r2_08_loss_numpy(
        final_params,
        X_test,
        Y_test,
        token_char_lengths=clen,
        start_pos=spec.L2,
        dtype=np.float64,
    )
    if math.isnan(val_tail):
        val_tail = eval_r2_08_loss_numpy(
            final_params, X_val, Y_val, token_char_lengths=clen, start_pos=spec.L2, dtype=np.float64
        )
    chat_val_tail = eval_r2_08_loss_numpy(
        final_params, X_cval, Y_cval, token_char_lengths=clen, start_pos=spec.L2, dtype=np.float32
    )

    fig_path = draw_chat_training_curve(
        history,
        ckpt_dir / "training_curve.png",
        title=(
            f"r2_08 (ALiBi + RMSNorm + SwiGLU, {n_params:,} params, L={spec.L}) — "
            f"test={test_tail_f64:.4f} nats/char ({nats_to_bpc(test_tail_f64):.3f} bpc)"
        ),
    )

    # Persist final test receipt into latest checkpoint metadata
    final_extra = {
        "arch": "alibi_rmsnorm_swiglu",
        "variant_id": "r2_08",
        "preset": preset.name,
        "backend": backend_banner,
        "vocab_size": vocab_size,
        "chars_per_token": ws.chars_per_token,
        "L": spec.L,
        "DM": spec.DM,
        "NH": spec.NH,
        "DK": spec.DK,
        "DH": spec.DH,
        "DHG": preset.DHG,
        "NL": spec.NL,
        "batch": spec.batch,
        "peak_lr": spec.lr,
        "elapsed_s": total_elapsed,
        "shards_dir": str(ws.work_dir),
        "val_tail_nats_per_char": val_tail,
        "chat_val_tail_nats_per_char": chat_val_tail,
        "test_tail_nats_per_char": test_tail_f64,
        "test_tail_bpc": nats_to_bpc(test_tail_f64),
    }
    _, sha = save_checkpoint(
        ckpt_dir,
        rung=spec.name,
        step=runner.cur_step,
        chars_seen=chars_seen,
        seed=seed,
        params=final_params,
        opt_m=runner.opt_m,
        opt_v=runner.opt_v,
        history=history,
        extra=final_extra,
        keep_last=3,
    )
    (ckpt_dir / "summary.json").write_text(
        json.dumps(
            {
                "step": runner.cur_step,
                "tokens_seen": tokens_seen,
                "chars_seen": chars_seen,
                "elapsed_s": total_elapsed,
                "weights_sha256": sha,
                "figure": str(fig_path) if fig_path else None,
                **final_extra,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"[done] step={runner.cur_step:,} ({chars_seen / 1e6:.1f}M chars in {_fmt_mmss(total_elapsed)}) | "
        f"val={val_tail:.4f} | chat_val={chat_val_tail:.4f} | "
        f"untouched test={test_tail_f64:.4f} nats/char ({nats_to_bpc(test_tail_f64):.4f} bpc)",
        flush=True,
    )
    if fig_path is not None:
        print(f"[plot] saved training curve -> {fig_path}", flush=True)
    print(f"[ckpt] saved checkpoint -> {ckpt_dir} (re-open anytime with --chat-only --ckpt {ckpt_dir})", flush=True)

    summary = ChatTrainSummary(
        ckpt_dir=ckpt_dir,
        preset=preset.name,
        backend=backend_banner,
        step=runner.cur_step,
        tokens_seen=tokens_seen,
        chars_seen=chars_seen,
        elapsed_s=total_elapsed,
        val_tail_nats_per_char=val_tail,
        chat_val_tail_nats_per_char=chat_val_tail,
        test_tail_nats_per_char=test_tail_f64,
        test_tail_bpc=nats_to_bpc(test_tail_f64),
        weights_sha256=sha,
        interrupted=interrupted,
        figure_path=fig_path,
    )
    return summary, ws, spec, final_params


# ------------------------------------------------------------------ Interactive Streaming Chat REPL

def load_chat_bundle(
    ckpt_dir: Path,
    *,
    bpe_override: Path | None = None,
) -> tuple[dict[str, np.ndarray], BPETokenizer, dict]:
    """Load `(params, bpe, metadata)` from a trained `r2_08` chat checkpoint directory."""
    ckpt_dir = Path(ckpt_dir)
    st = load_checkpoint(ckpt_dir)
    bpe_candidates = []
    if bpe_override is not None:
        bpe_candidates.append(Path(bpe_override))
    bpe_candidates.append(ckpt_dir / "bpe.json")
    if "shards_dir" in st.extra:
        bpe_candidates.append(Path(st.extra["shards_dir"]) / "bpe.json")

    bpe_path = next((p for p in bpe_candidates if p.exists()), None)
    if bpe_path is None:
        raise FileNotFoundError(
            f"Could not locate bpe.json for checkpoint {ckpt_dir}; pass --bpe /path/to/bpe.json"
        )
    bpe = BPETokenizer.load(bpe_path)
    info = {
        "step": st.step,
        "chars_seen": st.chars_seen,
        "weights_sha256": st.weights_sha256,
        **st.extra,
    }
    return st.params, bpe, info


def run_chat_repl(
    params: dict[str, np.ndarray],
    bpe: BPETokenizer,
    *,
    context_tokens: int = 192,
    meta: dict | None = None,
    temperature: float = 0.72,
    top_p: float = 0.90,
    repetition_penalty: float = 1.12,
    max_new_tokens: int = 220,
    train_corpus: str | None = None,
    in_stream=None,
    out_stream=None,
) -> None:
    """Interactive terminal chat loop with live token streaming and slash commands."""
    from .provenance import (
        flatten_training_whitespace,
        format_provenance_terminal,
        trace_text_provenance,
    )

    inp = sys.stdin if in_stream is None else in_stream
    out = sys.stdout if out_stream is None else out_stream
    decoder = ALiBiSwiGLUDecoder(params, max_seq=max(512, context_tokens * 3))
    n_params = int(sum(v.size for v in params.values()))
    meta = meta or {}

    step_s = f"step {meta['step']:,}" if "step" in meta else "loaded weights"
    loss_s = (
        f", test={meta['test_tail_nats_per_char']:.4f} nats/c ({meta['test_tail_bpc']:.3f} bpc)"
        if "test_tail_nats_per_char" in meta
        else ""
    )

    out.write("\n" + "=" * 78 + "\n")
    out.write(f"Baby Chat (r2_08: ALiBi + RMSNorm + SwiGLU | {n_params:,} params | {step_s}{loss_s})\n")
    out.write(
        "Commands: /reset | /trace (highlight verbatim train spans) | /raw <prompt> | "
        "/temp <T> | /top_p <P> | /rep <R> | /tokens <N> | /quit\n"
    )
    out.write(
        "Try: \"Hi! Who are you?\", \"Tell me a story about a brave little frog.\", "
        "or \"What happened next?\"\n"
    )
    out.write("=" * 78 + "\n\n")
    out.flush()

    turns: list[tuple[str, str]] = []
    last_generated: str = ""
    cached_corpus: str | None = flatten_training_whitespace(train_corpus) if train_corpus is not None else None
    count_cache: dict[str, int] = {}
    cur_temp = float(temperature)
    cur_top_p = float(top_p)
    cur_rep = float(repetition_penalty)
    cur_max_tok = int(max_new_tokens)

    def _get_trace_corpus() -> str | None:
        nonlocal cached_corpus
        if cached_corpus is not None:
            return cached_corpus
        shards_dir = meta.get("shards_dir")
        if not shards_dir:
            return None
        tr_bin = Path(shards_dir) / "train.u16.bin"
        if not tr_bin.exists():
            return None
        out.write(f"[trace] loading training shard {tr_bin} ...\n")
        out.flush()
        raw_txt = bpe.decode(np.fromfile(tr_bin, dtype=np.uint16))
        cached_corpus = flatten_training_whitespace(raw_txt)
        return cached_corpus

    while True:
        out.write("You > ")
        out.flush()
        line = inp.readline()
        if not line:
            out.write("\nBye!\n")
            out.flush()
            break
        msg = line.strip()
        if not msg:
            continue

        if msg.startswith("/"):
            parts = msg.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("/quit", "/exit", "/q"):
                out.write("Bye!\n")
                out.flush()
                break
            if cmd == "/reset":
                turns.clear()
                decoder.reset()
                out.write("[chat history cleared]\n\n")
                out.flush()
                continue
            if cmd == "/help":
                out.write(
                    "  /reset        Clear multi-turn conversation history\n"
                    "  /trace [txt]  Decompose last reply (or [txt]) into exact verbatim training spans\n"
                    "  /raw <text>   Complete raw text without User:/Baby: chat framing\n"
                    f"  /temp <val>   Set temperature (current: {cur_temp:.2f})\n"
                    f"  /top_p <val>  Set nucleus top_p (current: {cur_top_p:.2f})\n"
                    f"  /rep <val>    Set repetition penalty (current: {cur_rep:.2f})\n"
                    f"  /tokens <int> Set max reply tokens (current: {cur_max_tok})\n"
                    "  /quit         Exit chat\n\n"
                )
                out.flush()
                continue
            if cmd == "/trace":
                target_txt = arg or last_generated
                if not target_txt:
                    out.write("[trace] no reply generated yet (chat first or pass /trace <text>)\n\n")
                    out.flush()
                    continue
                corp = _get_trace_corpus()
                if corp is None:
                    out.write("[trace] training shard train.u16.bin not found in checkpoint metadata\n\n")
                    out.flush()
                    continue
                rep = trace_text_provenance(target_txt, corp, count_cache=count_cache)
                out.write(format_provenance_terminal(rep) + "\n\n")
                out.flush()
                continue
            if cmd == "/temp" and arg:
                cur_temp = max(0.0, float(arg))
                out.write(f"[temperature = {cur_temp:.2f}]\n\n")
                out.flush()
                continue
            if cmd == "/top_p" and arg:
                cur_top_p = min(1.0, max(0.05, float(arg)))
                out.write(f"[top_p = {cur_top_p:.2f}]\n\n")
                out.flush()
                continue
            if cmd == "/rep" and arg:
                cur_rep = max(1.0, float(arg))
                out.write(f"[repetition_penalty = {cur_rep:.2f}]\n\n")
                out.flush()
                continue
            if cmd == "/tokens" and arg:
                cur_max_tok = max(8, int(arg))
                out.write(f"[max_new_tokens = {cur_max_tok}]\n\n")
                out.flush()
                continue
            if cmd == "/raw":
                raw_prompt = arg or "Once upon a time, "
                out.write(f"{raw_prompt}")
                out.flush()
                raw_gen = generate_reply(
                    decoder,
                    bpe,
                    raw_prompt,
                    context_limit=context_tokens,
                    max_new_tokens=cur_max_tok,
                    temperature=cur_temp,
                    top_p=cur_top_p,
                    repetition_penalty=cur_rep,
                    stop_strings=(CHAT_END_TAG,),
                    stream_to=out,
                )
                last_generated = (raw_prompt + raw_gen).strip()
                out.write("\n\n")
                out.flush()
                continue

        # Assemble rolling multi-turn prompt that fits inside context_tokens.
        # End on `Baby:` (no trailing space) so GPT-2 BPE merges the leading space
        # onto the first predicted word token (`" Once"`, `" Hi"`) identically to SFT.
        cur_turn_suffix = f"User: {msg}\nBaby:"
        suffix_toks = len(bpe.encode(cur_turn_suffix))
        budget = max(0, int(context_tokens) - suffix_toks - min(64, cur_max_tok // 3))
        kept_blocks: list[str] = []
        used = 0
        for u_prev, b_prev in reversed(turns):
            blk = f"User: {u_prev}\nBaby: {b_prev}\n"
            btoks = len(bpe.encode(blk))
            if used + btoks > budget:
                break
            kept_blocks.append(blk)
            used += btoks
        kept_blocks.reverse()
        full_prompt = "".join(kept_blocks) + cur_turn_suffix

        out.write("Baby > ")
        out.flush()
        try:
            reply = generate_reply(
                decoder,
                bpe,
                full_prompt,
                context_limit=context_tokens,
                max_new_tokens=cur_max_tok,
                temperature=cur_temp,
                top_p=cur_top_p,
                repetition_penalty=cur_rep,
                stop_strings=STOP_STRINGS,
                strip_leading_space=True,
                stream_to=out,
            )
        except KeyboardInterrupt:
            out.write(" [stopped]\n\n")
            out.flush()
            continue

        clean_reply = reply.strip()
        out.write("\n\n")
        out.flush()
        if clean_reply:
            last_generated = clean_reply
            turns.append((msg, clean_reply))
            if len(turns) > 8:
                turns = turns[-8:]
