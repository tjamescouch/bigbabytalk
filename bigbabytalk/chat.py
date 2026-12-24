"""1-hour training + interactive streaming REPL harness for `bigbabytalk`'s top
prototyping variant (`r2_08`: `alibi_rmsnorm_swiglu` + 3-stage WSD schedule).

Key capabilities:
  1. Auto-downloads and SHA-256 verifies raw prose corpora (`TinyStoriesV2-GPT4`)
     or 100%-human dialogue/Q&A corpora (`OpenAssistant/oasst2`, `SimpleWiki` +
     `databricks-dolly-15k`), splits into disjoint `train` / `val` / `test` sets,
     and trains a byte-level BPE tokenizer strictly on `train`.
  2. Uses `User:` / `Baby:` chat SFT **only** when the dataset natively contains
     dialogue turns (`oasst2`, `simplewiki`, or custom `--input` dialogue files)
     — zero synthetic chat wrappers or pre-canned responses on raw story corpora.
  3. Trains the 1-page Selection Calculus `alibi_rmsnorm_swiglu` (`.sel`) model
     across native Apple Silicon Metal (`sel2metal --backend metal-f32`),
     PyTorch (`cuda` / `mps` / `cpu`), JAX (`jit`), and `sel2metal` CPU.
  4. Launches an exact KV-cached incremental float32 streaming REPL (`Prompt >`
     raw completion for prose checkpoints, `You >` / `Baby >` chat for
     dialogue-trained checkpoints) with `/trace` verbatim provenance inspection.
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
from .checkpoint import (
    best_checkpoint_path,
    latest_checkpoint_path,
    load_checkpoint,
    save_best_checkpoint,
    save_checkpoint,
)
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
from .reference import bootstrap_char_loss_interval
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
    "standard_ebooks": {
        "filename": "standard_ebooks_drama_v1.jsonl",
        "url": "https://standardebooks.org/subjects/drama",
        "sha256": None,
        "bytes": 18_000_000,
        "label": "Standard Ebooks Drama prose plays (100% human public-domain dialogue, CC0-1.0)",
    },
    "standard_ebooks_all": {
        "filename": "standard_ebooks_drama_v1.jsonl",
        "url": "https://standardebooks.org/subjects/drama",
        "sha256": None,
        "bytes": 18_000_000,
        "label": "Standard Ebooks Drama prose + verse plays (100% human public-domain dialogue, CC0-1.0)",
    },
}

CHAT_END_TAG = "<|end|>"
STOP_STRINGS: tuple[str, ...] = (CHAT_END_TAG, "\nUser:", "\nYou:")

_OBJ_RE = re.compile(r"objective:\s*([-+0-9.eE]+)")


class _ChunkInterrupted(Exception):
    """Raised when an in-flight child `sel2metal` chunk receives `SIGINT` (`Ctrl+C`)."""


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
        summary="12.2M-param high-compute preset (L=256 BPE tokens, ~26.5 GB Metal peak)",
    ),
    "xxlarge": ChatPreset(
        name="xxlarge",
        L=256,
        DM=512,
        NH=8,
        DK=64,
        DH=2048,
        NL=8,
        vocab_size=4096,
        batch=24,
        peak_lr=1.5e-3,
        grad_clip=1.0,
        weight_decay=0.01,
        summary="29.4M-param fast multi-pass preset (L=256, V=4096, B=24, ~37.6 GB Metal peak)",
    ),
    "ultra": ChatPreset(
        name="ultra",
        L=256,
        DM=640,
        NH=10,
        DK=64,
        DH=2560,
        NL=10,
        vocab_size=4096,
        batch=16,
        peak_lr=1.1e-3,
        grad_clip=1.0,
        weight_decay=0.01,
        summary="54.4M-param deep 10-layer preset (L=256, V=4096, B=16, ~42.0 GB Metal peak)",
    ),
    "max": ChatPreset(
        name="max",
        L=256,
        DM=768,
        NH=12,
        DK=64,
        DH=3072,
        NL=9,
        vocab_size=4096,
        batch=16,
        peak_lr=8.5e-4,
        grad_clip=1.0,
        weight_decay=0.01,
        summary="70.0M-param comfortable 96 GiB M3 Ultra ceiling (L=256, V=4096, B=16, ~47.4 GB Metal peak)",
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


# ------------------------------------------------------------------ Corpus download & token sharding

def normalize_corpus_tier(corpus_tier: str = "valid") -> str:
    key = (corpus_tier or "valid").strip().lower()
    if key == "full":
        return "train"
    if key == "instruct":
        return "simplewiki"
    if key in ("plays", "drama"):
        return "standard_ebooks"
    if key == "plays_all":
        return "standard_ebooks_all"
    if key not in CORPUS_TIERS:
        raise ValueError(
            f"Unknown --corpus {corpus_tier!r}; expected 'valid', 'train', 'full', "
            f"'oasst2', 'simplewiki', 'standard_ebooks' ('plays'), or 'standard_ebooks_all' ('plays_all')"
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


def _has_native_chat_turns(text: str) -> bool:
    """Return True only when `text` natively contains `User:` and `Baby:` dialogue turns."""
    sample = text[:250_000]
    return bool(
        re.search(r"(?:^|\n)User:\s+\S", sample)
        and re.search(r"(?:^|\n)Baby:\s+\S", sample)
    )


@dataclass
class PreparedChatWorkspace:
    work_dir: Path
    bpe: BPETokenizer
    train_bin: Path
    val_bin: Path
    test_bin: Path
    chat_train_bin: Path | None
    chat_val_bin: Path | None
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
    has_chat_sft: bool = False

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


def _stratified_train_val_test_split(
    items: list,
    length_fn,
    n_val: int,
    n_test: int,
    rng: np.random.Generator,
) -> tuple[list, list, list]:
    """Partition whole documents/plays/trees into disjoint `(train, val, test)` splits
    stratified by character/token length so `val` and `test` have matched size and
    length distributions without breaking whole-document isolation.
    """
    n = len(items)
    n_val = max(0, min(int(n_val), n // 3))
    n_test = max(0, min(int(n_test), n // 3))
    if n_val == 0 and n_test == 0:
        perm = rng.permutation(n)
        return [items[int(i)] for i in perm], [], []

    indexed = sorted(enumerate(items), key=lambda pair: (length_fn(pair[1]), pair[0]))
    ordered = [it for _, it in indexed]
    n_strata = max(1, min(n_val, n_test) if (n_val > 0 and n_test > 0) else max(n_val, n_test))

    tr_out: list = []
    va_out: list = []
    te_out: list = []
    for s_idx in range(n_strata):
        lo = (s_idx * n) // n_strata
        hi = ((s_idx + 1) * n) // n_strata
        bucket = ordered[lo:hi]
        b_perm = rng.permutation(len(bucket))
        shuffled = [bucket[int(i)] for i in b_perm]
        cur = 0
        if len(va_out) < n_val and cur < len(shuffled):
            va_out.append(shuffled[cur])
            cur += 1
        if len(te_out) < n_test and cur < len(shuffled):
            te_out.append(shuffled[cur])
            cur += 1
        tr_out.extend(shuffled[cur:])

    if len(va_out) < n_val or len(te_out) < n_test:
        rem_perm = rng.permutation(len(tr_out))
        tr_shuf = [tr_out[int(i)] for i in rem_perm]
        need_v = n_val - len(va_out)
        need_t = n_test - len(te_out)
        va_out.extend(tr_shuf[:need_v])
        te_out.extend(tr_shuf[need_v : need_v + need_t])
        tr_out = tr_shuf[need_v + need_t :]
    else:
        tr_perm = rng.permutation(len(tr_out))
        tr_out = [tr_out[int(i)] for i in tr_perm]

    va_perm = rng.permutation(len(va_out))
    te_perm = rng.permutation(len(te_out))
    va_out = [va_out[int(i)] for i in va_perm]
    te_out = [te_out[int(i)] for i in te_perm]
    return tr_out, va_out, te_out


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
    """Prepare or reload cached leak-free `train`, `val`, `test` (and native `chat_sft` when
    supported by the dataset) uint16 shards.

    Chat SFT shards are created strictly for datasets with real dialogue turns
    (`oasst2`, `simplewiki`, or custom `--input` files containing `User:` / `Baby:` turns).
    Plain prose/story corpora (`valid`, `train`, `full` TinyStories) train purely on raw text
    with zero synthetic dialogue wrapping.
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
    is_builtin_prose = (explicit_input is None) and (tier in ("valid", "train"))

    if meta_path.exists() and bpe_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        has_chat_cached = (
            False
            if is_builtin_prose
            else bool(meta.get("has_chat_sft", int(meta.get("chat_train_tokens", 0)) > 0))
        )
        req_files = ["train.u16.bin", "val.u16.bin", "test.u16.bin"]
        if has_chat_cached:
            req_files.extend(["chat_train.u16.bin", "chat_val.u16.bin"])
        if all((shards_dir / fn).exists() for fn in req_files):
            bpe = BPETokenizer.load(bpe_path)
            return PreparedChatWorkspace(
                work_dir=shards_dir,
                bpe=bpe,
                train_bin=shards_dir / "train.u16.bin",
                val_bin=shards_dir / "val.u16.bin",
                test_bin=shards_dir / "test.u16.bin",
                chat_train_bin=(shards_dir / "chat_train.u16.bin") if has_chat_cached else None,
                chat_val_bin=(shards_dir / "chat_val.u16.bin") if has_chat_cached else None,
                train_tokens=int(meta["train_tokens"]),
                val_tokens=int(meta["val_tokens"]),
                test_tokens=int(meta["test_tokens"]),
                chat_train_tokens=int(meta.get("chat_train_tokens", 0)) if has_chat_cached else 0,
                chat_val_tokens=int(meta.get("chat_val_tokens", 0)) if has_chat_cached else 0,
                train_chars=int(meta["train_chars"]),
                val_chars=int(meta["val_chars"]),
                test_chars=int(meta["test_chars"]),
                chars_per_token=float(meta["chars_per_token"]),
                kept_stories=int(meta["kept_stories"]),
                dropped_leaks=int(meta["dropped_leaks"]),
                has_chat_sft=has_chat_cached,
            )

    t0 = time.time()
    shards_dir.mkdir(parents=True, exist_ok=True)
    train_bin = shards_dir / "train.u16.bin"
    val_bin = shards_dir / "val.u16.bin"
    test_bin = shards_dir / "test.u16.bin"
    chat_train_bin = shards_dir / "chat_train.u16.bin"
    chat_val_bin = shards_dir / "chat_val.u16.bin"

    if explicit_input is None and tier in ("standard_ebooks", "standard_ebooks_all"):
        from .instruct_corpora import INSTRUCT_LICENSE_SPECS, ensure_instruct_raw_files
        from .standard_ebooks import extract_play_dialogue_blocks, load_cached_se_plays

        raw_files = ensure_instruct_raw_files(tier, max_mb=max_mb)
        lic_spec = INSTRUCT_LICENSE_SPECS[tier]
        se_jsonl = raw_files["standard_ebooks"]
        print(f"[prep] loading CC0-verified Standard Ebooks plays from {se_jsonl} ...", flush=True)
        plays = load_cached_se_plays(se_jsonl)
        prose_only = tier == "standard_ebooks"

        # Filter to plays yielding >= 1 dialogue block under the chosen prose/verse mode
        usable_plays = []
        play_sft_map: dict[int, list[str]] = {}
        for p in plays:
            pre_b, sft_b = extract_play_dialogue_blocks(p, prose_only=prose_only, augment_perspective=False)
            if pre_b and sft_b:
                usable_plays.append(p)
                play_sft_map[id(p)] = sft_b
        if len(usable_plays) < 6:
            raise ValueError(f"Too few usable CC0 plays ({len(usable_plays)}) in {se_jsonl}")

        rng = np.random.default_rng(seed)
        n_hold_p = max(1, min(8, len(usable_plays) // 14))
        _archaic_toks = {
            "thou", "thee", "thy", "thine", "hath", "doth", "art", "hast", "shalt", "wilt", "dost"
        }

        def _play_strat_key(play_rec) -> tuple[int, int]:
            blocks = play_sft_map[id(play_rec)]
            total_c = sum(len(b) for b in blocks)
            sample_words = " ".join(blocks[:24]).lower().split()
            archaic_rate = (
                sum(1 for w in sample_words if w.strip(".,;:!?\"'()") in _archaic_toks)
                / max(1, len(sample_words))
            )
            era_bucket = 2 if archaic_rate >= 0.004 else (1 if archaic_rate > 0.0 else 0)
            return (era_bucket, total_c)

        tr_plays, va_plays, te_plays = _stratified_train_val_test_split(
            usable_plays,
            _play_strat_key,
            n_hold_p,
            n_hold_p,
            rng,
        )

        tr_pre_blocks: list[str] = []
        tr_sft_blocks: list[str] = []
        for p in tr_plays:
            pb, sb = extract_play_dialogue_blocks(p, prose_only=prose_only, augment_perspective=True)
            tr_pre_blocks.extend(pb)
            tr_sft_blocks.extend(sb)
        rng.shuffle(tr_pre_blocks)
        rng.shuffle(tr_sft_blocks)

        va_sft_blocks: list[str] = []
        for p in va_plays:
            _, sb = extract_play_dialogue_blocks(p, prose_only=prose_only, augment_perspective=False)
            va_sft_blocks.extend(sb)

        te_sft_blocks: list[str] = []
        for p in te_plays:
            _, sb = extract_play_dialogue_blocks(p, prose_only=prose_only, augment_perspective=False)
            te_sft_blocks.extend(sb)

        train_text = "\n\n".join(tr_pre_blocks)
        chat_train_text = "\n\n".join(tr_sft_blocks)
        val_text = "\n\n".join(va_sft_blocks)
        test_text = "\n\n".join(te_sft_blocks)
        if max_mb is not None and float(max_mb) > 0:
            cap_chars = int(round(float(max_mb) * 1_000_000))
            if len(train_text) > cap_chars:
                cut = train_text.rfind(CHAT_END_TAG, 0, cap_chars)
                if cut != -1:
                    train_text = train_text[: cut + len(CHAT_END_TAG)]

        bpe = BPETokenizer.train(train_text, vocab_size=int(vocab_size), max_sample_chars=12_000_000)
        bpe.save(bpe_path)
        n_tr_tok = bpe.encode_to_memmap(train_text, train_bin)
        n_va_tok = bpe.encode_to_memmap(val_text, val_bin)
        n_te_tok = bpe.encode_to_memmap(test_text, test_bin)
        n_ctr_tok = bpe.encode_to_memmap(chat_train_text, chat_train_bin)
        n_cva_tok = bpe.encode_to_memmap(val_text, chat_val_bin)
        n_tr_chars = len(train_text)
        n_va_chars = len(val_text)
        n_te_chars = len(test_text)
        cpt = float(n_tr_chars) / max(1.0, float(n_tr_tok))
        kept_total = len(tr_pre_blocks) + len(va_sft_blocks) + len(te_sft_blocks)

        meta = {
            "corpus_tier": tier,
            "prose_only": prose_only,
            "max_mb": max_mb,
            "vocab_size": bpe.vocab_size,
            "has_chat_sft": True,
            "license": lic_spec["license"],
            "share_alike": lic_spec["share_alike"],
            "human_authored": lic_spec["human_authored"],
            "llm_distilled": lic_spec["llm_distilled"],
            "attribution": lic_spec["attribution"],
            "upstream_urls": lic_spec["urls"],
            "train_plays": len(tr_plays),
            "val_plays": len(va_plays),
            "test_plays": len(te_plays),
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
            "source_file": str(se_jsonl),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[prep] ready in {time.time() - t0:.1f}s ({tier}, license={lic_spec['license']}): "
            f"{len(tr_plays)} train / {len(va_plays)} val / {len(te_plays)} test CC0 plays "
            f"({kept_total:,} dialogue blocks), V={bpe.vocab_size} ({cpt:.2f} chars/tok), "
            f"{n_tr_tok:,} pretrain + {n_ctr_tok:,} multi-turn SFT tokens",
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
            has_chat_sft=True,
        )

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
        n_val_t = min(val_stories_target, max(2, len(bundles) // 20))
        n_test_t = min(test_stories_target, max(2, len(bundles) // 20))
        tr_bundles, va_bundles, te_bundles = _stratified_train_val_test_split(
            bundles,
            lambda b: len(b.primary_dialogue),
            n_val_t,
            n_test_t,
            rng,
        )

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
            d_val = min(200, max(2, len(dolly_blocks) // 25)) if len(dolly_blocks) >= 10 else 0
            d_test = min(200, max(2, len(dolly_blocks) // 25)) if len(dolly_blocks) >= 10 else 0
            d_tr, d_va, d_te = _stratified_train_val_test_split(
                dolly_blocks,
                len,
                d_val,
                d_test,
                rng,
            )

            sft_tr_all = chat_tr_blocks + d_tr
            rng.shuffle(sft_tr_all)
            chat_va_all = chat_va_blocks + d_va
            chat_te_all = te_blocks + d_te

            max_wiki_bytes = int(round(float(max_mb) * 1_000_000)) if (max_mb is not None and float(max_mb) > 0) else None
            print(f"[prep] streaming plain-English articles from {raw_files['simplewiki']} ...", flush=True)
            wiki_hold_pool: list[str] = []
            bpe_wiki_sample: list[str] = []
            bpe_wiki_chars = 0
            for art in iter_simplewiki_articles_bz2(raw_files["simplewiki"], max_text_bytes=max_wiki_bytes):
                title_key = art.split("\n", 1)[0].encode("utf-8", errors="ignore")
                bucket_byte = hashlib.sha256(title_key).digest()[0]
                if len(wiki_hold_pool) < 400 and bucket_byte < 8:
                    wiki_hold_pool.append(art)
                elif bpe_wiki_chars < 6_000_000:
                    bpe_wiki_sample.append(art)
                    bpe_wiki_chars += len(art) + 2
                if bpe_wiki_chars >= 6_000_000 and len(wiki_hold_pool) >= 400:
                    break
            n_wiki_each = len(wiki_hold_pool) // 2
            _, wiki_val_hold, wiki_test_hold = _stratified_train_val_test_split(
                wiki_hold_pool[: 2 * n_wiki_each],
                len,
                n_wiki_each,
                n_wiki_each,
                rng,
            )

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
            "has_chat_sft": True,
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
            has_chat_sft=True,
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

        bpe_sample_txt = "\n\n".join(bpe_sample_stories)
        native_chat = (explicit_input is not None) and _has_native_chat_turns(bpe_sample_txt)
        print(
            f"[prep] learning byte-level BPE (V={vocab_size}) on {bpe_sample_chars:,}-char strided train sample ...",
            flush=True,
        )
        bpe = BPETokenizer.train(bpe_sample_txt, vocab_size=int(vocab_size), max_sample_chars=12_000_000)
        bpe.save(bpe_path)

        print(
            f"[prep] pass 2/2: streaming {n_train_stories:,} train items -> uint16 token shard ...",
            flush=True,
        )
        n_tr_tok = 0
        n_tr_chars = 0
        batch_stories: list[str] = []
        seen_kept = 0
        last_log = time.time()
        with open(train_bin, "wb") as f_tr:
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
                    batch_stories.clear()
                    now = time.time()
                    if now - last_log >= 2.5:
                        pct = 100.0 * seen_kept / max(1, n_train_stories)
                        print(
                            f"         encoded {seen_kept:>9,} / {n_train_stories:,} items ({pct:4.1f}%, {n_tr_tok / 1e6:.1f}M tok)",
                            flush=True,
                        )
                        last_log = now

            if batch_stories:
                raw_chunk = "\n\n".join(batch_stories)
                n_tr_chars += len(raw_chunk)
                tr_ids = bpe.encode(raw_chunk).astype(np.uint16)
                f_tr.write(tr_ids.tobytes())
                n_tr_tok += int(tr_ids.shape[0])
                batch_stories.clear()

        n_va_tok = bpe.encode_to_memmap(val_text, val_bin)
        n_te_tok = bpe.encode_to_memmap(test_text, test_bin)
        if native_chat:
            import shutil

            shutil.copyfile(train_bin, chat_train_bin)
            shutil.copyfile(val_bin, chat_val_bin)
            n_ctr_tok = n_tr_tok
            n_cva_tok = n_va_tok
        else:
            n_ctr_tok = 0
            n_cva_tok = 0

        cpt = float(n_tr_chars) / max(1.0, float(n_tr_tok))
        meta = {
            "corpus_tier": tier,
            "max_mb": max_mb,
            "vocab_size": bpe.vocab_size,
            "has_chat_sft": native_chat,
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
            f"{len(test_stories):,} test items (dropped {dropped} babytalk leaks), "
            f"V={bpe.vocab_size} ({cpt:.2f} chars/tok), {n_tr_tok:,} tokens (chat_sft={native_chat})",
            flush=True,
        )
        return PreparedChatWorkspace(
            work_dir=shards_dir,
            bpe=bpe,
            train_bin=train_bin,
            val_bin=val_bin,
            test_bin=test_bin,
            chat_train_bin=chat_train_bin if native_chat else None,
            chat_val_bin=chat_val_bin if native_chat else None,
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
            has_chat_sft=native_chat,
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
    native_chat = (explicit_input is not None) and _has_native_chat_turns(train_text)

    print(
        f"[prep] learning byte-level BPE (V={vocab_size}) strictly on train split ({len(train_text):,} chars) ...",
        flush=True,
    )
    bpe = BPETokenizer.train(train_text, vocab_size=int(vocab_size), max_sample_chars=12_000_000)
    bpe.save(bpe_path)

    print("[prep] encoding memory-mapped uint16 token shards ...", flush=True)
    n_tr_tok = bpe.encode_to_memmap(train_text, train_bin)
    n_va_tok = bpe.encode_to_memmap(val_text, val_bin)
    n_te_tok = bpe.encode_to_memmap(test_text, test_bin)
    if native_chat:
        n_ctr_tok = bpe.encode_to_memmap(train_text, chat_train_bin)
        n_cva_tok = bpe.encode_to_memmap(val_text, chat_val_bin)
    else:
        n_ctr_tok = 0
        n_cva_tok = 0

    cpt = float(len(train_text)) / max(1.0, float(n_tr_tok))
    meta = {
        "corpus_tier": tier,
        "max_mb": max_mb,
        "vocab_size": bpe.vocab_size,
        "has_chat_sft": native_chat,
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
        f"{len(test_stories):,} test items (dropped {dropped} babytalk leaks), "
        f"V={bpe.vocab_size} ({cpt:.2f} chars/tok), {n_tr_tok:,} tokens (chat_sft={native_chat})",
        flush=True,
    )
    return PreparedChatWorkspace(
        work_dir=shards_dir,
        bpe=bpe,
        train_bin=train_bin,
        val_bin=val_bin,
        test_bin=test_bin,
        chat_train_bin=chat_train_bin if native_chat else None,
        chat_val_bin=chat_val_bin if native_chat else None,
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
        has_chat_sft=native_chat,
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
    """Exact pure-NumPy forward pass for `r2_08` (`alibi_rmsnorm_swiglu`).

    Uses 2D BLAS `@` (`matmul`) projections rather than multi-index `np.einsum` so
    NumPy dispatches directly to multi-threaded Apple Accelerate AMX (`sgemm`/`dgemm`)
    — ~70x faster on 30M-70M models while bit-exact to 1e-14 in float64.
    """
    X_i = np.asarray(X, dtype=np.int64)
    single = X_i.ndim == 1
    if single:
        X_i = X_i[None, :]
    n_layers = (
        int(nl)
        if nl is not None
        else sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    )
    Em = np.asarray(params["embed0.Em"], dtype=dtype)
    h = Em[X_i]
    B_sz, L, DM = h.shape
    future = np.triu(np.ones((L, L), dtype=bool), 1)[None, None, :, :]
    pos_idx = np.arange(L, dtype=dtype)
    dist = np.maximum(pos_idx[:, None] - pos_idx[None, :], dtype(0.0))

    for b in range(n_layers):
        Wq = np.asarray(params[f"attn{b}.Wq"], dtype=dtype)
        Wk = np.asarray(params[f"attn{b}.Wk"], dtype=dtype)
        Wv = np.asarray(params[f"attn{b}.Wv"], dtype=dtype)
        Wo = np.asarray(params[f"attn{b}.Wo"], dtype=dtype)
        nh, dk, _ = Wq.shape
        inv_sqrt_dk = dtype(1.0 / math.sqrt(float(dk)))
        slopes = (2.0 ** (-8.0 * (np.arange(nh, dtype=np.float64) + 1.0) / float(nh))).astype(dtype)

        n1_2d = _rmsnorm_np(h).reshape(B_sz * L, DM)
        q = (n1_2d @ Wq.reshape(nh * dk, DM).T).reshape(B_sz, L, nh, dk).transpose(0, 2, 1, 3)
        k = (n1_2d @ Wk.reshape(nh * dk, DM).T).reshape(B_sz, L, nh, dk).transpose(0, 2, 1, 3)
        v = (n1_2d @ Wv.reshape(nh * dk, DM).T).reshape(B_sz, L, nh, dk).transpose(0, 2, 1, 3)
        dots = (q @ k.transpose(0, 1, 3, 2)) * inv_sqrt_dk
        scores = dots - slopes[None, :, None, None] * dist[None, None, :, :] - dtype(1e9) * future
        mx = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - mx)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        att_2d = (probs @ v).transpose(0, 2, 1, 3).reshape(B_sz * L, nh * dk)
        wo_2d = Wo.transpose(1, 0, 2).reshape(DM, nh * dk)
        h = h + (att_2d @ wo_2d.T).reshape(B_sz, L, DM)

        n2_2d = _rmsnorm_np(h).reshape(B_sz * L, DM)
        Wg = np.asarray(params[f"ffn{b}.Wg"], dtype=dtype)
        bg = np.asarray(params[f"ffn{b}.bg"], dtype=dtype)
        Wu = np.asarray(params[f"ffn{b}.Wu"], dtype=dtype)
        bu = np.asarray(params[f"ffn{b}.bu"], dtype=dtype)
        W2 = np.asarray(params[f"ffn{b}.W2"], dtype=dtype)
        b2 = np.asarray(params[f"ffn{b}.b2"], dtype=dtype)
        ug = n2_2d @ Wg.T + bg
        uu = n2_2d @ Wu.T + bu
        act = (ug / (dtype(1.0) + np.exp(-np.clip(ug, -40.0, 40.0)))) * uu
        h = h + (act @ W2.T).reshape(B_sz, L, DM) + b2

    nf_2d = _rmsnorm_np(h).reshape(B_sz * L, DM)
    Wo_out = np.asarray(params["out0.Wo"], dtype=dtype)
    logits = (nf_2d @ Wo_out.T).reshape(B_sz, L, Wo_out.shape[0])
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


def eval_r2_08_loss_with_ci(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    *,
    token_char_lengths: np.ndarray,
    start_pos: int = 0,
    batch_chunk: int = 32,
    dtype=np.float64,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float | int]:
    """Evaluate character-normalized cross-entropy (`nats/char`) for `r2_08` together
    with a ratio-of-sums bootstrap confidence interval over evaluation windows `(X, Y)`.
    """
    X_i = np.asarray(X, dtype=np.int64)
    Y_i = np.asarray(Y, dtype=np.int64)
    n = len(X_i)
    nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    clen = np.asarray(token_char_lengths, dtype=np.float64)
    win_nats_parts: list[np.ndarray] = []
    win_chars_parts: list[np.ndarray] = []
    for s in range(0, n, batch_chunk):
        xb = X_i[s : s + batch_chunk]
        yb = Y_i[s : s + batch_chunk, start_pos:]
        logits = forward_r2_08_numpy(params, xb, nl=nl, dtype=dtype)[:, start_pos:, :]
        mx = np.max(logits, axis=-1, keepdims=True)
        logp = logits - mx - np.log(np.sum(np.exp(logits - mx), axis=-1, keepdims=True))
        picked = np.take_along_axis(logp, yb[:, :, None], axis=-1)[..., 0]
        win_nats_parts.append(np.sum(-picked, axis=-1, dtype=np.float64))
        win_chars_parts.append(np.sum(clen[yb], axis=-1, dtype=np.float64))
    wn = np.concatenate(win_nats_parts)
    wc = np.concatenate(win_chars_parts)
    pt, lo, hi = bootstrap_char_loss_interval(wn, wc, n_boot=n_boot, ci=ci, seed=seed)
    return {
        "nats_per_char": pt,
        "ci_lo": lo,
        "ci_hi": hi,
        "n_windows": int(len(wn)),
    }


class ALiBiSwiGLUDecoder:
    """Fast, exact KV-cached autoregressive decoder for `r2_08` (`alibi_rmsnorm_swiglu`).

    Prefills prompts with a vectorized BLAS batch pass and steps token-by-token in O(t)
    using per-layer `(K, V)` caches.
    """

    def __init__(self, params: dict[str, np.ndarray], *, max_seq: int = 512, dtype=np.float32) -> None:
        self.dtype = dtype
        self.nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
        self.Em = np.ascontiguousarray(params["embed0.Em"], dtype=dtype)
        self.Wo_out = np.ascontiguousarray(params["out0.Wo"], dtype=dtype)
        self.vocab_size, self.dm = self.Em.shape
        self.nh, self.dk, _ = params["attn0.Wq"].shape
        self.hd = self.nh * self.dk
        self.inv_sqrt_dk = dtype(1.0 / math.sqrt(float(self.dk)))
        self.slopes = (
            2.0 ** (-8.0 * (np.arange(self.nh, dtype=np.float64) + 1.0) / float(self.nh))
        ).astype(dtype)

        self.Wq_2d = [
            np.ascontiguousarray(np.asarray(params[f"attn{b}.Wq"], dtype=dtype).reshape(self.hd, self.dm))
            for b in range(self.nl)
        ]
        self.Wk_2d = [
            np.ascontiguousarray(np.asarray(params[f"attn{b}.Wk"], dtype=dtype).reshape(self.hd, self.dm))
            for b in range(self.nl)
        ]
        self.Wv_2d = [
            np.ascontiguousarray(np.asarray(params[f"attn{b}.Wv"], dtype=dtype).reshape(self.hd, self.dm))
            for b in range(self.nl)
        ]
        self.Wo_2d = [
            np.ascontiguousarray(
                np.asarray(params[f"attn{b}.Wo"], dtype=dtype).transpose(1, 0, 2).reshape(self.dm, self.hd)
            )
            for b in range(self.nl)
        ]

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

    def update_params(self, params: dict[str, np.ndarray]) -> None:
        """Hot-swap updated `r2_08` weights into the decoder after an online RL step."""
        dt = self.dtype
        self.Em = np.ascontiguousarray(params["embed0.Em"], dtype=dt)
        self.Wo_out = np.ascontiguousarray(params["out0.Wo"], dtype=dt)
        for b in range(self.nl):
            self.Wq_2d[b] = np.ascontiguousarray(
                np.asarray(params[f"attn{b}.Wq"], dtype=dt).reshape(self.hd, self.dm)
            )
            self.Wk_2d[b] = np.ascontiguousarray(
                np.asarray(params[f"attn{b}.Wk"], dtype=dt).reshape(self.hd, self.dm)
            )
            self.Wv_2d[b] = np.ascontiguousarray(
                np.asarray(params[f"attn{b}.Wv"], dtype=dt).reshape(self.hd, self.dm)
            )
            self.Wo_2d[b] = np.ascontiguousarray(
                np.asarray(params[f"attn{b}.Wo"], dtype=dt).transpose(1, 0, 2).reshape(self.dm, self.hd)
            )
            self.Wg[b] = np.ascontiguousarray(params[f"ffn{b}.Wg"], dtype=dt)
            self.bg[b] = np.ascontiguousarray(params[f"ffn{b}.bg"], dtype=dt)
            self.Wu[b] = np.ascontiguousarray(params[f"ffn{b}.Wu"], dtype=dt)
            self.bu[b] = np.ascontiguousarray(params[f"ffn{b}.bu"], dtype=dt)
            self.W2[b] = np.ascontiguousarray(params[f"ffn{b}.W2"], dtype=dt)
            self.b2[b] = np.ascontiguousarray(params[f"ffn{b}.b2"], dtype=dt)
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
            q = (n1 @ self.Wq_2d[b].T).reshape(T, self.nh, self.dk).transpose(1, 0, 2)
            k = (n1 @ self.Wk_2d[b].T).reshape(T, self.nh, self.dk).transpose(1, 0, 2)
            v = (n1 @ self.Wv_2d[b].T).reshape(T, self.nh, self.dk).transpose(1, 0, 2)
            self.k_cache[b][:, :T, :] = k
            self.v_cache[b][:, :T, :] = v

            dots = (q @ k.transpose(0, 2, 1)) * self.inv_sqrt_dk
            scores = dots - self.slopes[:, None, None] * dist[None, :, :] - dt(1e9) * future
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            att = (probs @ v).transpose(1, 0, 2).reshape(T, self.hd)
            h = h + att @ self.Wo_2d[b].T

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
            q = (self.Wq_2d[b] @ n1).reshape(self.nh, self.dk)
            k_t = (self.Wk_2d[b] @ n1).reshape(self.nh, self.dk)
            v_t = (self.Wv_2d[b] @ n1).reshape(self.nh, self.dk)
            self.k_cache[b][:, t, :] = k_t
            self.v_cache[b][:, t, :] = v_t

            K_slice = self.k_cache[b][:, : t + 1, :]  # [NH, t+1, DK]
            V_slice = self.v_cache[b][:, : t + 1, :]
            dots = (K_slice @ q[:, :, None])[..., 0] * self.inv_sqrt_dk
            scores = dots - self.slopes[:, None] * dist[None, :]
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            att = (probs[:, None, :] @ V_slice).reshape(self.hd)
            h = h + self.Wo_2d[b] @ att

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
        metal_line = info.get("metal_gpu") or info.get("gpu", "")
        if "no" in metal_line.lower():
            raise RuntimeError(
                f"Metal GPU is not visible in this process ({metal_line}). "
                "Run directly in your macOS terminal or pass --backend auto / cpu."
            )
        return "sel2metal", "metal-f32"
    if req in ("metal-df64", "sel2metal-df64", "df64"):
        return "sel2metal", "metal-df64"
    if req in ("cuda-tc", "sel2metal-cuda-tc", "cuda-tensorcore"):
        info = sel2metal_info(sel2metal_bin)
        cuda_line = info.get("cuda_gpu") or info.get("gpu", "")
        if "yes" not in cuda_line.lower():
            raise RuntimeError(
                f"CUDA GPU is not visible in this sel2metal build ({cuda_line or info.get('gpu', '')}). "
                "Build sel2metal with `make CUDA=1` on a CUDA GPU host or pass --backend auto / cpu."
            )
        return "sel2metal", "cuda-tc"
    if req in ("cuda-f32", "sel2metal-cuda-f32", "cuda"):
        info = sel2metal_info(sel2metal_bin)
        cuda_line = info.get("cuda_gpu") or info.get("gpu", "")
        if "yes" not in cuda_line.lower():
            raise RuntimeError(
                f"CUDA GPU is not visible in this sel2metal build ({cuda_line or info.get('gpu', '')}). "
                "Build sel2metal with `make CUDA=1` on a CUDA GPU host or pass --backend auto / cpu."
            )
        return "sel2metal", "cuda-f32"
    if req in ("cuda-df64", "sel2metal-cuda-df64"):
        return "sel2metal", "cuda-df64"
    if req in ("cuda-f64", "sel2metal-cuda-f64"):
        return "sel2metal", "cuda-f64"
    if req == "sel2metal-cpu":
        find_sel2metal(sel2metal_bin)
        return "sel2metal", "cpu"
    if req == "cpu":
        if has_sel2metal(sel2metal_bin):
            return "sel2metal", "cpu"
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
            f"Unknown --backend {requested!r}; expected auto, metal-f32, cuda-f32, torch, jax, cpu, or numpy"
        )

    if has_sel2metal(sel2metal_bin):
        try:
            info = sel2metal_info(sel2metal_bin)
            if "yes" in info.get("metal_gpu", "").lower():
                return "sel2metal", "metal-f32"
            if "yes" in info.get("cuda_gpu", "").lower():
                return "sel2metal", "cuda-f32"
            if "yes" in info.get("gpu", "").lower():
                return "sel2metal", ("cuda-f32" if "cuda" in info["gpu"].lower() else "metal-f32")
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
    *,
    has_chat_sft: bool = True,
) -> tuple[str, str, float]:
    """Map normalized `[0, 1]` training progress to `(data_phase, stage_label, lr)`.

    Schedule:
      - `0.00 .. 0.04`: Phase 1 (`pretrain`) linear warmup `0.15 * peak_lr -> peak_lr`
      - `0.04 .. 0.64`: Phase 1 (`pretrain`) steady peak `peak_lr`
      - `0.64 .. 0.80`: Phase 1 (`pretrain`) first WSD cooldown `0.33 * peak_lr`
      - `0.80 .. 1.00`: cosine cooldown `0.22 * peak_lr -> 0.04 * peak_lr`
        (`chat_sft` / `P2-chat-sft` when `has_chat_sft=True`, else `pretrain` / `P1-cosine`)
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
    if has_chat_sft:
        return "chat_sft", "P2-chat-sft", lr
    return "pretrain", "P1-cosine", lr


# `sel2metal` writes uncompressed `<f8` `.npz` outputs using 32-bit ZIP offsets
# (`2^32 = 4.29 GB`, i.e. ~178.9M params across `params + opt_m + opt_v`).
# Enforce a hard 150M-parameter ceiling so chunk serialization can never overflow uint32.
SEL2METAL_NPZ_MAX_PARAMS = 150_000_000
DEFAULT_SEL2METAL_MAX_RAM_FRACTION = 0.55


def detect_system_ram_bytes() -> int | None:
    """Detect physical system RAM in bytes on macOS (`sysctl hw.memsize`) or POSIX."""
    if sys.platform == "darwin":
        import subprocess

        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=True,
            )
            val = int(proc.stdout.strip())
            if val > 0:
                return val
        except Exception:
            pass
    try:
        page_sz = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_sz > 0 and phys_pages > 0:
            return page_sz * phys_pages
    except (AttributeError, ValueError, OSError):
        pass
    return None


def sel2metal_gpu_eval_windows(n_params: int, batch: int, requested_eval_windows: int) -> int:
    """Bound in-shader `Xte`/`Yte` windows on >=10M models so static SSA `MTLBuffer`
    allocation for `tail_loss` never exceeds training (`fit`) memory.
    """
    req = max(2, int(requested_eval_windows))
    if int(n_params) >= 10_000_000:
        return max(2, min(req, max(4, int(batch))))
    return req


def estimate_sel2metal_memory_gb(
    spec: RungSpec,
    vocab_size: int,
    *,
    eval_windows: int | None = None,
    precision: str = "f32",
) -> dict[str, float]:
    """Estimate static `MTLBuffer` + C++ host memory (in decimal GB, `1e9` bytes)
    for `sel2metal` running `r2_08` (`alibi_rmsnorm_swiglu`).

    Calibrated directly against `sel2metal ir` SSA tensor allocations (`< 0.35 GB`
    error across `4.2M`..`70.0M` parameter configurations).
    """
    n_params = r2_08_param_count(spec, vocab_size)
    dhg = float(swiglu_hidden_dim(spec.DH))
    elem_bytes = 8.0 if "df64" in precision.lower() else 4.0

    b = float(spec.batch)
    l = float(spec.L)
    nl = float(spec.NL)
    nh = float(spec.NH)
    dm = float(spec.DM)
    v = float(vocab_size)
    n = float(n_params)

    fit_mtl_gb = (elem_bytes * 1e-9) * (
        25.66 * nl * b * nh * l * l
        + 60.65 * nl * b * l * (dm + dhg)
        + 7.47 * b * l * v
        + 15.42 * n
    )
    ev_req = 96 if eval_windows is None else int(eval_windows)
    ev_w = float(sel2metal_gpu_eval_windows(n_params, spec.batch, ev_req))
    eval_mtl_gb = (elem_bytes * 1e-9) * (
        9.95 * nl * ev_w * nh * l * l
        + 21.80 * nl * ev_w * l * (dm + dhg)
        + 3.10 * ev_w * l * v
        + 1.05 * n
    )
    # Host C++ `double` buffers (`x`, `m`, `v`, `grad`, unflattened `ExecutionInputs`) + Python f32 state
    host_gb = 80e-9 * n
    peak_gb = max(fit_mtl_gb, eval_mtl_gb) + host_gb
    return {
        "params": float(n_params),
        "eval_windows_gpu": ev_w,
        "fit_mtl_gb": fit_mtl_gb,
        "eval_mtl_gb": eval_mtl_gb,
        "host_gb": host_gb,
        "peak_gb": peak_gb,
    }


def clamp_spec_for_sel2metal_safety(
    spec: RungSpec,
    vocab_size: int,
    *,
    eval_windows: int = 96,
    precision: str = "f32",
    max_ram_fraction: float = DEFAULT_SEL2METAL_MAX_RAM_FRACTION,
    system_ram_bytes: int | None = None,
) -> tuple[RungSpec, dict[str, float], list[str]]:
    """Enforce pre-flight 32-bit `.npz` and unified-memory safety ceilings for `sel2metal`.

    Automatically steps down `spec.batch` if estimated peak memory exceeds
    `max_ram_fraction` of physical RAM (default `55%`, staying comfortably below
    macOS's ~75% IOGPU wired-memory ceiling so WindowServer never stalls or panics).
    Raises `MemoryError` or `ValueError` before allocating any GPU buffers if even
    `batch=2` cannot fit safely.
    """
    notes: list[str] = []
    n_params = r2_08_param_count(spec, vocab_size)
    if n_params > SEL2METAL_NPZ_MAX_PARAMS:
        raise ValueError(
            f"Model has {n_params:,} parameters, exceeding sel2metal's safe 32-bit .npz "
            f"archive ceiling ({SEL2METAL_NPZ_MAX_PARAMS:,} params / 4.29 GB uint32 limit). "
            "Reduce DM/NL or use --backend torch."
        )

    ram_bytes = system_ram_bytes if system_ram_bytes is not None else detect_system_ram_bytes()
    est = estimate_sel2metal_memory_gb(
        spec, vocab_size, eval_windows=eval_windows, precision=precision
    )
    if ram_bytes is None or ram_bytes <= 0:
        return spec, est, notes

    frac = min(0.80, max(0.15, float(max_ram_fraction)))
    ram_gb = float(ram_bytes) / 1e9
    ram_gib = float(ram_bytes) / float(1024 ** 3)
    budget_gb = ram_gb * frac
    est["system_ram_gb"] = ram_gb
    est["system_ram_gib"] = ram_gib
    est["budget_gb"] = budget_gb

    if est["peak_gb"] <= budget_gb:
        return spec, est, notes

    orig_batch = spec.batch
    orig_peak = est["peak_gb"]
    cand_spec = spec
    cand_est = est
    for new_b in range(orig_batch - 2, 1, -2):
        trial_spec = replace(spec, batch=new_b)
        trial_est = estimate_sel2metal_memory_gb(
            trial_spec, vocab_size, eval_windows=eval_windows, precision=precision
        )
        trial_est["system_ram_gb"] = ram_gb
        trial_est["system_ram_gib"] = ram_gib
        trial_est["budget_gb"] = budget_gb
        cand_spec, cand_est = trial_spec, trial_est
        if trial_est["peak_gb"] <= budget_gb:
            notes.append(
                f"auto-clamped batch {orig_batch} -> {new_b} to keep sel2metal peak "
                f"{trial_est['peak_gb']:.1f} GB within {frac * 100:.0f}% safety budget "
                f"({budget_gb:.1f} GB of {ram_gib:.0f} GiB RAM; requested batch={orig_batch} needed {orig_peak:.1f} GB)"
            )
            return cand_spec, cand_est, notes

    if cand_spec.batch != 2:
        cand_spec = replace(spec, batch=2)
        cand_est = estimate_sel2metal_memory_gb(
            cand_spec, vocab_size, eval_windows=eval_windows, precision=precision
        )
        cand_est["system_ram_gb"] = ram_gb
        cand_est["system_ram_gib"] = ram_gib
        cand_est["budget_gb"] = budget_gb
        if cand_est["peak_gb"] <= budget_gb:
            notes.append(
                f"auto-clamped batch {orig_batch} -> 2 to keep sel2metal peak "
                f"{cand_est['peak_gb']:.1f} GB within {budget_gb:.1f} GB safety budget"
            )
            return cand_spec, cand_est, notes

    raise MemoryError(
        f"Refusing unsafe sel2metal Metal allocation: even at batch=2, estimated peak "
        f"({cand_est['peak_gb']:.1f} GB) exceeds {frac * 100:.0f}% safety budget "
        f"({budget_gb:.1f} GB on {ram_gib:.0f} GiB unified RAM). "
        "Lower --preset / --context or increase --max-ram-frac if intentional."
    )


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
        self.shapes = r2_08_param_shapes(spec, vocab_size)
        self.n_params = int(sum(math.prod(sh) for sh in self.shapes.values()))
        self.dhg = float(swiglu_hidden_dim(spec.DH))

        X_v = np.asarray(X_val, dtype=np.int32)
        Y_v = np.asarray(Y_val, dtype=np.int32)
        if self.s2m_backend.startswith(("metal", "cuda")):
            ev_cap = sel2metal_gpu_eval_windows(self.n_params, spec.batch, len(X_v))
            if len(X_v) > ev_cap:
                idx = np.linspace(0, len(X_v) - 1, ev_cap, dtype=np.int64)
                X_v = np.ascontiguousarray(X_v[idx])
                Y_v = np.ascontiguousarray(Y_v[idx])
        self.X_val = X_v
        self.Y_val = Y_v

        # Keep Python/checkpoint tensors in float32 under metal-f32 / cuda-f32 (sel2metal's npz reader
        # natively parses `<f4`), halving host RAM, /tmp chunk_in.npz, and checkpoint sizes
        # while preserving exact float64 state for cpu, metal-df64, cuda-df64, and cuda-f64 parity tests.
        st_dt = np.float32 if self.s2m_backend in ("metal-f32", "cuda-f32", "cuda-tc") else np.float64
        self.state_dtype = st_dt
        self.params = {k: np.array(v, dtype=st_dt, copy=True) for k, v in params.items()}
        self.opt_m = {
            k: np.array(opt_m[k], dtype=st_dt, copy=True)
            if k in opt_m
            else np.zeros(sh, dtype=st_dt)
            for k, sh in self.shapes.items()
        }
        self.opt_v = {
            k: np.array(opt_v[k], dtype=st_dt, copy=True)
            if k in opt_v
            else np.zeros(sh, dtype=st_dt)
            for k, sh in self.shapes.items()
        }
        self.cur_step = int(cur_step)
        self.seed = int(seed)
        self.chunk_idx = 0

    def run_chunk(self, stream: np.ndarray, steps: int, lr: float) -> tuple[float, float]:
        import subprocess

        steps = max(1, int(steps))
        measure_rows = (
            self.spec.batch
            if self.n_params >= 10_000_000
            else min(64, max(self.spec.batch, len(self.X_val)))
        )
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
            opt_weight_decay=self.spec.weight_decay,
            opt_grad_clip=self.spec.grad_clip,
            max_stream_tokens=window_cap,
            eval_windows=len(self.X_val),
        )
        payload["DHG"] = np.asarray(self.dhg, dtype=np.float64)
        # Run only `tail_loss` (the sole metric consumed per chunk) instead of all 4 BPE
        # eval targets, avoiding 3 redundant Metal shader compiles & 3x 17 GB buffer allocations.
        eval_tgts = ("tail_loss",)
        first_pname = next(iter(self.shapes))
        st_dt = self.state_dtype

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
            sigint_num = int(signal.SIGINT)
            if proc.returncode in (-sigint_num, 128 + sigint_num):
                raise _ChunkInterrupted()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"sel2metal chunk failed (exit {proc.returncode}):\n"
                    f"{(proc.stderr or proc.stdout).strip()}"
                )
            m_obj = _OBJ_RE.search(proc.stdout)
            with np.load(out_npz, allow_pickle=False) as z:
                self.params = {
                    pname: np.asarray(z[f"fit.{pname}"], dtype=st_dt).reshape(pshape)
                    for pname, pshape in self.shapes.items()
                }
                if f"fit.opt_m.{first_pname}" in z.files:
                    self.opt_m = {
                        pname: np.asarray(z[f"fit.opt_m.{pname}"], dtype=st_dt).reshape(pshape)
                        for pname, pshape in self.shapes.items()
                    }
                    self.opt_v = {
                        pname: np.asarray(z[f"fit.opt_v.{pname}"], dtype=st_dt).reshape(pshape)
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
        device_hint: str | None = None,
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

        if device_hint == "cpu":
            dev_str = "cpu"
        else:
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
    ax1.plot(mins, va, color="#0f766e", lw=2.2, marker="o", ms=3.2, label="Val tail loss (nats/char)")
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
        ax1.axvspan(sft_start, max(mins), color="#ffedd5", alpha=0.45, label="Phase 2: Native Chat SFT")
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
    val_tail_ci95: tuple[float, float] = (float("nan"), float("nan"))
    test_tail_ci95: tuple[float, float] = (float("nan"), float("nan"))
    best_step: int = 0
    best_val_tail_nats_per_char: float = float("nan")
    evaluated_checkpoint: str = "best"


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
    max_ram_fraction: float = DEFAULT_SEL2METAL_MAX_RAM_FRACTION,
    eval_windows: int = 96,
    sample_every_chunks: int = 3,
    resume: bool = True,
    prefer_best: bool = True,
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

    has_chat = bool(
        ws.has_chat_sft
        and ws.chat_train_bin is not None
        and ws.chat_val_bin is not None
        and ws.chat_train_tokens > spec.L
        and ws.chat_val_tokens > spec.L
    )
    train_mm = ws.open_stream(ws.train_bin, ws.train_tokens)
    chat_train_mm = (
        ws.open_stream(ws.chat_train_bin, ws.chat_train_tokens)
        if (has_chat and ws.chat_train_bin is not None)
        else None
    )
    val_mm = ws.open_stream(ws.val_bin, ws.val_tokens)
    chat_val_mm = (
        ws.open_stream(ws.chat_val_bin, ws.chat_val_tokens)
        if (has_chat and ws.chat_val_bin is not None)
        else None
    )
    test_mm = ws.open_stream(ws.test_bin, ws.test_tokens)

    X_val, Y_val = make_eval_windows(val_mm, spec.L, max_windows=eval_windows, stride=spec.L2)
    cval_cap = 24 if n_params >= 20_000_000 else 64
    X_cval, Y_cval = (
        make_eval_windows(chat_val_mm, spec.L, max_windows=min(cval_cap, eval_windows), stride=spec.L2)
        if chat_val_mm is not None
        else (None, None)
    )
    # Exit evaluation uses the exact same symmetric strided-window procedure on both val and test
    exit_max_win: int | None = 256 if n_params >= 20_000_000 else None
    X_val_exit, Y_val_exit = make_eval_windows(val_mm, spec.L, max_windows=exit_max_win, stride=spec.L2)
    X_test_exit, Y_test_exit = make_eval_windows(test_mm, spec.L, max_windows=exit_max_win, stride=spec.L2)
    clen = ws.bpe.token_char_lengths

    memory_banner: str | None = None
    if backend_kind == "sel2metal":
        exe = find_sel2metal(sel2metal_bin)
        s2m_info = sel2metal_info(exe)
        if backend_detail.startswith("metal"):
            spec, mem_est, mem_notes = clamp_spec_for_sel2metal_safety(
                spec,
                vocab_size,
                eval_windows=len(X_val),
                precision=backend_detail,
                max_ram_fraction=max_ram_fraction,
            )
            for note in mem_notes:
                print(f"[memory] {note}", flush=True)
            if "system_ram_gb" in mem_est:
                pct = 100.0 * mem_est["peak_gb"] / max(1e-6, mem_est["system_ram_gb"])
                memory_banner = (
                    f"est. peak {mem_est['peak_gb']:.1f} GB "
                    f"(fit {mem_est['fit_mtl_gb']:.1f} GB + host {mem_est['host_gb']:.1f} GB, "
                    f"gpu_eval={int(mem_est['eval_windows_gpu'])} win) / "
                    f"{mem_est['system_ram_gib']:.0f} GiB unified RAM ({pct:.0f}%, cap {max_ram_fraction * 100:.0f}%)"
                )
            else:
                memory_banner = (
                    f"est. peak {mem_est['peak_gb']:.1f} GB "
                    f"(fit {mem_est['fit_mtl_gb']:.1f} GB + host {mem_est['host_gb']:.1f} GB)"
                )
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
            device_hint="cpu" if backend_detail == "cpu" else None,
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
    max_chunk_s = 60.0 if n_params >= 20_000_000 else 32.0
    chunk_target_s = min(max_chunk_s, max(2.0, target_s / 24.0))
    ckpt_keep = 2 if n_params >= 20_000_000 else 3
    ref_batch_chunk = 16 if n_params >= 20_000_000 else 32

    sched_desc = (
        "80% pretrain -> 20% chat-SFT cooldown"
        if has_chat
        else "100% raw pretrain (3-stage WSD + cosine cooldown)"
    )
    print("\n" + "=" * 86, flush=True)
    print(
        f"Training r2_08 (alibi_rmsnorm_swiglu) | preset={preset.name} | params={n_params:,} | "
        f"L={spec.L} tok (~{int(round(spec.L * ws.chars_per_token))} chars) | DM={spec.DM}, NL={spec.NL}, DHG={preset.DHG}",
        flush=True,
    )
    print(f"Backend  : {backend_banner}", flush=True)
    if memory_banner is not None:
        print(f"Memory   : {memory_banner}", flush=True)
    if use_step_budget:
        print(
            f"Budget   : {int(max_steps):,} total steps [{sched_desc}] (batch={spec.batch}, peak_lr={spec.lr:g})",
            flush=True,
        )
    else:
        print(
            f"Budget   : {minutes:g} min ({_fmt_mmss(target_s)}) wall-clock [{sched_desc}] | "
            f"batch={spec.batch}, peak_lr={spec.lr:g}",
            flush=True,
        )
    print(f"Checkpts : {ckpt_dir} (press Ctrl+C anytime to save & jump straight into REPL)", flush=True)
    print("=" * 86 + "\n", flush=True)

    # Install graceful single-Ctrl+C handler so stopping early never loses work and opens REPL
    interrupted = False
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_sigint(_signum, _frame):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            print(
                "\n[Ctrl+C] stopping training, saving atomic checkpoint, and opening REPL "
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
    best_inloop_val = float("inf")
    best_step = 0
    if resume and (ckpt_dir / "best.json").exists():
        try:
            b_meta = json.loads((ckpt_dir / "best.json").read_text(encoding="utf-8"))
            bv = b_meta.get("extra", {}).get("val_tail_nats_per_char")
            if bv is not None and np.isfinite(float(bv)):
                best_inloop_val = float(bv)
                best_step = int(b_meta.get("step", 0))
        except Exception:
            pass
    sample_prompts = (
        (
            "User: Why does ice float on liquid water?\nBaby:",
            "User: What is the difference between a star and a planet?\nBaby:",
            "User: Explain how a compass works in plain English.\nBaby:",
        )
        if has_chat
        else (
            "Once upon a time, ",
            "One day, a little ",
            "In the morning, ",
        )
    )

    if not use_step_budget and prior_elapsed_s >= target_s - 0.5:
        print(
            f"[resume] checkpoint already completed {_fmt_mmss(prior_elapsed_s)} (>= target {_fmt_mmss(target_s)}); "
            "skipping directly to evaluation & REPL (pass --no-resume to retrain or increase --minutes)",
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
                # Fast initial calibration probe (~2-4s)
                if target_s >= 30.0 and backend_detail != "cpu":
                    calib_guess = 6 if n_params >= 20_000_000 else 16
                else:
                    calib_guess = 4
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
            data_phase, stage_label, lr_now = wsd3_phase_and_lr(mid_prog, spec.lr, has_chat_sft=has_chat)
            active_stream = (
                chat_train_mm
                if (data_phase == "chat_sft" and chat_train_mm is not None)
                else train_mm
            )

            c_t0 = time.time()
            try:
                tr_loss, val_tail = runner.run_chunk(active_stream, chunk_steps, lr_now)
            except _ChunkInterrupted:
                interrupted = True
                break
            c_dt = max(1e-6, time.time() - c_t0)
            obs_sps = chunk_steps / c_dt
            ema_steps_per_s = obs_sps if ema_steps_per_s is None else (0.35 * obs_sps + 0.65 * ema_steps_per_s)
            chunk_num += 1

            total_elapsed = prior_elapsed_s + (time.time() - session_t0)
            tokens_seen = runner.cur_step * spec.batch * spec.L
            chars_seen = int(round(tokens_seen * ws.chars_per_token))

            # Evaluate chat validation loss only when dataset has native dialogue SFT
            do_chat_eval = (
                has_chat
                and X_cval is not None
                and Y_cval is not None
                and (
                    (data_phase == "chat_sft")
                    or (chunk_num == 1)
                    or (chunk_num % max(1, sample_every_chunks) == 0)
                )
            )
            if do_chat_eval:
                assert X_cval is not None and Y_cval is not None
                chat_val_tail = eval_r2_08_loss_numpy(
                    runner.params,
                    X_cval,
                    Y_cval,
                    token_char_lengths=clen,
                    start_pos=spec.L2,
                    batch_chunk=ref_batch_chunk,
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
                "has_chat_sft": has_chat,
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
                keep_last=ckpt_keep,
            )
            if np.isfinite(val_tail) and val_tail < best_inloop_val:
                best_inloop_val = float(val_tail)
                best_step = int(runner.cur_step)
                save_best_checkpoint(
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
                    stop_strings=STOP_STRINGS if has_chat else (CHAT_END_TAG,),
                    strip_leading_space=has_chat,
                    seed=seed + chunk_num,
                )
                one_line = " ".join(preview.split())[:155]
                if has_chat:
                    q_line = sp.splitlines()[0]
                    print(f"      sample | {q_line} -> Baby: {one_line}", flush=True)
                else:
                    print(f"      sample | {sp}{one_line}", flush=True)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)

    final_params = runner.params
    final_step = int(runner.cur_step)
    raw_elapsed = prior_elapsed_s + (time.time() - session_t0)
    if interrupted and history and int(history[-1].get("step", -1)) == final_step:
        total_elapsed = float(history[-1].get("elapsed_s", raw_elapsed))
    else:
        total_elapsed = raw_elapsed
    tokens_seen = final_step * spec.batch * spec.L
    chars_seen = int(round(tokens_seen * ws.chars_per_token))

    # Persist latest checkpoint first so resume state always reflects the terminal step
    latest_extra = {
        "arch": "alibi_rmsnorm_swiglu",
        "variant_id": "r2_08",
        "preset": preset.name,
        "backend": backend_banner,
        "vocab_size": vocab_size,
        "chars_per_token": ws.chars_per_token,
        "has_chat_sft": has_chat,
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
        "val_tail_nats_per_char": val_tail if not math.isnan(val_tail) else None,
        "chat_val_tail_nats_per_char": chat_val_tail if not math.isnan(chat_val_tail) else None,
    }
    _, latest_sha = save_checkpoint(
        ckpt_dir,
        rung=spec.name,
        step=final_step,
        chars_seen=chars_seen,
        seed=seed,
        params=final_params,
        opt_m=runner.opt_m,
        opt_v=runner.opt_v,
        history=history,
        extra=latest_extra,
        keep_last=ckpt_keep,
    )
    if (not (ckpt_dir / "best.json").exists()) and (not math.isnan(val_tail) or final_step >= 0):
        save_best_checkpoint(
            ckpt_dir,
            rung=spec.name,
            step=final_step,
            chars_seen=chars_seen,
            seed=seed,
            params=final_params,
            opt_m=runner.opt_m,
            opt_v=runner.opt_v,
            history=history,
            extra=latest_extra,
        )
        best_step = final_step
        if not math.isnan(val_tail):
            best_inloop_val = float(val_tail)

    # Select lowest-val checkpoint by default (`prefer_best=True`) for exit referee & REPL
    eval_params = final_params
    eval_step = final_step
    eval_chars_seen = chars_seen
    eval_sha = latest_sha
    evaluated_ckpt_kind = "latest"
    if prefer_best and best_checkpoint_path(ckpt_dir) is not None:
        best_st = load_checkpoint(ckpt_dir, prefer_best=True)
        eval_params = best_st.params
        eval_step = int(best_st.step)
        eval_chars_seen = int(best_st.chars_seen)
        eval_sha = best_st.weights_sha256
        evaluated_ckpt_kind = "best"

    # Symmetric float64 NumPy referee evaluation with 95% bootstrap intervals on BOTH val and test
    print(
        f"\n[eval] scoring val & untouched test splits on {evaluated_ckpt_kind} checkpoint "
        f"(step {eval_step:,}) in independent float64 NumPy referee ...",
        flush=True,
    )
    val_res = eval_r2_08_loss_with_ci(
        eval_params,
        X_val_exit,
        Y_val_exit,
        token_char_lengths=clen,
        start_pos=spec.L2,
        batch_chunk=ref_batch_chunk,
        dtype=np.float64,
        seed=seed,
    )
    test_res = eval_r2_08_loss_with_ci(
        eval_params,
        X_test_exit,
        Y_test_exit,
        token_char_lengths=clen,
        start_pos=spec.L2,
        batch_chunk=ref_batch_chunk,
        dtype=np.float64,
        seed=seed + 1,
    )
    val_tail_f64 = float(val_res["nats_per_char"])
    val_ci95 = (float(val_res["ci_lo"]), float(val_res["ci_hi"]))
    test_tail_f64 = float(test_res["nats_per_char"])
    test_ci95 = (float(test_res["ci_lo"]), float(test_res["ci_hi"]))
    if not np.isfinite(best_inloop_val):
        best_inloop_val = val_tail_f64

    if has_chat and X_cval is not None and Y_cval is not None:
        chat_val_tail = eval_r2_08_loss_numpy(
            eval_params,
            X_cval,
            Y_cval,
            token_char_lengths=clen,
            start_pos=spec.L2,
            batch_chunk=ref_batch_chunk,
            dtype=np.float64,
        )

    fig_path = draw_chat_training_curve(
        history,
        ckpt_dir / "training_curve.png",
        title=(
            f"r2_08 (ALiBi + RMSNorm + SwiGLU, {n_params:,} params, L={spec.L}) — "
            f"{evaluated_ckpt_kind} step {eval_step:,}: val={val_tail_f64:.3f}, test={test_tail_f64:.3f} nats/c"
        ),
    )

    final_extra = {
        **latest_extra,
        "evaluated_checkpoint": evaluated_ckpt_kind,
        "evaluated_step": eval_step,
        "final_step": final_step,
        "best_step": int(best_step),
        "best_inloop_val_tail_nats_per_char": float(best_inloop_val),
        "val_tail_nats_per_char": val_tail_f64,
        "val_tail_ci95": [val_ci95[0], val_ci95[1]],
        "val_eval_windows": int(val_res["n_windows"]),
        "chat_val_tail_nats_per_char": chat_val_tail if not math.isnan(chat_val_tail) else None,
        "test_tail_nats_per_char": test_tail_f64,
        "test_tail_ci95": [test_ci95[0], test_ci95[1]],
        "test_eval_windows": int(test_res["n_windows"]),
        "test_tail_bpc": nats_to_bpc(test_tail_f64),
    }
    if evaluated_ckpt_kind == "best":
        save_best_checkpoint(
            ckpt_dir,
            rung=spec.name,
            step=eval_step,
            chars_seen=eval_chars_seen,
            seed=seed,
            params=eval_params,
            history=history,
            extra=final_extra,
        )
    else:
        _, eval_sha = save_checkpoint(
            ckpt_dir,
            rung=spec.name,
            step=final_step,
            chars_seen=chars_seen,
            seed=seed,
            params=final_params,
            opt_m=runner.opt_m,
            opt_v=runner.opt_v,
            history=history,
            extra=final_extra,
            keep_last=ckpt_keep,
        )

    (ckpt_dir / "summary.json").write_text(
        json.dumps(
            {
                "step": eval_step,
                "tokens_seen": tokens_seen,
                "chars_seen": chars_seen,
                "elapsed_s": total_elapsed,
                "weights_sha256": eval_sha,
                "figure": str(fig_path) if fig_path else None,
                **final_extra,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    done_cval = f" | chat_val={chat_val_tail:.3f}" if not math.isnan(chat_val_tail) else ""
    print(
        f"[done] {evaluated_ckpt_kind} step={eval_step:,} (final={final_step:,}, {chars_seen / 1e6:.1f}M chars in {_fmt_mmss(total_elapsed)}) | "
        f"val={val_tail_f64:.3f} [{val_ci95[0]:.3f}, {val_ci95[1]:.3f}]{done_cval} | "
        f"untouched test={test_tail_f64:.3f} [{test_ci95[0]:.3f}, {test_ci95[1]:.3f}] nats/char ({nats_to_bpc(test_tail_f64):.3f} bpc)",
        flush=True,
    )
    if fig_path is not None:
        print(f"[plot] saved training curve -> {fig_path}", flush=True)
    print(f"[ckpt] saved checkpoint -> {ckpt_dir} (re-open anytime with --chat-only --ckpt {ckpt_dir})", flush=True)

    summary = ChatTrainSummary(
        ckpt_dir=ckpt_dir,
        preset=preset.name,
        backend=backend_banner,
        step=eval_step,
        tokens_seen=tokens_seen,
        chars_seen=chars_seen,
        elapsed_s=total_elapsed,
        val_tail_nats_per_char=val_tail_f64,
        chat_val_tail_nats_per_char=chat_val_tail,
        test_tail_nats_per_char=test_tail_f64,
        test_tail_bpc=nats_to_bpc(test_tail_f64),
        weights_sha256=eval_sha,
        interrupted=interrupted,
        figure_path=fig_path,
        val_tail_ci95=val_ci95,
        test_tail_ci95=test_ci95,
        best_step=int(best_step),
        best_val_tail_nats_per_char=float(best_inloop_val),
        evaluated_checkpoint=evaluated_ckpt_kind,
    )
    return summary, ws, spec, eval_params


# ------------------------------------------------------------------ Interactive Streaming Chat REPL

def load_chat_bundle(
    ckpt_dir: Path,
    *,
    bpe_override: Path | None = None,
    prefer_best: bool = True,
) -> tuple[dict[str, np.ndarray], BPETokenizer, dict]:
    """Load `(params, bpe, metadata)` from a trained `r2_08` chat checkpoint directory.

    By default (`prefer_best=True`), loads `best.json` (or the surviving `step_*.json`
    with the lowest held-out `val_tail_nats_per_char`) so interactive chat and
    continual RL sessions start from the lowest-validation checkpoint rather than
    an overfit terminal step.
    """
    ckpt_dir = Path(ckpt_dir)
    st = load_checkpoint(ckpt_dir, prefer_best=prefer_best)
    if "p::posenc0.P" in st.params and "p::rmsnorm0.g" not in st.params:
        raise ValueError(
            f"Checkpoint {ckpt_dir} uses the Ladder A baseline GPT architecture "
            f"(posenc + LayerNorm + GELU MLP), whereas train_and_chat.py expects an "
            f"r2_08 chat checkpoint (ALiBi + RMSNorm + SwiGLU, e.g. checkpoints/chat_r2_08*)."
        )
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
    continual_rl: bool = False,
    continual_trainer=None,
    continual_rl_cfg=None,
    ckpt_dir: Path | None = None,
    rl_backend: str = "auto",
    sel2metal_bin: str | None = None,
    seed: int = 0,
    in_stream=None,
    out_stream=None,
) -> None:
    """Interactive terminal chat loop with live token streaming, slash commands,
    and optional Continual Predictive-Sentiment GRPO (`--continual-rl`).
    """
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

    if "has_chat_sft" in meta:
        chat_mode = bool(meta["has_chat_sft"])
    else:
        chat_mode = bool(meta.get("chat_val_tail_nats_per_char") is not None)

    active_rl = continual_trainer
    rl_refused_reason: str | None = None
    if active_rl is None and continual_rl:
        if not chat_mode:
            rl_refused_reason = (
                "Continual User:/Baby: GRPO requires a dialogue-trained checkpoint "
                "(--corpus oasst2 / simplewiki or native User:/Baby: --input); "
                "staying in static raw-completion mode."
            )
        else:
            from .continual_rl import ContinualRLConfig, build_continual_rl_trainer_from_bundle

            eff_cfg = continual_rl_cfg if continual_rl_cfg is not None else ContinualRLConfig()
            active_rl = build_continual_rl_trainer_from_bundle(
                params,
                bpe,
                context_tokens=context_tokens,
                meta=meta,
                ckpt_dir=ckpt_dir,
                cfg=eff_cfg,
                backend=rl_backend,
                sel2metal_bin=sel2metal_bin,
                require_chat_sft=True,
                seed=seed,
            )

    step_s = f"step {meta['step']:,}" if "step" in meta else "loaded weights"
    loss_s = (
        f", test={meta['test_tail_nats_per_char']:.4f} nats/c ({meta['test_tail_bpc']:.3f} bpc)"
        if "test_tail_nats_per_char" in meta
        else ""
    )
    mode_label = "chat (User:/Baby:)" if chat_mode else "raw completion"
    if active_rl is not None:
        mode_label += f" + continual GRPO (G={active_rl.cfg.group_size}, lr={active_rl.cfg.lr:.1e})"

    out.write("\n" + "=" * 78 + "\n")
    out.write(
        f"Baby REPL (r2_08: ALiBi + RMSNorm + SwiGLU | {n_params:,} params | {step_s}{loss_s} | mode: {mode_label})\n"
    )
    rl_cmds = " | /rl | /predict | /good | /bad" if active_rl is not None else ""
    out.write(
        "Commands: /reset | /trace (highlight verbatim train spans) | /raw [prompt] | /chat | "
        f"/temp <T> | /top_p <P> | /rep <R> | /tokens <N>{rl_cmds} | /quit\n"
    )
    if rl_refused_reason is not None:
        out.write(f"[rl] disabled: {rl_refused_reason}\n")
    elif active_rl is not None:
        out.write(
            f"[rl] active on {active_rl.backend_banner} | baseline val={active_rl.baseline_val_nats_per_char:.4f} nats/c "
            f"(rollback ceiling +{active_rl.cfg.max_val_degradation_nats:.3f})\n"
        )
    if chat_mode:
        out.write("Dialogue-trained checkpoint: ask a question or chat interactively.\n")
    else:
        out.write("Prose-trained checkpoint: type an opening phrase (e.g. \"Once upon a time,\") to complete.\n")
    out.write("=" * 78 + "\n\n")
    out.flush()

    turns: list[tuple[str, str]] = []
    last_generated: str = ""
    pending_rollout = None
    cached_corpus: str | None = flatten_training_whitespace(train_corpus) if train_corpus is not None else None
    count_cache: dict[str, int] = {}
    cur_temp = float(temperature)
    cur_top_p = float(top_p)
    cur_rep = float(repetition_penalty)
    cur_max_tok = int(max_new_tokens)

    def _emit_rl_turn_report(rep) -> None:
        comps = rep.sentiment.components
        axes: list[str] = []
        if abs(comps.get("valence", 0.0)) >= 0.01:
            axes.append(f"val={comps['valence']:+.2f}")
        if abs(comps.get("engagement", 0.0)) >= 0.01:
            axes.append(f"eng={comps['engagement']:+.2f}")
        if abs(comps.get("reask_penalty", 0.0)) >= 0.01:
            axes.append(f"reask={comps['reask_penalty']:+.2f}")
        if "ema_baseline" in comps and abs(comps["ema_baseline"]) >= 0.01:
            axes.append(f"ema={comps['ema_baseline']:+.2f}")
        axis_tag = f" [{', '.join(axes)}]" if axes else ""
        gate_tag = " (deadzone)" if (rep.gated_sentiment == 0.0 and abs(rep.sentiment.score) > 0.0) else ""
        out.write(
            f"[rl] turn #{rep.turn_id} | sentiment={rep.sentiment.score:+.2f}{gate_tag} "
            f"({rep.sentiment.source}{axis_tag}) | "
            f"user-pred F1={rep.best_user_pred_f1:.2f} | +win={rep.windows_added} (buf {rep.buffer_size})\n"
        )
        upd = rep.update_receipt
        if upd is not None:
            if upd.accepted:
                assert active_rl is not None
                decoder.update_params(active_rl.params)
                out.write(
                    f"[rl:update] ACCEPTED step={upd.step:,} | obj={upd.grpo_obj:.4f} | "
                    f"kl={upd.mean_kl:.4f} | val={upd.post_val_nats_per_char:.4f} nats/c "
                    f"(rl={upd.rl_rows}, sft={upd.sft_rows}, {upd.elapsed_ms:.0f} ms)\n"
                )
            else:
                out.write(f"[rl:update] ROLLED BACK ({upd.reason})\n")
        out.flush()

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
        out.write("You > " if chat_mode else "Prompt > ")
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
                if active_rl is not None and pending_rollout is not None:
                    rep = active_rl.observe_user_turn(pending_rollout, "", abrupt_reset=True)
                    _emit_rl_turn_report(rep)
                    pending_rollout = None
                turns.clear()
                decoder.reset()
                out.write("[chat history cleared]\n\n")
                out.flush()
                continue
            if cmd == "/rl":
                if active_rl is None:
                    out.write("[rl] continual GRPO is not active (launch with --continual-rl on a dialogue checkpoint)\n\n")
                else:
                    if arg.lower() == "reset-ema":
                        active_rl.sentiment_scorer.reset_session()
                        out.write("[rl] per-user sentiment EMA baseline reset to 0.00\n\n")
                        out.flush()
                        continue
                    st_rl = active_rl.status_summary()
                    cv_tag = (
                        f" | probe_loocv={st_rl['reaction_probe_cv_corr']:.2f}"
                        if st_rl.get("reaction_probe_cv_corr") is not None
                        else ""
                    )
                    out.write(
                        f"[rl] backend={st_rl['backend']} | step={st_rl['step']:,} | "
                        f"turns={st_rl['scored_turns']} | buffer={st_rl['buffer_size']}/{st_rl['buffer_capacity']} | "
                        f"updates={st_rl['accepted_updates']} accepted, {st_rl['rolled_back_updates']} rolled back\n"
                        f"     val={st_rl['current_val_nats_per_char']:.4f} nats/c "
                        f"(baseline={st_rl['baseline_val_nats_per_char']:.4f}, "
                        f"ceiling={st_rl['trust_ceiling_nats_per_char']:.4f}) | "
                        f"ema_baseline={st_rl['sentiment_ema_baseline']:+.3f}{cv_tag}\n\n"
                    )
                out.flush()
                continue
            if cmd == "/predict":
                if active_rl is None:
                    out.write("[predict] continual GRPO is not active (launch with --continual-rl)\n\n")
                else:
                    target_p = pending_rollout if pending_rollout is not None else active_rl.last_pending
                    if target_p is None:
                        out.write("[predict] no user-token predictions rolled out yet\n\n")
                    else:
                        last_rep = (
                            active_rl.last_report
                            if (active_rl.last_report is not None and active_rl.last_report.turn_id == target_p.turn_id)
                            else None
                        )
                        out.write(f"[predict] Turn #{target_p.turn_id} predicted User continuations:\n")
                        for idx_p, u_cand in enumerate(target_p.predicted_user_texts):
                            s_p = float(target_p.predicted_user_sentiments[idx_p])
                            f1_tag = (
                                f" | F1={last_rep.user_pred_f1s[idx_p]:.2f}"
                                if (last_rep is not None and idx_p < len(last_rep.user_pred_f1s))
                                else ""
                            )
                            out.write(f"  [{idx_p + 1}] (pred_s={s_p:+.2f}{f1_tag}) {u_cand}\n")
                        if last_rep is not None and last_rep.actual_user_text:
                            out.write(
                                f"  actual: (s={last_rep.sentiment.score:+.2f}) {last_rep.actual_user_text}\n"
                            )
                        out.write("\n")
                out.flush()
                continue
            if cmd in ("/good", "/bad"):
                if active_rl is None:
                    out.write(f"[{cmd[1:]}] continual GRPO is not active (launch with --continual-rl)\n\n")
                else:
                    val_fb = 0.90 if cmd == "/good" else -0.90
                    if pending_rollout is not None:
                        rep = active_rl.observe_user_turn(
                            pending_rollout,
                            arg,
                            explicit_sentiment=val_fb,
                            auto_update=False,
                        )
                        pending_rollout = None
                        if len(active_rl.buffer) >= 1:
                            upd = active_rl.run_update()
                            from dataclasses import replace as _dc_replace

                            rep = _dc_replace(rep, update_receipt=upd)
                            active_rl.last_report = rep
                        _emit_rl_turn_report(rep)
                        out.write("\n")
                    else:
                        rep = active_rl.apply_explicit_feedback_on_last_turn(val_fb, note_text=arg, force_update=True)
                        if rep is None:
                            out.write(f"[{cmd[1:]}] no completed turn available to score yet\n\n")
                        else:
                            _emit_rl_turn_report(rep)
                            out.write("\n")
                out.flush()
                continue
            if cmd == "/chat":
                chat_mode = True
                pending_rollout = None
                turns.clear()
                decoder.reset()
                out.write("[mode = chat (User:/Baby:)]\n\n")
                out.flush()
                continue
            if cmd == "/help":
                rl_help = (
                    "  /rl           Show continual GRPO status, buffer fill & trust-region metrics\n"
                    "  /predict      Inspect Baby's G predicted User continuations for the last turn\n"
                    "  /good [note]  Reinforce the last Baby reply (+0.90 sentiment) and run an RL step\n"
                    "  /bad [note]   Penalize the last Baby reply (-0.90 sentiment) and run an RL step\n"
                    if active_rl is not None
                    else ""
                )
                out.write(
                    "  /reset        Clear conversation history / KV cache\n"
                    "  /trace [txt]  Decompose last output (or [txt]) into exact verbatim training spans\n"
                    "  /raw [text]   Complete [text] directly, or switch to raw completion mode if no text given\n"
                    "  /chat         Switch to User:/Baby: dialogue framing\n"
                    f"  /temp <val>   Set temperature (current: {cur_temp:.2f})\n"
                    f"  /top_p <val>  Set nucleus top_p (current: {cur_top_p:.2f})\n"
                    f"  /rep <val>    Set repetition penalty (current: {cur_rep:.2f})\n"
                    f"  /tokens <int> Set max reply tokens (current: {cur_max_tok})\n"
                    f"{rl_help}"
                    "  /quit         Exit REPL\n\n"
                )
                out.flush()
                continue
            if cmd == "/trace":
                target_txt = arg or last_generated
                if not target_txt:
                    out.write("[trace] no output generated yet (generate first or pass /trace <text>)\n\n")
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
                if not arg:
                    chat_mode = False
                    turns.clear()
                    decoder.reset()
                    out.write("[mode = raw completion]\n\n")
                    out.flush()
                    continue
                raw_prompt = arg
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

        if not chat_mode:
            raw_prompt = msg if msg.endswith(" ") else (msg + " ")
            out.write(raw_prompt)
            out.flush()
            try:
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
            except KeyboardInterrupt:
                out.write(" [stopped]\n\n")
                out.flush()
                continue
            last_generated = (raw_prompt + raw_gen).strip()
            out.write("\n\n")
            out.flush()
            continue

        # Score previous turn's user-token predictions & policy group against the user's actual message!
        if active_rl is not None and pending_rollout is not None:
            rep_prev = active_rl.observe_user_turn(pending_rollout, msg)
            _emit_rl_turn_report(rep_prev)
            pending_rollout = None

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
            if active_rl is not None:
                pending_rollout = active_rl.rollout_reply_and_user_predictions(
                    decoder,
                    full_prompt,
                    user_utterance=msg,
                    context_limit=context_tokens,
                    max_new_tokens=cur_max_tok,
                    temperature=cur_temp,
                    top_p=cur_top_p,
                    repetition_penalty=cur_rep,
                )
                reply = pending_rollout.chosen_reply
                out.write(reply)
                out.flush()
            else:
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
            pending_rollout = None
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
