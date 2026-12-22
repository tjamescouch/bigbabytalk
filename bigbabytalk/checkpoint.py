"""Atomic checkpoint save, resume, and cryptographic hash verification.

Every checkpoint writes to temporary sibling files and atomically swaps via
`os.replace`, so an interrupted write or pre-empted GPU VM never corrupts the
latest recoverable checkpoint. Optimizer first/second moments (`m`, `v`) and
global `step` are saved alongside model weights so resumed runs preserve exact
cosine learning-rate schedules and fresh minibatch streams.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np


@dataclass
class CheckpointState:
    rung: str
    step: int
    chars_seen: int
    seed: int
    params: dict[str, np.ndarray]
    opt_m: dict[str, np.ndarray]
    opt_v: dict[str, np.ndarray]
    history: list[dict]
    extra: dict
    weights_sha256: str


def compute_weights_sha256(params: dict[str, np.ndarray]) -> str:
    """Deterministic SHA-256 over sorted parameter names, shapes, dtypes, and little-endian bytes."""
    h = hashlib.sha256()
    for name in sorted(params):
        arr = np.ascontiguousarray(np.asarray(params[name], dtype=np.float32))
        h.update(name.encode("utf-8") + b"\0")
        h.update(repr(arr.shape).encode("utf-8") + b"\0")
        h.update(arr.astype("<f4", copy=False).tobytes())
    return h.hexdigest()


def save_checkpoint(
    ckpt_dir: Path,
    *,
    rung: str,
    step: int,
    chars_seen: int,
    seed: int,
    params: dict[str, np.ndarray],
    opt_m: dict[str, np.ndarray] | None = None,
    opt_v: dict[str, np.ndarray] | None = None,
    history: list[dict] | None = None,
    extra: dict | None = None,
    keep_last: int = 3,
) -> tuple[Path, str]:
    """Atomically write `step_XXXXXXXX.npz` + `.json` and update `latest.json`."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stem = f"step_{int(step):08d}"
    npz_path = ckpt_dir / f"{stem}.npz"
    meta_path = ckpt_dir / f"{stem}.json"

    tmp_npz = ckpt_dir / f".{stem}.tmp.npz"
    tmp_meta = ckpt_dir / f".{stem}.tmp.json"

    payload: dict[str, np.ndarray] = {}
    for k, v in params.items():
        payload[f"p::{k}"] = np.asarray(v)
    for k, v in (opt_m or {}).items():
        payload[f"m::{k}"] = np.asarray(v)
    for k, v in (opt_v or {}).items():
        payload[f"v::{k}"] = np.asarray(v)

    with open(tmp_npz, "wb") as fh:
        np.savez(fh, **payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_npz, npz_path)

    sha = compute_weights_sha256(params)
    meta = {
        "rung": rung,
        "step": int(step),
        "chars_seen": int(chars_seen),
        "seed": int(seed),
        "weights_sha256": sha,
        "npz_file": npz_path.name,
        "history": list(history or []),
        "extra": dict(extra or {}),
    }
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)

    tmp_latest = ckpt_dir / ".latest.tmp.json"
    tmp_latest.write_text(json.dumps({"latest": meta_path.name, "step": int(step), "weights_sha256": sha}, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_latest, ckpt_dir / "latest.json")

    if keep_last > 0:
        all_metas = sorted(ckpt_dir.glob("step_*.json"))
        for old_meta in all_metas[:-keep_last]:
            old_npz = ckpt_dir / (old_meta.stem + ".npz")
            old_meta.unlink(missing_ok=True)
            old_npz.unlink(missing_ok=True)

    return meta_path, sha


def save_best_checkpoint(
    ckpt_dir: Path,
    *,
    rung: str,
    step: int,
    chars_seen: int,
    seed: int,
    params: dict[str, np.ndarray],
    opt_m: dict[str, np.ndarray] | None = None,
    opt_v: dict[str, np.ndarray] | None = None,
    history: list[dict] | None = None,
    extra: dict | None = None,
) -> tuple[Path, str]:
    """Atomically write `best.npz` + `best.json` (never pruned by `keep_last`)."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_path = ckpt_dir / "best.npz"
    meta_path = ckpt_dir / "best.json"
    tmp_npz = ckpt_dir / ".best.tmp.npz"
    tmp_meta = ckpt_dir / ".best.tmp.json"

    payload: dict[str, np.ndarray] = {}
    for k, v in params.items():
        payload[f"p::{k}"] = np.asarray(v)
    for k, v in (opt_m or {}).items():
        payload[f"m::{k}"] = np.asarray(v)
    for k, v in (opt_v or {}).items():
        payload[f"v::{k}"] = np.asarray(v)

    with open(tmp_npz, "wb") as fh:
        np.savez(fh, **payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_npz, npz_path)

    sha = compute_weights_sha256(params)
    meta = {
        "rung": rung,
        "step": int(step),
        "chars_seen": int(chars_seen),
        "seed": int(seed),
        "weights_sha256": sha,
        "npz_file": npz_path.name,
        "history": list(history or []),
        "extra": dict(extra or {}),
    }
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return meta_path, sha


def latest_checkpoint_path(ckpt_dir: Path) -> Path | None:
    ckpt_dir = Path(ckpt_dir)
    latest_ptr = ckpt_dir / "latest.json"
    if latest_ptr.exists():
        info = json.loads(latest_ptr.read_text(encoding="utf-8"))
        candidate = ckpt_dir / info["latest"]
        if candidate.exists():
            return candidate
    metas = sorted(ckpt_dir.glob("step_*.json"))
    return metas[-1] if metas else None


def best_checkpoint_path(ckpt_dir: Path) -> Path | None:
    """Return `best.json` when available, otherwise the surviving `step_*.json`
    with the lowest recorded `val_tail_nats_per_char` (falling back to latest).
    """
    ckpt_dir = Path(ckpt_dir)
    best_meta = ckpt_dir / "best.json"
    if best_meta.exists() and (ckpt_dir / "best.npz").exists():
        return best_meta
    best_cand: Path | None = None
    best_val = float("inf")
    for mp in sorted(ckpt_dir.glob("step_*.json")):
        try:
            info = json.loads(mp.read_text(encoding="utf-8"))
            v = info.get("extra", {}).get("val_tail_nats_per_char")
            if v is not None and np.isfinite(float(v)) and float(v) < best_val:
                if (ckpt_dir / info.get("npz_file", "")).exists():
                    best_val = float(v)
                    best_cand = mp
        except Exception:
            continue
    return best_cand if best_cand is not None else latest_checkpoint_path(ckpt_dir)


def load_checkpoint(
    meta_or_dir: Path,
    expected_sha256: str | None = None,
    *,
    prefer_best: bool = False,
) -> CheckpointState:
    """Load a checkpoint by its `.json` manifest path or directory (`prefer_best` picks `best.json`)."""
    path = Path(meta_or_dir)
    if path.is_dir():
        found = best_checkpoint_path(path) if prefer_best else latest_checkpoint_path(path)
        if found is None:
            raise FileNotFoundError(f"No checkpoints found in {path}")
        path = found
    meta = json.loads(path.read_text(encoding="utf-8"))
    npz_path = path.parent / meta["npz_file"]
    params: dict[str, np.ndarray] = {}
    opt_m: dict[str, np.ndarray] = {}
    opt_v: dict[str, np.ndarray] = {}
    with np.load(npz_path) as z:
        for key in z.files:
            if key.startswith("p::"):
                params[key[3:]] = np.array(z[key])
            elif key.startswith("m::"):
                opt_m[key[3:]] = np.array(z[key])
            elif key.startswith("v::"):
                opt_v[key[3:]] = np.array(z[key])

    actual_sha = compute_weights_sha256(params)
    recorded_sha = meta["weights_sha256"]
    if actual_sha != recorded_sha:
        raise ValueError(f"Checkpoint integrity error: recorded {recorded_sha}, computed {actual_sha}")
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"Checkpoint hash mismatch: expected {expected_sha256}, got {actual_sha}")

    return CheckpointState(
        rung=meta["rung"],
        step=int(meta["step"]),
        chars_seen=int(meta["chars_seen"]),
        seed=int(meta["seed"]),
        params=params,
        opt_m=opt_m,
        opt_v=opt_v,
        history=list(meta.get("history", [])),
        extra=dict(meta.get("extra", {})),
        weights_sha256=actual_sha,
    )
