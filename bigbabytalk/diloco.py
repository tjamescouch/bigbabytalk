"""DiLoCo across `sel2metal` backends: Hub, pure-SEL outer Nesterov step, and Worker driver.

Implements the locked Phase 0-2 DiLoCo architecture (`docs/DILOCO.md`, `configs/diloco_lock.json`):
  - Canonical shared weights `theta` and outer Nesterov velocity `vel` live on the Hub in
    IEEE-754 `float64`, stored together with `round` and the append-only `ledger` inside a
    single atomic `hub_checkpoint.npz` so any node holding that file can take over as Hub.
  - The outer step runs `src/models/diloco.sel` on `sel2metal --backend cpu` in `float64`:
      vel_next   = MU * Vel + Delta
      theta_next = Theta - ETA * (MU * vel_next + Delta)
  - Each worker holds its own data shard and persistent AdamW moments (`opt_m`, `opt_v`,
    `local_step`), downloads round `t` weights (checking SHA-256), runs `H` inner steps on
    its assigned `sel2metal` backend (`metal-f32`, `cuda-f32`, `cuda-tc`, `cpu`, etc.), and
    uploads `delta_i = theta_start - theta_worker` with a cryptographically hashed manifest.
"""
from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass, replace
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Literal
import zipfile

import numpy as np


_DARWIN_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
_DARWIN_LIBC: Any = None
if sys.platform == "darwin":
    try:
        _DARWIN_LIBC = ctypes.CDLL(None)
        _DARWIN_LIBC.malloc_zone_pressure_relief.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        _DARWIN_LIBC.malloc_zone_pressure_relief.restype = None
    except Exception:
        _DARWIN_LIBC = None


def _enable_fd_nocache(fh_or_fd: Any) -> None:
    """Bypass macOS unified-memory file buffer cache on multi-GB one-shot `.npz` streams to prevent swap spikes."""
    if sys.platform != "darwin":
        return
    try:
        fd = fh_or_fd if isinstance(fh_or_fd, int) else fh_or_fd.fileno()
        fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
    except Exception:
        pass


def _release_process_memory() -> None:
    """Run Python GC and return freed macOS `libsystem_malloc` arena pages to XNU unified memory."""
    gc.collect()
    if _DARWIN_LIBC is not None:
        try:
            _DARWIN_LIBC.malloc_zone_pressure_relief(None, 0)
        except Exception:
            pass


class _NocacheNpzReader:
    """Context manager wrapping `np.load` over an `F_NOCACHE` file handle for large `.npz` archives."""

    def __init__(self, path: Path, *, nocache_min_bytes: int = 32 << 20) -> None:
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        try:
            if os.fstat(self._fh.fileno()).st_size >= nocache_min_bytes:
                _enable_fd_nocache(self._fh)
        except Exception:
            pass
        self._npz = np.load(self._fh, allow_pickle=False)

    def __enter__(self) -> Any:
        return self._npz

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self._npz.close()
        finally:
            self._fh.close()


def _open_npz_nocache(path: Path) -> _NocacheNpzReader:
    return _NocacheNpzReader(path)

from .corpus import ShardedCorpus, make_eval_windows
from .engine import cosine_lr
from .metal import (
    _run_sel2metal,
    _save_npz,
    build_sel2metal_data,
    build_via_clause,
    eval_on_sel2metal,
    find_sel2metal,
    init_params_via_sel2metal,
    parse_sel2metal_backend_flag,
)
from .models import MODELS_DIR, get_model
from . import reference
from .rungs import RungSpec, param_shapes

DILOCO_SEL_PATH = MODELS_DIR / "diloco.sel"
_S2M_OBJ_RE = re.compile(r"objective:?\s+([-+0-9.eE]+)")

WireDtypeName = Literal["float16", "float32", "float64"]

_WIRE_DTYPES: dict[str, np.dtype] = {
    "float16": np.dtype("<f2"),
    "f16": np.dtype("<f2"),
    "float32": np.dtype("<f4"),
    "f32": np.dtype("<f4"),
    "float64": np.dtype("<f8"),
    "f64": np.dtype("<f8"),
}


def resolve_wire_dtype(name: str) -> tuple[str, np.dtype]:
    key = name.strip().lower()
    if key not in _WIRE_DTYPES:
        raise ValueError(f"Unsupported wire_dtype {name!r}; expected float16, float32, or float64")
    dt = _WIRE_DTYPES[key]
    canonical = {2: "float16", 4: "float32", 8: "float64"}[dt.itemsize]
    return canonical, dt


def compute_tensors_sha256(tensors: dict[str, np.ndarray], dtype_name: str = "float64") -> str:
    """Deterministic SHA-256 over sorted parameter names, shapes, and little-endian bytes."""
    _, dt = resolve_wire_dtype(dtype_name)
    h = hashlib.sha256()
    for name in sorted(tensors):
        arr = np.ascontiguousarray(np.asarray(tensors[name]).astype(dt, copy=False))
        h.update(name.encode("utf-8") + b"\0")
        h.update(repr(arr.shape).encode("utf-8") + b"\0")
        h.update(dt.str.encode("utf-8") + b"\0")
        h.update(arr.tobytes())
    return h.hexdigest()


class _IncrementalTensorsSha256:
    """Streamed single-tensor SHA-256 matching `compute_tensors_sha256` bit-for-bit when fed in `sorted(shapes)` order."""

    def __init__(self, dtype_name: str = "float64") -> None:
        _, self.dt = resolve_wire_dtype(dtype_name)
        self.h = hashlib.sha256()

    def update(self, name: str, arr: np.ndarray) -> None:
        contig = np.ascontiguousarray(np.asarray(arr).astype(self.dt, copy=False))
        self.h.update(name.encode("utf-8") + b"\0")
        self.h.update(repr(contig.shape).encode("utf-8") + b"\0")
        self.h.update(self.dt.str.encode("utf-8") + b"\0")
        self.h.update(memoryview(contig))

    def hexdigest(self) -> str:
        return self.h.hexdigest()


class _StreamingNpzWriter:
    """Atomic uncompressed `.npz` writer that streams one tensor at a time directly to disk (`O(1_tensor)` RAM)."""

    def __init__(self, path: Path, *, compressed: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.parent / f".{self.path.name}.tmp.{os.getpid()}.{id(self)}.npz"
        comp = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
        self._fh = open(self.tmp, "wb")
        _enable_fd_nocache(self._fh)
        self._zf = zipfile.ZipFile(self._fh, mode="w", compression=comp, allowZip64=True)
        self._closed = False

    def write(self, key: str, arr: np.ndarray) -> None:
        arr_np = np.asarray(arr)
        contig = arr_np if arr_np.ndim == 0 else np.ascontiguousarray(arr_np)
        need_z64 = contig.nbytes >= (1 << 31)
        with self._zf.open(f"{key}.npy", mode="w", force_zip64=need_z64) as entry:
            np.lib.format.write_array(entry, contig)

    def commit(self) -> int:
        if self._closed:
            return int(self.path.stat().st_size)
        self._zf.close()
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._fh.close()
        self._closed = True
        os.replace(self.tmp, self.path)
        return int(self.path.stat().st_size)

    def abort(self) -> None:
        if not self._closed:
            try:
                self._zf.close()
            except Exception:
                pass
            try:
                self._fh.close()
            except Exception:
                pass
            self._closed = True
        self.tmp.unlink(missing_ok=True)

    def __enter__(self) -> "_StreamingNpzWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None and not self._closed:
            self.abort()


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        _enable_fd_nocache(fh)
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_bytes(path, (json.dumps(obj, indent=2) + "\n").encode("utf-8"))


def _atomic_save_npz(path: Path, arrays: dict[str, np.ndarray], *, compressed: bool = False) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.npz"
    comp = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    with open(tmp, "wb") as fh:
        with zipfile.ZipFile(fh, mode="w", compression=comp, allowZip64=True) as zf:
            for key, arr in arrays.items():
                arr_np = np.asarray(arr)
                contig = arr_np if arr_np.ndim == 0 else np.ascontiguousarray(arr_np)
                with zf.open(f"{key}.npy", mode="w", force_zip64=True) as entry:
                    np.lib.format.write_array(entry, contig)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return int(path.stat().st_size)


def flatten_params_f64(
    params: dict[str, np.ndarray],
    shapes: dict[str, tuple[int, ...]],
) -> np.ndarray:
    """Pack parameter dict in canonical sorted-key order into a 1D `float64` vector."""
    ordered = sorted(shapes)
    total = int(sum(math.prod(shapes[k]) for k in ordered))
    flat = np.empty(total, dtype=np.float64)
    off = 0
    for k in ordered:
        sz = int(math.prod(shapes[k]))
        arr = np.asarray(params[k], dtype=np.float64).reshape(-1)
        if arr.size != sz:
            raise ValueError(f"Parameter {k!r} has size {arr.size}, expected {sz} for shape {shapes[k]}")
        flat[off : off + sz] = arr
        off += sz
    return flat


def unflatten_params_f64(
    flat: np.ndarray,
    shapes: dict[str, tuple[int, ...]],
) -> dict[str, np.ndarray]:
    """Unpack a canonical 1D `float64` vector back into shaped parameter arrays."""
    ordered = sorted(shapes)
    out: dict[str, np.ndarray] = {}
    off = 0
    vec = np.asarray(flat, dtype=np.float64).reshape(-1)
    for k in ordered:
        sh = shapes[k]
        sz = int(math.prod(sh))
        out[k] = vec[off : off + sz].reshape(sh).copy()
        off += sz
    if off != vec.size:
        raise ValueError(f"Flat vector length {vec.size} does not match expected total {off}")
    return out


def load_params_from_npz(
    npz_path: str | Path,
    shapes: dict[str, tuple[int, ...]],
    *,
    allow_posenc_upscale: bool = True,
    allow_depth_upscale: bool = True,
    upscale_seed: int = 20261024,
) -> dict[str, np.ndarray]:
    """Load `p::<name>`, `fit.<name>`, or `<name>` weights from `.npz` into `float64` (with `posenc0.P` & `2x` depth promotion)."""
    p = Path(npz_path)
    out: dict[str, np.ndarray] = {}
    target_nl = sum(1 for k in shapes if k.startswith("attn") and k.endswith(".Wq"))
    with np.load(p, allow_pickle=False) as z:
        files = set(z.files)
        ckpt_nl = sum(
            1
            for b in range(max(1, target_nl))
            if any(cand in files for cand in (f"p::attn{b}.Wq", f"fit.attn{b}.Wq", f"attn{b}.Wq"))
        )
        if allow_depth_upscale and ckpt_nl > 0 and target_nl == 2 * ckpt_nl:
            src_shapes = {
                k: sh
                for k, sh in shapes.items()
                if not (
                    (k.startswith("attn") or k.startswith("ffn"))
                    and int(k.split(".", 1)[0].lstrip("atnf")) >= ckpt_nl
                )
            }
            src_params: dict[str, np.ndarray] = {}
            for k, sh in src_shapes.items():
                for cand in (f"p::{k}", f"fit.{k}", k):
                    if cand in files:
                        src_params[k] = np.array(z[cand], dtype=np.float64, copy=True)
                        break
                else:
                    raise KeyError(f"Checkpoint {p} missing source parameter {k!r}")
            target_L = int(shapes["posenc0.P"][0])
            return promote_to_bigger_lily(
                src_params,
                target_L=target_L,
                double_depth=True,
                pos_jitter_std=1e-3,
                clone_symmetry_eps=1e-4,
                seed=upscale_seed,
            )
        for k, sh in shapes.items():
            for cand in (f"p::{k}", f"fit.{k}", k):
                if cand in files:
                    arr = np.array(z[cand], dtype=np.float64, copy=True)
                    if (
                        k == "posenc0.P"
                        and allow_posenc_upscale
                        and arr.ndim == 2
                        and len(sh) == 2
                        and arr.shape[1] == sh[1]
                        and arr.shape[0] < sh[0]
                    ):
                        old_L, dm = int(arr.shape[0]), int(sh[1])
                        new_L = int(sh[0])
                        ext = np.empty((new_L, dm), dtype=np.float64)
                        ext[:old_L] = arr
                        # Seed new positions from the mature upper half of `arr` in matching norm shell + tiny symmetry break
                        tail_src = arr[old_L // 2 :]
                        t_len = int(tail_src.shape[0])
                        rng = np.random.default_rng(upscale_seed)
                        col_std = np.maximum(1e-4, np.std(tail_src, axis=0, keepdims=True))
                        cur = old_L
                        while cur < new_L:
                            take = min(t_len, new_L - cur)
                            jitter = rng.standard_normal((take, dm)) * (0.05 * col_std)
                            ext[cur : cur + take] = 0.90 * tail_src[:take] + jitter
                            cur += take
                        arr = ext
                    if tuple(arr.shape) != tuple(sh):
                        raise ValueError(
                            f"Checkpoint {p} tensor {cand!r} has shape {tuple(arr.shape)}, expected {sh}"
                        )
                    out[k] = arr
                    break
            else:
                raise KeyError(f"Checkpoint {p} missing parameter {k!r}")
    return out


# ---------------------------------------------------------------------------
# Pure-SEL Outer Nesterov Step (`src/models/diloco.sel` on `--backend cpu`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OuterStepTelemetry:
    delta_l2_norm: float
    vel_l2_norm: float
    step_l2_norm: float
    elapsed_s: float


def run_diloco_outer_step_sel(
    theta_f64: dict[str, np.ndarray],
    delta_bar_f64: dict[str, np.ndarray],
    vel_f64: dict[str, np.ndarray],
    shapes: dict[str, tuple[int, ...]],
    *,
    eta: float = 0.7,
    mu: float = 0.9,
    sel_source: str | None = None,
    binary: str | Path | None = None,
    in_place: bool = False,
    free_delta_in_place: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], OuterStepTelemetry]:
    """Execute one outer DiLoCo Nesterov step via `src/models/diloco.sel` on `--backend cpu` in `float64`.

    Streams in fixed `<=64M`-element (`1.536 GB`) buffers directly from/to shaped parameter tensors
    without allocating full-model 1D flatten copies (saving ~49 GiB of peak RAM on 943M+ models).
    """
    exe = find_sel2metal(binary)
    ordered = sorted(shapes)
    sizes = [int(math.prod(shapes[k])) for k in ordered]
    total_n = int(sum(sizes))

    if in_place:
        theta_out = theta_f64
        vel_out = vel_f64
        for k, sh in shapes.items():
            if theta_out[k].dtype != np.float64 or not theta_out[k].flags.c_contiguous or not theta_out[k].flags.writeable:
                theta_out[k] = np.array(theta_out[k], dtype=np.float64, copy=True).reshape(sh)
            if vel_out[k].dtype != np.float64 or not vel_out[k].flags.c_contiguous or not vel_out[k].flags.writeable:
                vel_out[k] = np.array(vel_out[k], dtype=np.float64, copy=True).reshape(sh)
    else:
        theta_out = {k: np.empty(shapes[k], dtype=np.float64) for k in ordered}
        vel_out = {k: np.empty(shapes[k], dtype=np.float64) for k in ordered}

    chunk_n = min(64_000_000, max(1, total_n))
    buf_t = np.empty(chunk_n, dtype=np.float64)
    buf_d = np.empty(chunk_n, dtype=np.float64)
    buf_v = np.empty(chunk_n, dtype=np.float64)

    t0 = time.perf_counter()
    d_sq_tot = 0.0
    v_sq_tot = 0.0
    s_sq_tot = 0.0

    # Build `(key_index, tensor_start, tensor_end, chunk_start, chunk_end)` spans for exact 64M chunks
    k_idx = 0
    k_off = 0

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sel_file = DILOCO_SEL_PATH
        if sel_source is not None:
            sel_file = td_p / "diloco_mutant.sel"
            sel_file.write_text(sel_source + "\n", encoding="utf-8")

        for off in range(0, total_n, chunk_n):
            n_cur = min(chunk_n, total_n - off)
            spans: list[tuple[str, int, int, int, int, bool]] = []
            filled = 0
            while filled < n_cur:
                k = ordered[k_idx]
                sz = sizes[k_idx]
                take = min(n_cur - filled, sz - k_off)
                t_flat = np.asarray(theta_f64[k], dtype=np.float64).reshape(-1)
                d_flat = np.asarray(delta_bar_f64[k], dtype=np.float64).reshape(-1)
                v_flat = np.asarray(vel_f64[k], dtype=np.float64).reshape(-1)
                buf_t[filled : filled + take] = t_flat[k_off : k_off + take]
                buf_d[filled : filled + take] = d_flat[k_off : k_off + take]
                buf_v[filled : filled + take] = v_flat[k_off : k_off + take]
                finishes_key = (k_off + take == sz)
                spans.append((k, k_off, k_off + take, filled, filled + take, finishes_key))
                filled += take
                if finishes_key:
                    k_idx += 1
                    k_off = 0
                else:
                    k_off += take

            in_npz = td_p / "outer_in.npz"
            out_npz = td_p / "outer_out.npz"
            _save_npz(
                in_npz,
                {
                    "Theta": buf_t[:n_cur],
                    "Delta": buf_d[:n_cur],
                    "Vel": buf_v[:n_cur],
                    "ETA": np.asarray(float(eta), dtype=np.float64),
                    "MU": np.asarray(float(mu), dtype=np.float64),
                },
            )
            _run_sel2metal(
                [
                    "run",
                    str(sel_file),
                    "theta_next",
                    "vel_next",
                    "delta_sq_norm",
                    "vel_sq_norm",
                    "step_sq_norm",
                    "--data",
                    str(in_npz),
                    "--backend",
                    "cpu",
                    "--out",
                    str(out_npz),
                ],
                binary=exe,
            )
            with np.load(out_npz, allow_pickle=False) as z:
                tn_chunk = np.asarray(z["theta_next"], dtype=np.float64).reshape(-1)
                vn_chunk = np.asarray(z["vel_next"], dtype=np.float64).reshape(-1)
                d_sq_tot += float(np.asarray(z["delta_sq_norm"]).reshape(-1)[0])
                v_sq_tot += float(np.asarray(z["vel_sq_norm"]).reshape(-1)[0])
                s_sq_tot += float(np.asarray(z["step_sq_norm"]).reshape(-1)[0])
                for k, ts0, ts1, cs0, cs1, fin in spans:
                    theta_out[k].reshape(-1)[ts0:ts1] = tn_chunk[cs0:cs1]
                    vel_out[k].reshape(-1)[ts0:ts1] = vn_chunk[cs0:cs1]
                    if fin and free_delta_in_place:
                        delta_bar_f64.pop(k, None)
            in_npz.unlink(missing_ok=True)
            out_npz.unlink(missing_ok=True)

    del buf_t, buf_d, buf_v
    dt = time.perf_counter() - t0
    return (
        theta_out,
        vel_out,
        OuterStepTelemetry(
            delta_l2_norm=math.sqrt(max(0.0, d_sq_tot)),
            vel_l2_norm=math.sqrt(max(0.0, v_sq_tot)),
            step_l2_norm=math.sqrt(max(0.0, s_sq_tot)),
            elapsed_s=dt,
        ),
    )


# ---------------------------------------------------------------------------
# Protocol Records: Shard Map, Worker Assignment, Worker Manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShardSlice:
    shard_id: int
    start_token: int
    end_token: int

    @property
    def num_tokens(self) -> int:
        return max(0, int(self.end_token) - int(self.start_token))


def build_contiguous_shards(total_tokens: int, num_shards: int, min_context_L: int = 128) -> tuple[ShardSlice, ...]:
    """Partition `[0, total_tokens)` into `num_shards` disjoint contiguous token shards."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    per = total_tokens // num_shards
    if per <= min_context_L + 4:
        raise ValueError(f"Corpus length {total_tokens} too small for {num_shards} shards at L={min_context_L}")
    shards: list[ShardSlice] = []
    for k in range(num_shards):
        s = k * per
        e = total_tokens if k == num_shards - 1 else (k + 1) * per
        shards.append(ShardSlice(shard_id=k, start_token=s, end_token=e))
    return tuple(shards)


@dataclass(frozen=True)
class WorkerManifest:
    round: int
    base_weights_sha256: str
    worker_id: str
    backend: str
    shard_id: int
    seed: int
    steps: int
    tokens: int
    batch_size: int
    local_step_start: int
    local_step_end: int
    mean_train_loss: float
    delta_file: str
    delta_file_sha256: str
    delta_tensors_sha256: str
    wire_dtype: str
    download_s: float = 0.0
    train_s: float = 0.0
    upload_s: float = 0.0
    bytes_downloaded: int = 0
    bytes_uploaded: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> WorkerManifest:
        return cls(
            round=int(d["round"]),
            base_weights_sha256=str(d["base_weights_sha256"]),
            worker_id=str(d["worker_id"]),
            backend=str(d["backend"]),
            shard_id=int(d["shard_id"]),
            seed=int(d["seed"]),
            steps=int(d["steps"]),
            tokens=int(d["tokens"]),
            batch_size=int(d["batch_size"]),
            local_step_start=int(d["local_step_start"]),
            local_step_end=int(d["local_step_end"]),
            mean_train_loss=float(d["mean_train_loss"]),
            delta_file=str(d["delta_file"]),
            delta_file_sha256=str(d["delta_file_sha256"]),
            delta_tensors_sha256=str(d["delta_tensors_sha256"]),
            wire_dtype=str(d["wire_dtype"]),
            download_s=float(d.get("download_s", 0.0)),
            train_s=float(d.get("train_s", 0.0)),
            upload_s=float(d.get("upload_s", 0.0)),
            bytes_downloaded=int(d.get("bytes_downloaded", 0)),
            bytes_uploaded=int(d.get("bytes_uploaded", 0)),
        )


# ---------------------------------------------------------------------------
# DiLoCo Hub (Single-File `float64` Checkpoint + Append-Only Ledger)
# ---------------------------------------------------------------------------


class DiLoCoHub:
    """File-backed DiLoCo Hub holding canonical `float64` weights, outer velocity, and ledger."""

    def __init__(
        self,
        hub_dir: Path,
        *,
        spec: RungSpec,
        vocab_size: int,
        model_name: str = "bpe",
        num_workers: int = 2,
        inner_steps_H: int = 250,
        total_steps_per_worker: int | None = None,
        eta: float = 0.7,
        mu: float = 0.9,
        wire_dtype: str = "float32",
        shards: tuple[ShardSlice, ...] | None = None,
        init_params: dict[str, np.ndarray] | None = None,
        seed: int = 0,
        max_delta_l2_norm: float | None = None,
        worker_overrides: dict[str, dict[str, int]] | None = None,
        aggregation_mode: Literal["token_weighted", "fednova", "norm_bounded_mix"] = "token_weighted",
        worker_mix_weights: dict[str, float] | None = None,
        sel_outer_source: str | None = None,
        binary: str | Path | None = None,
    ) -> None:
        self.hub_dir = Path(hub_dir)
        self.hub_dir.mkdir(parents=True, exist_ok=True)
        self.spec = spec
        self.vocab_size = int(vocab_size)
        self.model_name = model_name
        self.num_workers = int(num_workers)
        self.inner_steps_H = int(inner_steps_H)
        self.eta = float(eta)
        self.mu = float(mu)
        self.wire_dtype, self._wire_np_dtype = resolve_wire_dtype(wire_dtype)
        self.seed = int(seed)
        self.max_delta_l2_norm = max_delta_l2_norm
        self.worker_overrides = dict(worker_overrides or {})
        self.aggregation_mode = aggregation_mode
        self.worker_mix_weights = dict(worker_mix_weights or {})
        self.sel_outer_source = sel_outer_source
        self.binary = binary

        dims = spec.sel_data_dims(self.vocab_size)
        self.shapes = param_shapes(**{k: dims[k] for k in ("V", "L", "DM", "DK", "NH", "DH", "NL")})
        self.param_count = int(sum(math.prod(sh) for sh in self.shapes.values()))
        self.total_steps_per_worker = (
            int(total_steps_per_worker)
            if total_steps_per_worker is not None
            else max(1, spec.steps_for(get_model(model_name).default_chars_per_token) // self.num_workers)
        )
        self.shards = shards or tuple(
            ShardSlice(shard_id=k, start_token=0, end_token=0) for k in range(self.num_workers)
        )

        self.round: int = 0
        self.total_tokens_seen: int = 0
        self.ledger: list[dict[str, Any]] = []
        self.rejected_manifests: list[dict[str, Any]] = []
        self.disk_stream_threshold: int = int(os.environ.get("DILOCO_DISK_STREAM_PARAMS", "150000000"))

        requested_total_steps = int(self.total_steps_per_worker)
        if (self.hub_dir / "hub_checkpoint.npz").is_file():
            self._load_hub_checkpoint(
                self.hub_dir / "hub_checkpoint.npz",
                metadata_only=(self.param_count >= self.disk_stream_threshold),
            )
            if requested_total_steps > self.total_steps_per_worker:
                self.total_steps_per_worker = requested_total_steps
        else:
            if init_params is None:
                raw_init = init_params_via_sel2metal(
                    spec, self.vocab_size, seed=self.seed, model=self.model_name, binary=self.binary
                )
            else:
                raw_init = init_params
            self.theta: dict[str, np.ndarray] = {
                k: np.array(raw_init[k], dtype=np.float64, copy=True).reshape(sh)
                for k, sh in self.shapes.items()
            }
            self.vel: dict[str, np.ndarray] = {
                k: np.zeros(sh, dtype=np.float64) for k, sh in self.shapes.items()
            }
            self.save_hub_checkpoint()
            if self.param_count >= self.disk_stream_threshold:
                self.offload_ram()
            self.publish_round()

    @property
    def checkpoint_path(self) -> Path:
        return self.hub_dir / "hub_checkpoint.npz"

    @property
    def ledger_path(self) -> Path:
        return self.hub_dir / "ledger.jsonl"

    def round_dir(self, r: int | None = None) -> Path:
        rr = self.round if r is None else int(r)
        return self.hub_dir / "rounds" / f"round_{rr:06d}"

    def offload_ram(self) -> None:
        """Release canonical float64 `theta` & `vel` from Python RAM while GPU worker subprocesses execute."""
        if not self.theta and not self.vel:
            return
        if not self.checkpoint_path.is_file():
            self.save_hub_checkpoint()
        self.theta.clear()
        self.vel.clear()
        _release_process_memory()

    def ensure_loaded_ram(self) -> None:
        """Reload canonical float64 `theta` & `vel` from `hub_checkpoint.npz` if previously offloaded."""
        if not self.theta or not self.vel:
            live_steps = self.total_steps_per_worker
            live_eta = self.eta
            live_mu = self.mu
            self._load_hub_checkpoint(self.checkpoint_path)
            self.total_steps_per_worker = max(self.total_steps_per_worker, live_steps)
            self.eta = live_eta
            self.mu = live_mu

    @property
    def _disk_stream_mode(self) -> bool:
        return self.param_count >= self.disk_stream_threshold

    def load_theta_snapshot(self, *, dtype: Any = np.float64) -> dict[str, np.ndarray]:
        """Return a dictionary of canonical hub weights in `dtype` (streaming from disk if offloaded)."""
        dt = np.dtype(dtype)
        if self.theta:
            return {k: np.asarray(v, dtype=dt) for k, v in self.theta.items()}
        with np.load(self.checkpoint_path, allow_pickle=False) as z:
            return {
                k: np.array(z[f"p::{k}"], dtype=dt, copy=True).reshape(sh)
                for k, sh in self.shapes.items()
            }

    def latest_theta_f64_sha256(self) -> str:
        """Return the canonical float64 SHA-256 of `theta` without keeping 7.55 GB resident in RAM."""
        if self.theta:
            return compute_tensors_sha256(self.theta, "float64")
        if self.ledger and "theta_f64_sha256" in self.ledger[-1]:
            return str(self.ledger[-1]["theta_f64_sha256"])
        with np.load(self.checkpoint_path, allow_pickle=False) as z:
            meta = json.loads(bytes(np.asarray(z["meta_json"], dtype=np.uint8)).decode("utf-8"))
            return str(meta["theta_f64_sha256"])

    def save_hub_checkpoint(self) -> Path:
        """Write ALL hub state (`theta`, `vel` in `float64`, `round`, and `ledger`) into one atomic `.npz`."""
        self.ensure_loaded_ram()
        meta = {
            "rung": self.spec.name,
            "model_name": self.model_name,
            "vocab_size": self.vocab_size,
            "param_count": self.param_count,
            "round": self.round,
            "num_workers": self.num_workers,
            "inner_steps_H": self.inner_steps_H,
            "total_steps_per_worker": self.total_steps_per_worker,
            "eta": self.eta,
            "mu": self.mu,
            "wire_dtype": self.wire_dtype,
            "seed": self.seed,
            "total_tokens_seen": self.total_tokens_seen,
            "theta_f64_sha256": compute_tensors_sha256(self.theta, "float64"),
            "theta_wire_sha256": compute_tensors_sha256(self.theta, self.wire_dtype),
            "vel_f64_sha256": compute_tensors_sha256(self.vel, "float64"),
            "shards": [asdict(s) for s in self.shards],
        }
        ledger_text = "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in self.ledger)

        with _StreamingNpzWriter(self.checkpoint_path, compressed=False) as w:
            for k in sorted(self.shapes):
                w.write(f"p::{k}", np.ascontiguousarray(self.theta[k], dtype=np.float64))
                w.write(f"vel::{k}", np.ascontiguousarray(self.vel[k], dtype=np.float64))
            w.write("meta_json", np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8))
            w.write("ledger_jsonl", np.frombuffer(ledger_text.encode("utf-8"), dtype=np.uint8))
            w.commit()
        _atomic_write_bytes(self.ledger_path, ledger_text.encode("utf-8"))
        _atomic_write_json(self.hub_dir / "hub_status.json", meta)
        return self.checkpoint_path

    def _load_hub_checkpoint(self, ckpt_path: Path, *, metadata_only: bool = False) -> None:
        with np.load(ckpt_path, allow_pickle=False) as z:
            meta = json.loads(bytes(np.asarray(z["meta_json"], dtype=np.uint8)).decode("utf-8"))
            ledger_raw = bytes(np.asarray(z["ledger_jsonl"], dtype=np.uint8)).decode("utf-8")
            if metadata_only:
                self.theta = {}
                self.vel = {}
            else:
                self.theta = {
                    k: np.array(z[f"p::{k}"], dtype=np.float64, copy=True).reshape(sh)
                    for k, sh in self.shapes.items()
                }
                self.vel = {
                    k: np.array(z[f"vel::{k}"], dtype=np.float64, copy=True).reshape(sh)
                    for k, sh in self.shapes.items()
                }
        if not metadata_only:
            actual_sha = compute_tensors_sha256(self.theta, "float64")
            if actual_sha != meta["theta_f64_sha256"]:
                raise ValueError(
                    f"Hub checkpoint theta SHA-256 mismatch: expected {meta['theta_f64_sha256']}, got {actual_sha}"
                )
            actual_vel_sha = compute_tensors_sha256(self.vel, "float64")
            if actual_vel_sha != meta["vel_f64_sha256"]:
                raise ValueError(
                    f"Hub checkpoint vel SHA-256 mismatch: expected {meta['vel_f64_sha256']}, got {actual_vel_sha}"
                )
        self.round = int(meta["round"])
        self.eta = float(meta["eta"])
        self.mu = float(meta["mu"])
        self.wire_dtype, self._wire_np_dtype = resolve_wire_dtype(str(meta["wire_dtype"]))
        self.total_tokens_seen = int(meta["total_tokens_seen"])
        self.total_steps_per_worker = int(meta["total_steps_per_worker"])
        self.shards = tuple(ShardSlice(**s) for s in meta["shards"])
        self.ledger = [json.loads(ln) for ln in ledger_raw.splitlines() if ln.strip()]

    def publish_round(self) -> Path:
        """Publish `rounds/round_XXXXXX/shared_weights.npz` and `round_spec.json` (disk-streamed when offloaded!)."""
        rdir = self.round_dir(self.round)
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "inbox").mkdir(parents=True, exist_ok=True)
        weights_npz = rdir / "shared_weights.npz"

        wire_hasher = _IncrementalTensorsSha256(self.wire_dtype)
        f64_hasher = _IncrementalTensorsSha256("float64")
        if self.theta:
            with _StreamingNpzWriter(weights_npz, compressed=False) as w:
                for k in sorted(self.shapes):
                    t_f64 = np.ascontiguousarray(self.theta[k], dtype=np.float64)
                    f64_hasher.update(k, t_f64)
                    arr_w = np.ascontiguousarray(t_f64.astype(self._wire_np_dtype))
                    wire_hasher.update(k, arr_w)
                    w.write(f"p::{k}", arr_w)
                weights_bytes = w.commit()
        else:
            with _open_npz_nocache(self.checkpoint_path) as zc, _StreamingNpzWriter(
                weights_npz, compressed=False
            ) as w:
                for k in sorted(self.shapes):
                    sh = self.shapes[k]
                    t_f64 = np.ascontiguousarray(np.asarray(zc[f"p::{k}"], dtype=np.float64).reshape(sh))
                    f64_hasher.update(k, t_f64)
                    arr_w = np.ascontiguousarray(t_f64.astype(self._wire_np_dtype))
                    wire_hasher.update(k, arr_w)
                    w.write(f"p::{k}", arr_w)
                    del t_f64, arr_w
                weights_bytes = w.commit()
            _release_process_memory()
        base_wire_sha = wire_hasher.hexdigest()
        hub_theta_sha = f64_hasher.hexdigest()
        weights_file_sha = compute_file_sha256(weights_npz)

        done_steps_per_worker = self.round * self.inner_steps_H
        rem = max(0, self.total_steps_per_worker - done_steps_per_worker)
        step_budget = min(self.inner_steps_H, rem)
        warmup_per_worker = max(0, self.spec.warmup_steps // max(1, self.num_workers))

        assignments: dict[str, dict[str, Any]] = {}
        for k in range(self.num_workers):
            wid = f"worker_{k:02d}"
            sh = self.shards[k % len(self.shards)]
            ov = self.worker_overrides.get(wid, {})
            w_H = int(ov.get("steps", step_budget))
            w_batch = int(ov.get("batch_size", self.spec.batch))
            w_done = self.round * w_H
            w_horizon = int(ov.get("horizon_steps", max(self.total_steps_per_worker, w_done + w_H)))
            assignments[wid] = {
                "worker_id": wid,
                "shard_id": sh.shard_id,
                "shard_start_token": sh.start_token,
                "shard_end_token": sh.end_token,
                "seed": self.seed + k * 10_007,
                "steps": w_H,
                "batch_size": w_batch,
                "local_step_start": w_done,
                "horizon_steps": w_horizon,
                "warmup_steps": warmup_per_worker,
            }

        spec_obj = {
            "round": self.round,
            "rung": self.spec.name,
            "wire_dtype": self.wire_dtype,
            "shared_weights_file": weights_npz.name,
            "shared_weights_bytes": weights_bytes,
            "shared_weights_file_sha256": weights_file_sha,
            "base_weights_sha256": base_wire_sha,
            "hub_theta_f64_sha256": hub_theta_sha,
            "assignments": assignments,
        }
        _atomic_write_json(rdir / "round_spec.json", spec_obj)
        _atomic_write_json(self.hub_dir / "current_round.json", {"round": self.round, "round_dir": str(rdir)})
        self.prune_old_round_npz(keep_recent_rounds=2)
        return rdir

    def prune_old_round_npz(self, *, keep_recent_rounds: int = 2) -> int:
        """Delete obsolete per-round `.npz` snapshots older than `self.round - (keep_recent_rounds - 1)`.

        Preserves `round_spec.json` and manifest `.json` audit trails while preventing multi-gigabyte
        `shared_weights.npz` and `delta_worker_*.npz` archives from accumulating across hundreds of rounds.
        """
        keep_floor = max(0, self.round - max(1, int(keep_recent_rounds)) + 1)
        freed_bytes = 0
        rounds_root = self.hub_dir / "rounds"
        if rounds_root.is_dir():
            for old_dir in sorted(rounds_root.glob("round_*")):
                parts = old_dir.name.split("_")
                if len(parts) != 2 or not parts[1].isdigit():
                    continue
                if int(parts[1]) >= keep_floor:
                    continue
                for npz_path in old_dir.rglob("*.npz"):
                    try:
                        freed_bytes += npz_path.stat().st_size
                        npz_path.unlink()
                    except OSError:
                        pass
        merged_inbox = self.hub_dir / "online_inbox" / "merged"
        if merged_inbox.is_dir():
            for npz_path in merged_inbox.glob("*.npz"):
                try:
                    freed_bytes += npz_path.stat().st_size
                    npz_path.unlink()
                except OSError:
                    pass
        return freed_bytes

    def _close_round_disk_streamed(
        self,
        *,
        quorum: int | None = None,
        preserve_deltas_for_replay: bool = True,
    ) -> dict[str, Any]:
        """100% Disk-Streamed DiLoCo Outer Combination (`<450 MB` RAM for 943M+ models instead of `30+ GB`).

        Streams `theta` and `vel` tensor-by-tensor directly from `hub_checkpoint.npz` on disk together
        with accepted `delta_worker_*.npz` files on disk through `src/models/diloco.sel`, writing the
        updated `hub_checkpoint.npz` directly back to disk with zero full-model dictionaries in RAM.
        """
        if self.theta or self.vel:
            self.offload_ram()

        rdir = self.round_dir(self.round)
        spec_obj = json.loads((rdir / "round_spec.json").read_text(encoding="utf-8"))
        expected_base_sha = str(spec_obj["base_weights_sha256"])
        inbox = rdir / "inbox"
        manifest_paths = sorted(inbox.glob("manifest_*.json"))
        req_quorum = self.num_workers if quorum is None else max(1, int(quorum))
        ordered_keys = sorted(self.shapes)

        accepted_meta: list[tuple[WorkerManifest, Path, np.dtype]] = []
        rejected: list[dict[str, Any]] = []
        worker_norms: dict[str, float] = {}

        # Pass 1: Validate worker delta `.npz` archives on disk one tensor at a time (`<=103 MB` peak RAM)
        for mp in manifest_paths:
            raw = json.loads(mp.read_text(encoding="utf-8"))
            wm = WorkerManifest.from_dict(raw)
            if wm.round != self.round:
                rejected.append({"worker_id": wm.worker_id, "reason": f"stale_round:{wm.round}!={self.round}"})
                continue
            if wm.base_weights_sha256 != expected_base_sha:
                rejected.append({"worker_id": wm.worker_id, "reason": "stale_base_weights_sha256"})
                continue
            if wm.tokens <= 0 or wm.steps <= 0:
                rejected.append({"worker_id": wm.worker_id, "reason": "non_positive_tokens_or_steps"})
                continue
            if not math.isfinite(wm.mean_train_loss) or wm.mean_train_loss <= 0.0:
                rejected.append({"worker_id": wm.worker_id, "reason": f"invalid_mean_train_loss:{wm.mean_train_loss}"})
                continue

            delta_path = inbox / wm.delta_file
            if not delta_path.is_file():
                rejected.append({"worker_id": wm.worker_id, "reason": "missing_delta_file"})
                continue
            if compute_file_sha256(delta_path) != wm.delta_file_sha256:
                rejected.append({"worker_id": wm.worker_id, "reason": "delta_file_sha256_mismatch"})
                continue

            _, w_dt = resolve_wire_dtype(wm.wire_dtype)
            d_hasher = _IncrementalTensorsSha256(wm.wire_dtype)
            sq_sum = 0.0
            finite_ok = True
            seen_cnt = 0
            with _open_npz_nocache(delta_path) as zd:
                z_files = set(zd.files)
                for k in ordered_keys:
                    key = f"d::{k}"
                    if key not in z_files:
                        finite_ok = False
                        break
                    arr = np.asarray(zd[key], dtype=w_dt).reshape(self.shapes[k])
                    if not np.all(np.isfinite(arr)):
                        finite_ok = False
                        break
                    d_hasher.update(k, arr)
                    af = arr.astype(np.float64).reshape(-1)
                    sq_sum += float(np.dot(af, af))
                    seen_cnt += 1
                    del arr, af
            if not finite_ok or seen_cnt != len(self.shapes):
                rejected.append({"worker_id": wm.worker_id, "reason": "corrupt_or_non_finite_delta_tensors"})
                continue
            if d_hasher.hexdigest() != wm.delta_tensors_sha256:
                rejected.append({"worker_id": wm.worker_id, "reason": "delta_tensors_sha256_mismatch"})
                continue
            d_norm = math.sqrt(max(0.0, sq_sum))
            if self.max_delta_l2_norm is not None and d_norm > self.max_delta_l2_norm:
                rejected.append({"worker_id": wm.worker_id, "reason": f"delta_norm_exceeded:{d_norm:.4f}>{self.max_delta_l2_norm}"})
                continue

            worker_norms[wm.worker_id] = d_norm
            accepted_meta.append((wm, delta_path, w_dt))

        self.rejected_manifests.extend(rejected)
        if len(accepted_meta) < req_quorum:
            raise RuntimeError(
                f"Round {self.round} has only {len(accepted_meta)}/{req_quorum} valid worker deltas (rejected={rejected})"
            )

        t_hub0 = time.perf_counter()
        accepted_wms = [wm for wm, _, _ in accepted_meta]
        total_round_tokens = sum(wm.tokens for wm in accepted_wms)
        if self.aggregation_mode == "norm_bounded_mix":
            raw_p = [float(self.worker_mix_weights.get(wm.worker_id, 1.0 / float(len(accepted_wms)))) for wm in accepted_wms]
            p_sum = max(1e-12, sum(raw_p))
            weights = [x / p_sum for x in raw_p]
        elif self.aggregation_mode == "fednova":
            raw_p = [float(self.worker_mix_weights.get(wm.worker_id, 1.0 / float(len(accepted_wms)))) for wm in accepted_wms]
            p_sum = max(1e-12, sum(raw_p))
            p_norm = [x / p_sum for x in raw_p]
            tau_eff = sum(p_i * float(wm.steps) for p_i, wm in zip(p_norm, accepted_wms))
            weights = [tau_eff * p_i / float(max(1, wm.steps)) for p_i, wm in zip(p_norm, accepted_wms)]
        else:
            weights = [float(wm.tokens) / float(total_round_tokens) for wm in accepted_wms]

        pairwise_cosines: dict[str, float] = {}
        for i in range(len(accepted_meta)):
            for j in range(i + 1, len(accepted_meta)):
                wm_i, path_i, dt_i = accepted_meta[i]
                wm_j, path_j, dt_j = accepted_meta[j]
                ni = worker_norms[wm_i.worker_id]
                nj = worker_norms[wm_j.worker_id]
                pair_key = f"{wm_i.worker_id}_vs_{wm_j.worker_id}"
                if ni > 1e-15 and nj > 1e-15:
                    dot_ij = 0.0
                    with np.load(path_i, allow_pickle=False) as zi, np.load(path_j, allow_pickle=False) as zj:
                        for k in ordered_keys:
                            vi = np.asarray(zi[f"d::{k}"], dtype=dt_i).astype(np.float64).reshape(-1)
                            vj = np.asarray(zj[f"d::{k}"], dtype=dt_j).astype(np.float64).reshape(-1)
                            dot_ij += float(np.dot(vi, vj))
                            del vi, vj
                    pairwise_cosines[pair_key] = float(dot_ij / (ni * nj))
                else:
                    pairwise_cosines[pair_key] = 0.0

        # Pass 2: Stream tensor groups (<=16M floats = <=128 MB per buffer) from disk -> `diloco.sel` -> new `hub_checkpoint.npz` on disk!
        exe = find_sel2metal(self.binary)
        key_batches: list[list[str]] = []
        cur_batch: list[str] = []
        cur_elems = 0
        for k in ordered_keys:
            sz = int(math.prod(self.shapes[k]))
            if cur_batch and (cur_elems + sz > 64_000_000):
                key_batches.append(cur_batch)
                cur_batch = [k]
                cur_elems = sz
            else:
                cur_batch.append(k)
                cur_elems += sz
        if cur_batch:
            key_batches.append(cur_batch)

        max_batch_elems = max(sum(int(math.prod(self.shapes[k])) for k in b) for b in key_batches)
        buf_t = np.empty(max_batch_elems, dtype=np.float64)
        buf_d = np.empty(max_batch_elems, dtype=np.float64)
        buf_v = np.empty(max_batch_elems, dtype=np.float64)

        theta_prev_hasher = _IncrementalTensorsSha256("float64")
        theta_next_hasher = _IncrementalTensorsSha256("float64")
        theta_wire_hasher = _IncrementalTensorsSha256(self.wire_dtype)
        vel_next_hasher = _IncrementalTensorsSha256("float64")

        d_sq_tot = 0.0
        v_sq_tot = 0.0
        s_sq_tot = 0.0
        t_sel0 = time.perf_counter()

        z_worker_readers = [_open_npz_nocache(dp) for _, dp, _ in accepted_meta]
        z_workers = [zr.__enter__() for zr in z_worker_readers]
        try:
            with _open_npz_nocache(self.checkpoint_path) as z_ckpt, tempfile.TemporaryDirectory() as td, _StreamingNpzWriter(
                self.checkpoint_path, compressed=False
            ) as ckpt_writer:
                td_p = Path(td)
                sel_file = DILOCO_SEL_PATH
                if self.sel_outer_source is not None:
                    sel_file = td_p / "diloco_mutant.sel"
                    sel_file.write_text(self.sel_outer_source + "\n", encoding="utf-8")

                for b_keys in key_batches:
                    n_cur = 0
                    spans: list[tuple[str, int, int]] = []
                    for k in b_keys:
                        sh = self.shapes[k]
                        sz = int(math.prod(sh))
                        t_arr = np.ascontiguousarray(np.asarray(z_ckpt[f"p::{k}"], dtype=np.float64).reshape(sh))
                        v_arr = np.ascontiguousarray(np.asarray(z_ckpt[f"vel::{k}"], dtype=np.float64).reshape(sh))
                        theta_prev_hasher.update(k, t_arr)
                        buf_t[n_cur : n_cur + sz] = t_arr.reshape(-1)
                        buf_v[n_cur : n_cur + sz] = v_arr.reshape(-1)
                        buf_d[n_cur : n_cur + sz] = 0.0
                        for idx_w, w_i in enumerate(weights):
                            _, _, dt_w = accepted_meta[idx_w]
                            dw = np.asarray(z_workers[idx_w][f"d::{k}"], dtype=dt_w).astype(np.float64).reshape(-1)
                            buf_d[n_cur : n_cur + sz] += w_i * dw
                            del dw
                        spans.append((k, n_cur, n_cur + sz))
                        n_cur += sz
                        del t_arr, v_arr

                    in_npz = td_p / "outer_in.npz"
                    out_npz = td_p / "outer_out.npz"
                    _save_npz(
                        in_npz,
                        {
                            "Theta": buf_t[:n_cur],
                            "Delta": buf_d[:n_cur],
                            "Vel": buf_v[:n_cur],
                            "ETA": np.asarray(float(self.eta), dtype=np.float64),
                            "MU": np.asarray(float(self.mu), dtype=np.float64),
                        },
                    )
                    _run_sel2metal(
                        [
                            "run",
                            str(sel_file),
                            "theta_next",
                            "vel_next",
                            "delta_sq_norm",
                            "vel_sq_norm",
                            "step_sq_norm",
                            "--data",
                            str(in_npz),
                            "--backend",
                            "cpu",
                            "--out",
                            str(out_npz),
                        ],
                        binary=exe,
                    )
                    with np.load(out_npz, allow_pickle=False) as z_out:
                        tn_chunk = np.asarray(z_out["theta_next"], dtype=np.float64).reshape(-1)
                        vn_chunk = np.asarray(z_out["vel_next"], dtype=np.float64).reshape(-1)
                        d_sq_tot += float(np.asarray(z_out["delta_sq_norm"]).reshape(-1)[0])
                        v_sq_tot += float(np.asarray(z_out["vel_sq_norm"]).reshape(-1)[0])
                        s_sq_tot += float(np.asarray(z_out["step_sq_norm"]).reshape(-1)[0])
                        for k, s0, s1 in spans:
                            sh = self.shapes[k]
                            tk_next = np.ascontiguousarray(tn_chunk[s0:s1].reshape(sh), dtype=np.float64)
                            vk_next = np.ascontiguousarray(vn_chunk[s0:s1].reshape(sh), dtype=np.float64)
                            theta_next_hasher.update(k, tk_next)
                            theta_wire_hasher.update(k, tk_next.astype(self._wire_np_dtype))
                            vel_next_hasher.update(k, vk_next)
                            ckpt_writer.write(f"p::{k}", tk_next)
                            ckpt_writer.write(f"vel::{k}", vk_next)
                            del tk_next, vk_next
                        del tn_chunk, vn_chunk
                    in_npz.unlink(missing_ok=True)
                    out_npz.unlink(missing_ok=True)

                outer_sel_s = time.perf_counter() - t_sel0
                hub_step_s = time.perf_counter() - t_hub0
                self.total_tokens_seen += int(total_round_tokens)
                closed_round = self.round
                self.round += 1

                max_train_s = max(wm.train_s for wm in accepted_wms)
                max_dl_s = max(wm.download_s for wm in accepted_wms)
                max_ul_s = max(wm.upload_s for wm in accepted_wms)
                non_train_s = max_dl_s + max_ul_s + hub_step_s
                round_total_s = max_train_s + non_train_s
                overhead_frac = (non_train_s / round_total_s) if round_total_s > 1e-12 else 0.0
                bytes_transferred = sum(wm.bytes_downloaded + wm.bytes_uploaded for wm in accepted_wms)

                theta_next_sha = theta_next_hasher.hexdigest()
                vel_next_sha = vel_next_hasher.hexdigest()
                theta_wire_sha = theta_wire_hasher.hexdigest()

                ledger_entry = {
                    "round": closed_round,
                    "next_round": self.round,
                    "accepted_workers": [wm.to_dict() for wm in accepted_wms],
                    "rejected_workers": rejected,
                    "token_weights": {accepted_wms[i].worker_id: weights[i] for i in range(len(accepted_wms))},
                    "round_tokens": int(total_round_tokens),
                    "cumulative_tokens_seen": int(self.total_tokens_seen),
                    "theta_prev_f64_sha256": theta_prev_hasher.hexdigest(),
                    "theta_next_f64_sha256": theta_next_sha,
                    "vel_next_f64_sha256": vel_next_sha,
                    "worker_delta_l2_norms": worker_norms,
                    "averaged_delta_l2_norm": math.sqrt(max(0.0, d_sq_tot)),
                    "outer_vel_l2_norm": math.sqrt(max(0.0, v_sq_tot)),
                    "outer_step_l2_norm": math.sqrt(max(0.0, s_sq_tot)),
                    "pairwise_delta_cosines": pairwise_cosines,
                    "timing": {
                        "max_download_s": max_dl_s,
                        "max_train_s": max_train_s,
                        "max_upload_s": max_ul_s,
                        "hub_step_s": hub_step_s,
                        "outer_sel_cpu_s": outer_sel_s,
                        "round_wall_s": round_total_s,
                        "overhead_fraction": overhead_frac,
                    },
                    "bytes_transferred": int(bytes_transferred),
                }
                self.ledger.append(ledger_entry)
                meta = {
                    "rung": self.spec.name,
                    "model_name": self.model_name,
                    "vocab_size": self.vocab_size,
                    "param_count": self.param_count,
                    "round": self.round,
                    "num_workers": self.num_workers,
                    "inner_steps_H": self.inner_steps_H,
                    "total_steps_per_worker": self.total_steps_per_worker,
                    "eta": self.eta,
                    "mu": self.mu,
                    "wire_dtype": self.wire_dtype,
                    "seed": self.seed,
                    "total_tokens_seen": self.total_tokens_seen,
                    "theta_f64_sha256": theta_next_sha,
                    "theta_wire_sha256": theta_wire_sha,
                    "vel_f64_sha256": vel_next_sha,
                    "shards": [asdict(s) for s in self.shards],
                }
                ledger_text = "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in self.ledger)
                ckpt_writer.write("meta_json", np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8))
                ckpt_writer.write("ledger_jsonl", np.frombuffer(ledger_text.encode("utf-8"), dtype=np.uint8))
                ckpt_writer.commit()
                _atomic_write_bytes(self.ledger_path, ledger_text.encode("utf-8"))
                _atomic_write_json(self.hub_dir / "hub_status.json", meta)
        finally:
            for zr in z_worker_readers:
                try:
                    zr.__exit__(None, None, None)
                except Exception:
                    pass
            del buf_t, buf_d, buf_v
            _release_process_memory()

        if not preserve_deltas_for_replay:
            for wm in accepted_wms:
                (inbox / wm.delta_file).unlink(missing_ok=True)

        done_steps = self.round * self.inner_steps_H
        if done_steps < self.total_steps_per_worker:
            self.publish_round()

        return ledger_entry

    def close_round(
        self,
        *,
        quorum: int | None = None,
        preserve_deltas_for_replay: bool = True,
        heldout_screen_fn: Any | None = None,
    ) -> dict[str, Any]:
        """Screen inbox manifests for current round, average deltas weighted by tokens, and step `diloco.sel`."""
        if heldout_screen_fn is None and self.param_count >= self.disk_stream_threshold:
            return self._close_round_disk_streamed(
                quorum=quorum,
                preserve_deltas_for_replay=preserve_deltas_for_replay,
            )
        self.ensure_loaded_ram()
        rdir = self.round_dir(self.round)
        spec_obj = json.loads((rdir / "round_spec.json").read_text(encoding="utf-8"))
        expected_base_sha = str(spec_obj["base_weights_sha256"])
        inbox = rdir / "inbox"

        manifest_paths = sorted(inbox.glob("manifest_*.json"))
        req_quorum = self.num_workers if quorum is None else max(1, int(quorum))

        accepted: list[ tuple[WorkerManifest, dict[str, np.ndarray]] ] = []
        rejected: list[dict[str, Any]] = []

        # Only allocate 7 GiB `base_wire_theta` when `heldout_screen_fn` actually uses it!
        base_wire_theta: dict[str, np.ndarray] = {}
        if heldout_screen_fn is not None:
            with np.load(rdir / spec_obj["shared_weights_file"], allow_pickle=False) as zw:
                for k, sh in self.shapes.items():
                    base_wire_theta[k] = np.asarray(zw[f"p::{k}"], dtype=np.float64).reshape(sh)

        for mp in manifest_paths:
            raw = json.loads(mp.read_text(encoding="utf-8"))
            wm = WorkerManifest.from_dict(raw)
            if wm.round != self.round:
                rejected.append({"worker_id": wm.worker_id, "reason": f"stale_round:{wm.round}!={self.round}"})
                continue
            if wm.base_weights_sha256 != expected_base_sha:
                rejected.append({"worker_id": wm.worker_id, "reason": "stale_base_weights_sha256"})
                continue
            if wm.tokens <= 0 or wm.steps <= 0:
                rejected.append({"worker_id": wm.worker_id, "reason": "non_positive_tokens_or_steps"})
                continue
            if not math.isfinite(wm.mean_train_loss) or wm.mean_train_loss <= 0.0:
                rejected.append({"worker_id": wm.worker_id, "reason": f"invalid_mean_train_loss:{wm.mean_train_loss}"})
                continue

            delta_path = inbox / wm.delta_file
            if not delta_path.is_file():
                rejected.append({"worker_id": wm.worker_id, "reason": "missing_delta_file"})
                continue
            actual_file_sha = compute_file_sha256(delta_path)
            if actual_file_sha != wm.delta_file_sha256:
                rejected.append({"worker_id": wm.worker_id, "reason": "delta_file_sha256_mismatch"})
                continue

            _, w_dt = resolve_wire_dtype(wm.wire_dtype)
            raw_delta: dict[str, np.ndarray] = {}
            finite_ok = True
            with np.load(delta_path, allow_pickle=False) as zd:
                for k, sh in self.shapes.items():
                    key = f"d::{k}"
                    if key not in zd.files:
                        finite_ok = False
                        break
                    arr = np.asarray(zd[key], dtype=w_dt).reshape(sh)
                    if not np.all(np.isfinite(arr)):
                        finite_ok = False
                        break
                    raw_delta[k] = arr
            if not finite_ok or len(raw_delta) != len(self.shapes):
                rejected.append({"worker_id": wm.worker_id, "reason": "corrupt_or_non_finite_delta_tensors"})
                continue

            actual_tensor_sha = compute_tensors_sha256(raw_delta, wm.wire_dtype)
            if actual_tensor_sha != wm.delta_tensors_sha256:
                rejected.append({"worker_id": wm.worker_id, "reason": "delta_tensors_sha256_mismatch"})
                continue

            delta_f64 = {k: np.asarray(v, dtype=np.float64) for k, v in raw_delta.items()}
            d_norm = math.sqrt(sum(float(np.sum(v * v)) for v in delta_f64.values()))
            if self.max_delta_l2_norm is not None and d_norm > self.max_delta_l2_norm:
                rejected.append(
                    {"worker_id": wm.worker_id, "reason": f"delta_norm_exceeded:{d_norm:.4f}>{self.max_delta_l2_norm}"}
                )
                continue

            if heldout_screen_fn is not None:
                cand_theta = {k: base_wire_theta[k] - delta_f64[k] for k in self.shapes}
                if not bool(heldout_screen_fn(self.theta, cand_theta, wm)):
                    rejected.append({"worker_id": wm.worker_id, "reason": "heldout_screen_rejected"})
                    continue

            accepted.append((wm, delta_f64))

        self.rejected_manifests.extend(rejected)
        if len(accepted) < req_quorum:
            raise RuntimeError(
                f"Round {self.round} has only {len(accepted)}/{req_quorum} valid worker deltas "
                f"(rejected={rejected})"
            )

        t_hub0 = time.perf_counter()
        total_round_tokens = sum(wm.tokens for wm, _ in accepted)
        if self.aggregation_mode == "norm_bounded_mix":
            # Direct convex specialist mixing without FedNova 1/H_i AdamW amplification:
            # caps any specialist worker's weighted displacement norm to its target share `p_i`
            # so a narrow synthetic task never hijacks conversational register!
            raw_p = [
                float(self.worker_mix_weights.get(wm.worker_id, 1.0 / float(len(accepted))))
                for wm, _ in accepted
            ]
            p_sum = max(1e-12, sum(raw_p))
            weights = [x / p_sum for x in raw_p]
        elif self.aggregation_mode == "fednova":
            # FedNova (Wang et al., NeurIPS 2020) heterogeneous-step normalization:
            #   delta_bar = tau_eff * sum_i p_i * (delta_i / H_i),  tau_eff = sum_i p_i * H_i
            raw_p = [
                float(self.worker_mix_weights.get(wm.worker_id, 1.0 / float(len(accepted))))
                for wm, _ in accepted
            ]
            p_sum = max(1e-12, sum(raw_p))
            p_norm = [x / p_sum for x in raw_p]
            tau_eff = sum(p_i * float(wm.steps) for p_i, (wm, _) in zip(p_norm, accepted))
            weights = [
                tau_eff * p_i / float(max(1, wm.steps))
                for p_i, (wm, _) in zip(p_norm, accepted)
            ]
        else:
            weights = [float(wm.tokens) / float(total_round_tokens) for wm, _ in accepted]

        # Compute per-worker delta norms and pairwise cosines tensor-by-tensor (zero 7 GiB flat_deltas copy!)
        ordered_keys = sorted(self.shapes)
        worker_norms: dict[str, float] = {}
        for i, (wm_i, df_i) in enumerate(accepted):
            sq_sum = 0.0
            for k in ordered_keys:
                v_flat = df_i[k].reshape(-1)
                sq_sum += float(np.dot(v_flat, v_flat))
            worker_norms[wm_i.worker_id] = math.sqrt(max(0.0, sq_sum))

        pairwise_cosines: dict[str, float] = {}
        for i in range(len(accepted)):
            for j in range(i + 1, len(accepted)):
                ni = worker_norms[accepted[i][0].worker_id]
                nj = worker_norms[accepted[j][0].worker_id]
                pair_key = f"{accepted[i][0].worker_id}_vs_{accepted[j][0].worker_id}"
                if ni > 1e-15 and nj > 1e-15:
                    dot_ij = 0.0
                    df_i = accepted[i][1]
                    df_j = accepted[j][1]
                    for k in ordered_keys:
                        dot_ij += float(np.dot(df_i[k].reshape(-1), df_j[k].reshape(-1)))
                    pairwise_cosines[pair_key] = float(dot_ij / (ni * nj))
                else:
                    pairwise_cosines[pair_key] = 0.0

        # Token-weighted average delta in float64 (reusing single-worker dict in-place when K=1!)
        accepted_wms = [wm for wm, _ in accepted]
        if len(accepted) == 1 and abs(weights[0] - 1.0) < 1e-12:
            delta_bar = accepted[0][1]
            accepted.clear()
        else:
            delta_bar = {}
            for k, sh in self.shapes.items():
                acc_k = np.zeros(sh, dtype=np.float64)
                for w_i, (_, df64) in zip(weights, accepted):
                    acc_k += w_i * df64.pop(k)
                delta_bar[k] = acc_k
            accepted.clear()
        gc.collect()

        theta_prev_sha = compute_tensors_sha256(self.theta, "float64")
        theta_next, vel_next, outer_tel = run_diloco_outer_step_sel(
            self.theta,
            delta_bar,
            self.vel,
            self.shapes,
            eta=self.eta,
            mu=self.mu,
            sel_source=self.sel_outer_source,
            binary=self.binary,
            in_place=True,
            free_delta_in_place=True,
        )
        gc.collect()
        hub_step_s = time.perf_counter() - t_hub0

        self.theta = theta_next
        self.vel = vel_next
        self.total_tokens_seen += int(total_round_tokens)
        closed_round = self.round
        self.round += 1

        max_train_s = max(wm.train_s for wm in accepted_wms)
        max_dl_s = max(wm.download_s for wm in accepted_wms)
        max_ul_s = max(wm.upload_s for wm in accepted_wms)
        non_train_s = max_dl_s + max_ul_s + hub_step_s
        round_total_s = max_train_s + non_train_s
        overhead_frac = (non_train_s / round_total_s) if round_total_s > 1e-12 else 0.0
        bytes_transferred = sum(wm.bytes_downloaded + wm.bytes_uploaded for wm in accepted_wms)

        ledger_entry = {
            "round": closed_round,
            "next_round": self.round,
            "accepted_workers": [wm.to_dict() for wm in accepted_wms],
            "rejected_workers": rejected,
            "token_weights": {accepted_wms[i].worker_id: weights[i] for i in range(len(accepted_wms))},
            "round_tokens": int(total_round_tokens),
            "cumulative_tokens_seen": int(self.total_tokens_seen),
            "theta_prev_f64_sha256": theta_prev_sha,
            "theta_next_f64_sha256": compute_tensors_sha256(self.theta, "float64"),
            "vel_next_f64_sha256": compute_tensors_sha256(self.vel, "float64"),
            "worker_delta_l2_norms": worker_norms,
            "averaged_delta_l2_norm": outer_tel.delta_l2_norm,
            "outer_vel_l2_norm": outer_tel.vel_l2_norm,
            "outer_step_l2_norm": outer_tel.step_l2_norm,
            "pairwise_delta_cosines": pairwise_cosines,
            "timing": {
                "max_download_s": max_dl_s,
                "max_train_s": max_train_s,
                "max_upload_s": max_ul_s,
                "hub_step_s": hub_step_s,
                "outer_sel_cpu_s": outer_tel.elapsed_s,
                "round_wall_s": round_total_s,
                "overhead_fraction": overhead_frac,
            },
            "bytes_transferred": int(bytes_transferred),
        }
        self.ledger.append(ledger_entry)
        self.save_hub_checkpoint()

        if not preserve_deltas_for_replay:
            for wm in accepted_wms:
                (inbox / wm.delta_file).unlink(missing_ok=True)

        done_steps = self.round * self.inner_steps_H
        if done_steps < self.total_steps_per_worker:
            self.publish_round()

        return ledger_entry


def replay_hub_from_logged_deltas(
    hub_dir: Path,
    *,
    init_theta_f64: dict[str, np.ndarray],
    shapes: dict[str, tuple[int, ...]],
    eta: float,
    mu: float,
    binary: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Deterministically replay every outer step in `ledger.jsonl` from logged worker delta `.npz` files."""
    hub_dir = Path(hub_dir)
    theta = {k: np.array(init_theta_f64[k], dtype=np.float64, copy=True) for k in shapes}
    vel = {k: np.zeros(sh, dtype=np.float64) for k, sh in shapes.items()}

    entries = [
        json.loads(ln)
        for ln in (hub_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    for entry in entries:
        r = int(entry["round"])
        inbox = hub_dir / "rounds" / f"round_{r:06d}" / "inbox"
        wms = [WorkerManifest.from_dict(d) for d in entry["accepted_workers"]]
        tot_tok = sum(w.tokens for w in wms)
        delta_bar = {k: np.zeros(sh, dtype=np.float64) for k, sh in shapes.items()}
        for wm in wms:
            _, w_dt = resolve_wire_dtype(wm.wire_dtype)
            with np.load(inbox / wm.delta_file, allow_pickle=False) as zd:
                for k, sh in shapes.items():
                    delta_bar[k] += (float(wm.tokens) / float(tot_tok)) * np.asarray(
                        zd[f"d::{k}"], dtype=w_dt
                    ).reshape(sh).astype(np.float64)
        theta, vel, _ = run_diloco_outer_step_sel(
            theta, delta_bar, vel, shapes, eta=eta, mu=mu, binary=binary
        )
        sha = compute_tensors_sha256(theta, "float64")
        if sha != entry["theta_next_f64_sha256"]:
            raise ValueError(
                f"Ledger replay mismatch at round {r}: expected {entry['theta_next_f64_sha256']}, got {sha}"
            )
    return theta


# ---------------------------------------------------------------------------
# DiLoCo Worker (Persistent Local AdamW State + Crash-Resilient Resume)
# ---------------------------------------------------------------------------


class DiLoCoWorker:
    """Outbound-only DiLoCo worker backed by `sel2metal` (`metal-*`, `cuda-*`, or `cpu`)."""

    def __init__(
        self,
        worker_id: str,
        *,
        worker_dir: Path,
        spec: RungSpec,
        corpus: ShardedCorpus,
        shard_stream: np.ndarray,
        shard_id: int,
        backend: str = "metal-f32",
        model_name: str = "bpe",
        wire_dtype: str = "float32",
        seed: int = 0,
        Xte_eval: np.ndarray | None = None,
        Yte_eval: np.ndarray | None = None,
        binary: str | Path | None = None,
    ) -> None:
        self.worker_id = str(worker_id)
        self.worker_dir = Path(worker_dir)
        self.worker_dir.mkdir(parents=True, exist_ok=True)
        self.spec = spec
        self.corpus = corpus
        self.shard_stream = shard_stream
        self.shard_id = int(shard_id)
        self.backend_label = backend
        self.s2m_backend = parse_sel2metal_backend_flag(backend)
        self.model_name = model_name
        self.variant = get_model(model_name)
        self.wire_dtype, self._wire_np_dtype = resolve_wire_dtype(wire_dtype)
        self.seed = int(seed)
        self.binary = binary

        dims = spec.sel_data_dims(corpus.vocab_size)
        self.shapes = param_shapes(**{k: dims[k] for k in ("V", "L", "DM", "DK", "NH", "DH", "NL")})
        self.param_count = int(sum(math.prod(sh) for sh in self.shapes.values()))
        # Keep Python np.savez staging archives strictly under Python's 2.0 GiB ZIP64 threshold
        # (`3 * 104.18M * 4B = 1.25 GB << 2.0 GiB`), while keeping float64 for <=80M f64 parity tests.
        self._staging_dtype = (
            np.float32
            if (self.s2m_backend in ("metal-f32", "cuda-f32", "cuda-tc") or self.param_count > 80_000_000)
            else np.float64
        )
        if self.param_count > 250_000_000:
            self.opt_m: dict[str, np.ndarray] = {}
            self.opt_v: dict[str, np.ndarray] = {}
        else:
            self.opt_m = {k: np.zeros(sh, dtype=self._staging_dtype) for k, sh in self.shapes.items()}
            self.opt_v = {k: np.zeros(sh, dtype=self._staging_dtype) for k, sh in self.shapes.items()}
        self.local_step: int = 0

        small_cap = spec.batch if spec.L >= 1024 else max(spec.batch, 16)
        if Xte_eval is not None and Yte_eval is not None:
            self.Xte_small = np.ascontiguousarray(Xte_eval[: min(len(Xte_eval), small_cap)])
            self.Yte_small = np.ascontiguousarray(Yte_eval[: min(len(Yte_eval), small_cap)])
        else:
            X_h, Y_h = make_eval_windows(corpus.open_hold(), spec.L, max_windows=small_cap, stride=spec.L2)
            self.Xte_small = X_h
            self.Yte_small = Y_h

        if self.local_state_path.is_file():
            if self.param_count > 250_000_000:
                # Lazy-load 7 GiB AdamW state only during `execute_round` staging to keep idle worker RAM ~0 B
                with np.load(self.local_state_path, allow_pickle=False) as z:
                    self.local_step = int(np.asarray(z["local_step"]).reshape(-1)[0])
                self.opt_m.clear()
                self.opt_v.clear()
            else:
                self._load_local_state()
        elif self.param_count > 250_000_000:
            self.opt_m.clear()
            self.opt_v.clear()

    @property
    def local_state_path(self) -> Path:
        return self.worker_dir / f"{self.worker_id}_adamw_state.npz"

    def save_local_state(self) -> None:
        arrays: dict[str, np.ndarray] = {
            "local_step": np.asarray([self.local_step], dtype=np.int64),
        }
        for k in sorted(self.shapes):
            arrays[f"m::{k}"] = np.ascontiguousarray(self.opt_m[k], dtype=self._staging_dtype)
            arrays[f"v::{k}"] = np.ascontiguousarray(self.opt_v[k], dtype=self._staging_dtype)
        _atomic_save_npz(self.local_state_path, arrays, compressed=False)

    def _load_local_state(self) -> None:
        with np.load(self.local_state_path, allow_pickle=False) as z:
            self.local_step = int(np.asarray(z["local_step"]).reshape(-1)[0])
            for k, sh in self.shapes.items():
                mk = f"m::{k}"
                vk = f"v::{k}"
                if mk not in z or vk not in z:
                    self.opt_m[k] = np.zeros(sh, dtype=self._staging_dtype)
                    self.opt_v[k] = np.zeros(sh, dtype=self._staging_dtype)
                    continue
                m_raw = np.array(z[mk], dtype=self._staging_dtype, copy=True)
                v_raw = np.array(z[vk], dtype=self._staging_dtype, copy=True)
                if m_raw.size == int(np.prod(sh)) and v_raw.size == int(np.prod(sh)):
                    self.opt_m[k] = m_raw.reshape(sh)
                    self.opt_v[k] = v_raw.reshape(sh)
                elif (
                    len(sh) == 2
                    and m_raw.ndim == 2
                    and m_raw.shape[1] == sh[1]
                    and m_raw.shape[0] <= sh[0]
                ):
                    # Context-length expansion (e.g. posenc0.P 512 -> 1024): keep warm prefix moments, zero new rows
                    m_ext = np.zeros(sh, dtype=self._staging_dtype)
                    v_ext = np.zeros(sh, dtype=self._staging_dtype)
                    m_ext[: m_raw.shape[0], :] = m_raw
                    v_ext[: v_raw.shape[0], :] = v_raw
                    self.opt_m[k] = m_ext
                    self.opt_v[k] = v_ext
                else:
                    self.opt_m[k] = np.zeros(sh, dtype=self._staging_dtype)
                    self.opt_v[k] = np.zeros(sh, dtype=self._staging_dtype)

    def execute_round(
        self,
        round_dir: Path,
        *,
        min_lr_ratio: float = 0.1,
        shard_stream_override: np.ndarray | None = None,
    ) -> WorkerManifest:
        """Download round weights, verify SHA-256, run `H` inner steps on `sel2metal`, upload delta + manifest."""
        round_dir = Path(round_dir)
        t_dl0 = time.perf_counter()
        spec_obj = json.loads((round_dir / "round_spec.json").read_text(encoding="utf-8"))
        round_num = int(spec_obj["round"])
        assign = spec_obj["assignments"][self.worker_id]
        weights_file = round_dir / str(spec_obj["shared_weights_file"])
        bytes_dl = int(weights_file.stat().st_size)

        actual_file_sha = compute_file_sha256(weights_file)
        if actual_file_sha != spec_obj["shared_weights_file_sha256"]:
            raise ValueError(
                f"[{self.worker_id}] Round {round_num} shared_weights file SHA-256 mismatch!"
            )

        _, hub_wire_dt = resolve_wire_dtype(str(spec_obj["wire_dtype"]))
        use_disk_handoff = self.param_count >= int(os.environ.get("DILOCO_DISK_STREAM_PARAMS", "150000000"))

        if use_disk_handoff:
            # Verify base_weights_sha256 one tensor at a time straight from disk (`<=51 MB` RAM instead of 3.8 GB dict)
            base_hasher = _IncrementalTensorsSha256(str(spec_obj["wire_dtype"]))
            with _open_npz_nocache(weights_file) as z:
                for k in sorted(self.shapes):
                    arr_k = np.asarray(z[f"p::{k}"], dtype=hub_wire_dt).reshape(self.shapes[k])
                    base_hasher.update(k, arr_k)
                    del arr_k
            actual_base_sha = base_hasher.hexdigest()
            start_wire_params: dict[str, np.ndarray] = {}
            _release_process_memory()
        else:
            start_wire_params = {}
            with np.load(weights_file, allow_pickle=False) as z:
                for k, sh in self.shapes.items():
                    start_wire_params[k] = np.array(z[f"p::{k}"], dtype=hub_wire_dt, copy=True).reshape(sh)
            actual_base_sha = compute_tensors_sha256(start_wire_params, str(spec_obj["wire_dtype"]))

        if actual_base_sha != spec_obj["base_weights_sha256"]:
            raise ValueError(
                f"[{self.worker_id}] Round {round_num} base_weights_sha256 mismatch: "
                f"expected {spec_obj['base_weights_sha256']}, got {actual_base_sha}"
            )
        dl_s = time.perf_counter() - t_dl0

        steps = int(assign["steps"])
        batch_size = int(assign["batch_size"])
        horizon_steps = int(assign["horizon_steps"])
        warmup_steps = int(assign["warmup_steps"])
        worker_seed = int(assign["seed"])
        step_start = self.local_step

        # Slice a stream window from this worker's shard (cap to 2M tokens at L>=512 to bound host RAM)
        t_tr0 = time.perf_counter()
        active_stream = self.shard_stream if shard_stream_override is None else shard_stream_override
        window_cap = 2_000_000 if self.spec.L >= 512 else 16_000_000
        n_shard = int(active_stream.shape[0])
        if n_shard > window_cap:
            stride = max(500_000, (window_cap * 3) // 4)
            max_start = n_shard - window_cap
            n_windows = max(1, (max_start // stride) + 1)
            win_start = min(max_start, ((round_num % n_windows) * stride))
            stream_slice = np.asarray(active_stream[win_start : win_start + window_cap])
            # Match engine.py chunk_seed rule (`seed` on initial chunk 0, `(seed * 100_003) + slice_idx` after)
            chunk_seed = worker_seed if round_num == 0 else ((worker_seed * 100_003) + round_num)
        elif shard_stream_override is not None:
            stream_slice = np.asarray(active_stream)
            chunk_seed = (worker_seed * 100_003) + round_num
        else:
            stream_slice = np.asarray(active_stream)
            # Note: when stream_slice is unwindowed, sel2metal fast-forwards its minibatch RNG by
            # `opt_step` (`src/solvers.cpp:1428`), so keeping `chunk_seed = worker_seed` guarantees
            # `B1` draws the EXACT same minibatch sequence as unchunked `B0`!
            chunk_seed = worker_seed

        worker_spec = replace(self.spec, batch=batch_size, warmup_steps=warmup_steps)
        meas_cap = batch_size if self.spec.L >= 1024 else max(batch_size, 16)
        via_clause = build_via_clause(
            worker_spec,
            steps=steps,
            batch=batch_size,
            warmup_steps=warmup_steps,
            lr=self.spec.lr,
            cosine_decay=True,
            measure_rows=min(meas_cap, len(self.Xte_small)),
        )
        first_pname = next(iter(self.shapes))
        tmp_parent = self.worker_dir / "staging"
        tmp_parent.mkdir(parents=True, exist_ok=True)

        inbox = round_dir / "inbox"
        inbox.mkdir(parents=True, exist_ok=True)
        delta_fname = f"delta_{self.worker_id}.npz"
        delta_path = inbox / delta_fname

        if use_disk_handoff:
            self.opt_m.clear()
            self.opt_v.clear()
            header_payload = build_sel2metal_data(
                model=self.variant.name,
                spec=worker_spec,
                vocab_size=self.corpus.vocab_size,
                stream=stream_slice,
                Xte=self.Xte_small,
                Yte=self.Yte_small,
                clen=self.corpus.clen_vector,
                params=None,
                opt_m=None,
                opt_v=None,
                opt_step=step_start,
                opt_horizon_steps=horizon_steps,
                opt_min_lr_ratio=min_lr_ratio,
                opt_weight_decay=self.spec.weight_decay,
                opt_grad_clip=self.spec.grad_clip,
                max_stream_tokens=window_cap,
                eval_windows=len(self.Xte_small),
            )
            with tempfile.TemporaryDirectory(dir=str(tmp_parent)) as td:
                td_p = Path(td)
                in_npz = td_p / "worker_in.npz"
                out_npz = td_p / "worker_out.npz"
                has_local = self.local_state_path.is_file()
                z_loc_reader = _open_npz_nocache(self.local_state_path) if has_local else None
                z_loc = z_loc_reader.__enter__() if z_loc_reader is not None else None
                try:
                    loc_files = set(z_loc.files) if z_loc is not None else set()
                    with _open_npz_nocache(weights_file) as z_w, _StreamingNpzWriter(
                        in_npz, compressed=False
                    ) as w_in:
                        for hk, hv in header_payload.items():
                            w_in.write(hk, hv)
                        del header_payload
                        for k in sorted(self.shapes):
                            sh = self.shapes[k]
                            p_arr = np.asarray(z_w[f"p::{k}"], dtype=self._staging_dtype).reshape(sh)
                            w_in.write(f"p::{k}", p_arr)
                            del p_arr
                            mk, vk = f"m::{k}", f"v::{k}"
                            if z_loc is not None and mk in loc_files and vk in loc_files:
                                m_raw = np.asarray(z_loc[mk], dtype=self._staging_dtype)
                                v_raw = np.asarray(z_loc[vk], dtype=self._staging_dtype)
                                if m_raw.size == int(np.prod(sh)) and v_raw.size == int(np.prod(sh)):
                                    m_arr = m_raw.reshape(sh)
                                    v_arr = v_raw.reshape(sh)
                                else:
                                    m_arr = np.zeros(sh, dtype=self._staging_dtype)
                                    v_arr = np.zeros(sh, dtype=self._staging_dtype)
                            else:
                                m_arr = np.zeros(sh, dtype=self._staging_dtype)
                                v_arr = np.zeros(sh, dtype=self._staging_dtype)
                            w_in.write(f"opt_m::{k}", m_arr)
                            w_in.write(f"opt_v::{k}", v_arr)
                            del m_arr, v_arr
                        w_in.commit()
                finally:
                    if z_loc_reader is not None:
                        z_loc_reader.__exit__(None, None, None)
                _release_process_memory()

                proc = _run_sel2metal(
                    [
                        "run",
                        str(self.variant.sel_path),
                        "fit",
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
                    binary=self.binary,
                )
                in_npz.unlink(missing_ok=True)
                m_obj = _S2M_OBJ_RE.search(proc.stdout)
                mean_tr_loss = float(m_obj.group(1)) if m_obj else float("nan")
                self.local_step = step_start + steps

                # Stream AdamW moments & parameter deltas straight from `out_npz` on disk -> `local_state_path` & `delta_path` on disk!
                delta_hasher = _IncrementalTensorsSha256(self.wire_dtype)
                with _open_npz_nocache(out_npz) as z_out:
                    out_files = set(z_out.files)
                    if f"fit.opt_m.{first_pname}" in out_files:
                        with _StreamingNpzWriter(self.local_state_path, compressed=False) as w_state:
                            w_state.write("local_step", np.asarray([self.local_step], dtype=np.int64))
                            for k in sorted(self.shapes):
                                sh = self.shapes[k]
                                m_k = np.asarray(z_out[f"fit.opt_m.{k}"], dtype=self._staging_dtype).reshape(sh)
                                v_k = np.asarray(z_out[f"fit.opt_v.{k}"], dtype=self._staging_dtype).reshape(sh)
                                w_state.write(f"m::{k}", m_k)
                                w_state.write(f"v::{k}", v_k)
                                del m_k, v_k
                            w_state.commit()
                    train_s = time.perf_counter() - t_tr0
                    t_ul0 = time.perf_counter()
                    with _open_npz_nocache(weights_file) as z_start, _StreamingNpzWriter(
                        delta_path, compressed=False
                    ) as w_delta:
                        for k in sorted(self.shapes):
                            sh = self.shapes[k]
                            s_f64 = np.asarray(z_start[f"p::{k}"], dtype=hub_wire_dt).reshape(sh).astype(np.float64)
                            tr_f64 = np.asarray(z_out[f"fit.{k}"], dtype=np.float64).reshape(sh)
                            dw = np.ascontiguousarray((s_f64 - tr_f64).astype(self._wire_np_dtype))
                            delta_hasher.update(k, dw)
                            w_delta.write(f"d::{k}", dw)
                            del s_f64, tr_f64, dw
                        bytes_ul = w_delta.commit()
                out_npz.unlink(missing_ok=True)
                delta_file_sha = compute_file_sha256(delta_path)
                delta_tensors_sha = delta_hasher.hexdigest()
                tokens_processed = steps * batch_size * self.spec.L
                ul_s = time.perf_counter() - t_ul0
                _release_process_memory()
        else:
            start_staged = {k: np.asarray(v, dtype=self._staging_dtype) for k, v in start_wire_params.items()}
            if not self.opt_m or not self.opt_v:
                if self.local_state_path.is_file():
                    self._load_local_state()
                else:
                    self.opt_m = {k: np.zeros(sh, dtype=self._staging_dtype) for k, sh in self.shapes.items()}
                    self.opt_v = {k: np.zeros(sh, dtype=self._staging_dtype) for k, sh in self.shapes.items()}
            payload = build_sel2metal_data(
                model=self.variant.name,
                spec=worker_spec,
                vocab_size=self.corpus.vocab_size,
                stream=stream_slice,
                Xte=self.Xte_small,
                Yte=self.Yte_small,
                clen=self.corpus.clen_vector,
                params=start_staged,
                opt_m=self.opt_m,
                opt_v=self.opt_v,
                opt_step=step_start,
                opt_horizon_steps=horizon_steps,
                opt_min_lr_ratio=min_lr_ratio,
                opt_weight_decay=self.spec.weight_decay,
                opt_grad_clip=self.spec.grad_clip,
                max_stream_tokens=window_cap,
                eval_windows=len(self.Xte_small),
            )
            with tempfile.TemporaryDirectory(dir=str(tmp_parent)) as td:
                td_p = Path(td)
                in_npz = _save_npz(td_p / "worker_in.npz", payload)
                out_npz = td_p / "worker_out.npz"
                del payload, start_staged
                if self.param_count > 80_000_000:
                    self.opt_m.clear()
                    self.opt_v.clear()
                    gc.collect()
                proc = _run_sel2metal(
                    [
                        "run",
                        str(self.variant.sel_path),
                        "fit",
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
                    binary=self.binary,
                )
                m_obj = _S2M_OBJ_RE.search(proc.stdout)
                mean_tr_loss = float(m_obj.group(1)) if m_obj else float("nan")
                with np.load(out_npz, allow_pickle=False) as z:
                    trained_f64 = {
                        pname: np.asarray(z[f"fit.{pname}"], dtype=np.float64).reshape(pshape)
                        for pname, pshape in self.shapes.items()
                    }
                    if f"fit.opt_m.{first_pname}" in z.files:
                        self.opt_m = {
                            pname: np.asarray(z[f"fit.opt_m.{pname}"], dtype=self._staging_dtype).reshape(pshape)
                            for pname, pshape in self.shapes.items()
                        }
                        self.opt_v = {
                            pname: np.asarray(z[f"fit.opt_v.{pname}"], dtype=self._staging_dtype).reshape(pshape)
                            for pname, pshape in self.shapes.items()
                        }

            self.local_step = step_start + steps
            self.save_local_state()
            if self.param_count > 250_000_000:
                self.opt_m.clear()
                self.opt_v.clear()
                gc.collect()
            train_s = time.perf_counter() - t_tr0

            t_ul0 = time.perf_counter()
            delta_wire: dict[str, np.ndarray] = {}
            for k in sorted(self.shapes):
                diff_f64 = np.asarray(start_wire_params.pop(k), dtype=np.float64) - trained_f64.pop(k)
                delta_wire[k] = np.ascontiguousarray(diff_f64.astype(self._wire_np_dtype))
            del start_wire_params, trained_f64
            gc.collect()

            bytes_ul = _atomic_save_npz(
                delta_path,
                {f"d::{k}": arr for k, arr in delta_wire.items()},
                compressed=False,
            )
            delta_file_sha = compute_file_sha256(delta_path)
            delta_tensors_sha = compute_tensors_sha256(delta_wire, self.wire_dtype)
            tokens_processed = steps * batch_size * self.spec.L
            ul_s = time.perf_counter() - t_ul0

        manifest = WorkerManifest(
            round=round_num,
            base_weights_sha256=actual_base_sha,
            worker_id=self.worker_id,
            backend=self.s2m_backend,
            shard_id=self.shard_id,
            seed=worker_seed,
            steps=steps,
            tokens=tokens_processed,
            batch_size=batch_size,
            local_step_start=step_start,
            local_step_end=self.local_step,
            mean_train_loss=mean_tr_loss,
            delta_file=delta_fname,
            delta_file_sha256=delta_file_sha,
            delta_tensors_sha256=delta_tensors_sha,
            wire_dtype=self.wire_dtype,
            download_s=dl_s,
            train_s=train_s,
            upload_s=ul_s,
            bytes_downloaded=bytes_dl,
            bytes_uploaded=bytes_ul,
        )
        _atomic_write_json(inbox / f"manifest_{self.worker_id}.json", manifest.to_dict())
        return manifest

    def execute_direct_burst(
        self,
        weights_f32_path: Path,
        *,
        burst_index: int,
        steps: int,
        batch_size: int,
        horizon_steps: int,
        warmup_steps: int,
        min_lr_ratio: float = 0.1,
        shard_stream_override: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run a direct single-node `sel2metal` AdamW burst without DiLoCo Hub float64/delta round-trips.

        Streams `p::*` from `weights_f32_path` (`float32`) + `m::*`/`v::*` from `self.local_state_path`,
        executes `steps` continuous Metal/CUDA steps, and atomically persists updated `p::*` (`float32`)
        and `m::*`/`v::*` (`float32`) directly on disk.
        """
        weights_f32_path = Path(weights_f32_path)
        t_b0 = time.perf_counter()
        step_start = self.local_step
        active_stream = self.shard_stream if shard_stream_override is None else shard_stream_override
        window_cap = 2_000_000 if self.spec.L >= 512 else 16_000_000
        n_shard = int(active_stream.shape[0])
        if n_shard > window_cap:
            stride = max(500_000, (window_cap * 3) // 4)
            max_start = n_shard - window_cap
            n_windows = max(1, (max_start // stride) + 1)
            win_start = min(max_start, ((burst_index % n_windows) * stride))
            stream_slice = np.asarray(active_stream[win_start : win_start + window_cap])
            chunk_seed = self.seed if burst_index == 0 else ((self.seed * 100_003) + burst_index)
        elif shard_stream_override is not None:
            stream_slice = np.asarray(active_stream)
            chunk_seed = (self.seed * 100_003) + burst_index
        else:
            stream_slice = np.asarray(active_stream)
            chunk_seed = self.seed

        worker_spec = replace(self.spec, batch=batch_size, warmup_steps=warmup_steps)
        meas_cap = batch_size if self.spec.L >= 1024 else max(batch_size, 16)
        via_clause = build_via_clause(
            worker_spec,
            steps=steps,
            batch=batch_size,
            warmup_steps=warmup_steps,
            lr=self.spec.lr,
            cosine_decay=True,
            measure_rows=min(meas_cap, len(self.Xte_small)),
        )
        first_pname = next(iter(self.shapes))
        import shutil
        tmp_parent = self.worker_dir / "staging"
        tmp_parent.mkdir(parents=True, exist_ok=True)
        for stale_tmp in tmp_parent.glob("tmp*"):
            shutil.rmtree(stale_tmp, ignore_errors=True)

        self.opt_m.clear()
        self.opt_v.clear()
        header_payload = build_sel2metal_data(
            model=self.variant.name,
            spec=worker_spec,
            vocab_size=self.corpus.vocab_size,
            stream=stream_slice,
            Xte=self.Xte_small,
            Yte=self.Yte_small,
            clen=self.corpus.clen_vector,
            params=None,
            opt_m=None,
            opt_v=None,
            opt_step=step_start,
            opt_horizon_steps=horizon_steps,
            opt_min_lr_ratio=min_lr_ratio,
            opt_weight_decay=self.spec.weight_decay,
            opt_grad_clip=self.spec.grad_clip,
            max_stream_tokens=window_cap,
            eval_windows=len(self.Xte_small),
        )

        with tempfile.TemporaryDirectory(dir=str(tmp_parent)) as td:
            td_p = Path(td)
            in_npz = td_p / "direct_in.npz"
            out_npz = td_p / "direct_out.npz"
            has_local = self.local_state_path.is_file()
            z_loc_reader = _open_npz_nocache(self.local_state_path) if has_local else None
            z_loc = z_loc_reader.__enter__() if z_loc_reader is not None else None
            try:
                loc_files = set(z_loc.files) if z_loc is not None else set()
                with _open_npz_nocache(weights_f32_path) as z_w, _StreamingNpzWriter(
                    in_npz, compressed=False
                ) as w_in:
                    w_files = set(z_w.files)
                    for hk, hv in header_payload.items():
                        w_in.write(hk, hv)
                    del header_payload
                    for k in sorted(self.shapes):
                        sh = self.shapes[k]
                        pk = f"p::{k}" if f"p::{k}" in w_files else k
                        p_arr = np.asarray(z_w[pk], dtype=self._staging_dtype).reshape(sh)
                        w_in.write(f"p::{k}", p_arr)
                        del p_arr
                        mk, vk = f"m::{k}", f"v::{k}"
                        if z_loc is not None and mk in loc_files and vk in loc_files:
                            m_raw = np.asarray(z_loc[mk], dtype=self._staging_dtype)
                            v_raw = np.asarray(z_loc[vk], dtype=self._staging_dtype)
                            if m_raw.size == int(np.prod(sh)) and v_raw.size == int(np.prod(sh)):
                                m_arr = m_raw.reshape(sh)
                                v_arr = v_raw.reshape(sh)
                            else:
                                m_arr = np.zeros(sh, dtype=self._staging_dtype)
                                v_arr = np.zeros(sh, dtype=self._staging_dtype)
                        else:
                            m_arr = np.zeros(sh, dtype=self._staging_dtype)
                            v_arr = np.zeros(sh, dtype=self._staging_dtype)
                        w_in.write(f"opt_m::{k}", m_arr)
                        w_in.write(f"opt_v::{k}", v_arr)
                        del m_arr, v_arr
                    w_in.commit()
            finally:
                if z_loc_reader is not None:
                    z_loc_reader.__exit__(None, None, None)
            _release_process_memory()

            t_gpu0 = time.perf_counter()
            proc = _run_sel2metal(
                [
                    "run",
                    str(self.variant.sel_path),
                    "fit",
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
                binary=self.binary,
            )
            gpu_train_s = time.perf_counter() - t_gpu0
            in_npz.unlink(missing_ok=True)
            m_obj = _S2M_OBJ_RE.search(proc.stdout)
            mean_tr_loss = float(m_obj.group(1)) if m_obj else float("nan")

            t_sv0 = time.perf_counter()
            delta_sq = 0.0
            w_hasher = _IncrementalTensorsSha256("float32")
            with _open_npz_nocache(weights_f32_path) as z_prev, _open_npz_nocache(out_npz) as z_out:
                prev_files = set(z_prev.files)
                out_files = set(z_out.files)
                has_opt = f"fit.opt_m.{first_pname}" in out_files
                w_state_ctx = (
                    _StreamingNpzWriter(self.local_state_path, compressed=False)
                    if has_opt
                    else None
                )
                w_state = w_state_ctx.__enter__() if w_state_ctx is not None else None
                try:
                    if w_state is not None:
                        w_state.write("local_step", np.asarray([step_start + steps], dtype=np.int64))
                    with _StreamingNpzWriter(weights_f32_path, compressed=False) as w_weights:
                        for k in sorted(self.shapes):
                            sh = self.shapes[k]
                            pk_prev = f"p::{k}" if f"p::{k}" in prev_files else k
                            prev_f32 = np.asarray(z_prev[pk_prev], dtype=np.float32).ravel()
                            new_f32 = np.ascontiguousarray(
                                np.asarray(z_out[f"fit.{k}"], dtype=np.float32).reshape(sh)
                            )
                            diff = new_f32.ravel() - prev_f32
                            delta_sq += float(np.dot(diff, diff))
                            del prev_f32, diff
                            w_hasher.update(k, new_f32)
                            w_weights.write(f"p::{k}", new_f32)
                            del new_f32
                            if w_state is not None:
                                m_k = np.asarray(z_out[f"fit.opt_m.{k}"], dtype=self._staging_dtype).reshape(sh)
                                v_k = np.asarray(z_out[f"fit.opt_v.{k}"], dtype=self._staging_dtype).reshape(sh)
                                w_state.write(f"m::{k}", m_k)
                                w_state.write(f"v::{k}", v_k)
                                del m_k, v_k
                        w_weights.commit()
                    if w_state is not None:
                        w_state.commit()
                finally:
                    if w_state_ctx is not None:
                        w_state_ctx.__exit__(None, None, None)
            out_npz.unlink(missing_ok=True)
            self.local_step = step_start + steps
            save_s = time.perf_counter() - t_sv0
            _release_process_memory()

        return {
            "steps": steps,
            "tokens": steps * batch_size * self.spec.L,
            "local_step_start": step_start,
            "local_step_end": self.local_step,
            "mean_train_loss": mean_tr_loss,
            "delta_norm": math.sqrt(max(0.0, delta_sq)),
            "weights_f32_sha256": w_hasher.hexdigest(),
            "gpu_train_s": gpu_train_s,
            "save_s": save_s,
            "burst_wall_s": time.perf_counter() - t_b0,
        }


# ---------------------------------------------------------------------------
# Phase 1 Multi-Worker Local Simulator (`B1`, `D2-sim`, `D2-avg`, `D1-outer`, `D4-sim`, `D8-sim`)
# ---------------------------------------------------------------------------


@dataclass
class DiLoCoSimulationResult:
    arm: str
    rung: str
    num_workers: int
    inner_steps_H: int
    rounds_completed: int
    total_tokens_seen: int
    total_chars_seen: int
    eta: float
    mu: float
    wire_dtype: str
    final_full_nats_per_char: float
    final_tail_nats_per_char: float
    theta_f64_sha256: str
    wall_s: float
    history: list[dict[str, Any]]
    hub_dir: Path
    params: dict[str, np.ndarray]


def run_simulated_diloco(
    spec: RungSpec,
    corpus: ShardedCorpus,
    *,
    arm: str = "D2-sim",
    work_dir: Path,
    num_workers: int = 2,
    inner_steps_H: int = 250,
    total_steps_single_worker: int | None = None,
    eta: float = 0.7,
    mu: float = 0.9,
    wire_dtype: str = "float32",
    backend: str = "metal-f32",
    model_name: str = "bpe",
    seed: int = 0,
    init_params: dict[str, np.ndarray] | None = None,
    eval_every_rounds: int = 1,
    max_eval_windows: int | None = None,
    preserve_deltas_for_replay: bool = False,
    verbose: bool = True,
    binary: str | Path | None = None,
) -> DiLoCoSimulationResult:
    """Run `K` DiLoCo workers sequentially on one machine through the full file-backed Hub protocol."""
    work_dir = Path(work_dir)
    hub_dir = work_dir / "hub"
    workers_root = work_dir / "workers"

    train_mm = corpus.open_train()
    hold_mm = corpus.open_hold()
    Xte, Yte = make_eval_windows(hold_mm, spec.L, max_windows=max_eval_windows, stride=spec.L2)
    clen = corpus.clen_vector
    full_cpt = float(clen[Yte].mean())
    tail_cpt = float(clen[Yte[:, spec.L2 :]].mean())

    base_total_steps = (
        int(total_steps_single_worker)
        if total_steps_single_worker is not None
        else spec.steps_for(corpus.chars_per_token)
    )
    steps_per_worker = max(1, base_total_steps // num_workers)

    shards = (
        (ShardSlice(shard_id=0, start_token=0, end_token=int(train_mm.shape[0])),)
        if num_workers == 1
        else build_contiguous_shards(int(train_mm.shape[0]), num_workers, min_context_L=spec.L)
    )

    hub = DiLoCoHub(
        hub_dir,
        spec=spec,
        vocab_size=corpus.vocab_size,
        model_name=model_name,
        num_workers=num_workers,
        inner_steps_H=inner_steps_H,
        total_steps_per_worker=steps_per_worker,
        eta=eta,
        mu=mu,
        wire_dtype=wire_dtype,
        shards=shards,
        init_params=init_params,
        seed=seed,
        binary=binary,
    )

    workers = [
        DiLoCoWorker(
            f"worker_{k:02d}",
            worker_dir=workers_root / f"worker_{k:02d}",
            spec=spec,
            corpus=corpus,
            shard_stream=train_mm[shards[k].start_token : shards[k].end_token],
            shard_id=shards[k].shard_id,
            backend=backend,
            model_name=model_name,
            wire_dtype=wire_dtype,
            seed=seed + k * 10_007,
            Xte_eval=Xte,
            Yte_eval=Yte,
            binary=binary,
        )
        for k in range(num_workers)
    ]

    total_rounds = math.ceil(float(steps_per_worker) / float(inner_steps_H))
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    while hub.round < total_rounds:
        r_num = hub.round
        rdir = hub.round_dir(r_num)
        if not (rdir / "round_spec.json").is_file():
            hub.publish_round()

        for w in workers:
            w.execute_round(rdir)

        entry = hub.close_round(preserve_deltas_for_replay=preserve_deltas_for_replay)
        is_last = hub.round >= total_rounds
        if (hub.round % max(1, eval_every_rounds) == 0) or is_last:
            # Evaluate canonical hub weights in float64 / sel2metal (transient load if disk-streamed)
            eval_theta = hub.theta if hub.theta else hub.load_theta_snapshot(dtype=np.float64)
            if parse_sel2metal_backend_flag(backend) == "cpu":
                tok_full, tok_tail = reference.both_losses(eval_theta, Xte, Yte, L2=spec.L2)
                full_l = tok_full / max(1e-12, full_cpt)
                tail_l = tok_tail / max(1e-12, tail_cpt)
            else:
                ev = eval_on_sel2metal(
                    model=model_name,
                    spec=spec,
                    params=eval_theta,
                    Xte=Xte,
                    Yte=Yte,
                    vocab_size=corpus.vocab_size,
                    clen=clen,
                    sel2metal_backend=backend,
                    binary=binary,
                )
                full_l = ev["loss"]
                tail_l = ev["tail_loss"]
            if not hub.theta:
                del eval_theta
                gc.collect()

            chars_seen = int(round(hub.total_tokens_seen * corpus.chars_per_token))
            rec = {
                "round": hub.round,
                "tokens_seen": hub.total_tokens_seen,
                "chars_seen": chars_seen,
                "held_loss": full_l,
                "tail_loss": tail_l,
                "averaged_delta_l2_norm": entry["averaged_delta_l2_norm"],
                "outer_vel_l2_norm": entry["outer_vel_l2_norm"],
                "pairwise_delta_cosines": entry["pairwise_delta_cosines"],
                "overhead_fraction": entry["timing"]["overhead_fraction"],
                "bytes_transferred": entry["bytes_transferred"],
                "wall_s": time.perf_counter() - t0,
            }
            history.append(rec)
            if verbose:
                cos_vals = list(entry["pairwise_delta_cosines"].values())
                cos_str = f"{np.mean(cos_vals):.4f}" if cos_vals else "n/a"
                print(
                    f"[{arm} round {hub.round:3d}/{total_rounds}] {chars_seen:>12,} chars | "
                    f"held {full_l:.5f} | tail {tail_l:.5f} nats/char | "
                    f"|d|={entry['averaged_delta_l2_norm']:.3f} cos={cos_str} | "
                    f"overhead={entry['timing']['overhead_fraction']*100:.2f}%",
                    flush=True,
                )

    wall_s = time.perf_counter() - t0
    # Final authoritative float64 holdout score via sel2metal `--backend cpu` (Accelerate/OpenBLAS float64)
    final_theta = hub.theta if hub.theta else hub.load_theta_snapshot(dtype=np.float64)
    ev_f64 = eval_on_sel2metal(
        model=model_name,
        spec=spec,
        params=final_theta,
        Xte=Xte,
        Yte=Yte,
        vocab_size=corpus.vocab_size,
        clen=clen,
        sel2metal_backend="cpu",
        binary=binary,
    )
    final_full = ev_f64["loss"]
    final_tail = ev_f64["tail_loss"]
    chars_seen = int(round(hub.total_tokens_seen * corpus.chars_per_token))

    return DiLoCoSimulationResult(
        arm=arm,
        rung=spec.name,
        num_workers=num_workers,
        inner_steps_H=inner_steps_H,
        rounds_completed=hub.round,
        total_tokens_seen=hub.total_tokens_seen,
        total_chars_seen=chars_seen,
        eta=eta,
        mu=mu,
        wire_dtype=hub.wire_dtype,
        final_full_nats_per_char=final_full,
        final_tail_nats_per_char=final_tail,
        theta_f64_sha256=hub.latest_theta_f64_sha256(),
        wall_s=wall_s,
        history=history,
        hub_dir=hub_dir,
        params=final_theta,
    )


def warm_seed_extended_posenc(
    old_posenc: np.ndarray,
    new_L: int,
    *,
    jitter_std: float = 1e-3,
    seed: int = 2048,
) -> np.ndarray:
    """Extend `posenc0.P` from `(L_old, DM)` to `(new_L, DM)` without bag-of-words zero-init collapse.

    - Preserves `P[:L_old]` bit-for-bit so every prefix of length `<= L_old` evaluates identically.
    - Seeds `P[L_old:new_L]` by anchoring on the upper half of learned positions (`P[L_old//2 : L_old]`,
      cycled smoothly from `P[-1]` via relative step deltas) plus small orthogonal Gaussian jitter so
      positions `L_old .. new_L - 1` start distinct rather than collapsing to `0`.
    """
    p_old = np.asarray(old_posenc, dtype=np.float64)
    old_L, dm = p_old.shape
    if new_L <= old_L:
        return p_old[:new_L].copy()

    out = np.empty((new_L, dm), dtype=np.float64)
    out[:old_L] = p_old

    half = max(1, old_L // 2)
    tail_template = p_old[old_L - half : old_L]
    # Center template around upper-half mean so norm stays matched to learned positional sphere
    mean_vec = np.mean(tail_template, axis=0, keepdims=True)
    centered = tail_template - mean_vec

    rng = np.random.default_rng(seed)
    extra = new_L - old_L
    idx = np.arange(extra) % half
    out[old_L:] = mean_vec + centered[idx]
    if jitter_std > 0.0:
        scale = float(np.std(tail_template)) or 0.02
        out[old_L:] += rng.normal(0.0, jitter_std * scale, size=(extra, dm))
    return out


def promote_to_bigger_lily(
    params: dict[str, np.ndarray],
    *,
    target_L: int = 2048,
    double_depth: bool = True,
    pos_jitter_std: float = 1e-3,
    clone_symmetry_eps: float = 0.05,
    seed: int = 2048,
) -> dict[str, np.ndarray]:
    """Promote `Big-Lily` (`NL` blocks, `L_old`) to `Bigger-Lily` (`target_L`, `NL` or `2*NL` blocks).

    When `double_depth=True`, uses exact **Identity-Residual Depth Interleaving**:
      - Even block `2*b` copies trained block `b` bit-for-bit (`x -> x + f_b(x)`),
      - Odd block `2*b + 1` initializes `Wo = 0, W2 = 0, b2 = 0` (`x' -> x' + 0 = x'`) with
        distinct symmetry-broken `Wq, Wk, Wv, W1, b1` seeded from block `b` + Gaussian perturbation.
    This guarantees **bit-for-bit exact Step-0 parity** (`max|d_logit|_f64 == 0.0` on all prefixes
    `<= L_old`, preserving 100% of trained skills with zero logit shock) while giving every
    interleaved block non-zero `dL/dWo` and `dL/dW2` gradients from Step 1.
    """
    nl_old = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {
        "embed0.Em": np.asarray(params["embed0.Em"], dtype=np.float64).copy(),
        "posenc0.P": warm_seed_extended_posenc(
            params["posenc0.P"], target_L, jitter_std=pos_jitter_std, seed=seed
        ),
        "out0.Wo": np.asarray(params["out0.Wo"], dtype=np.float64).copy(),
    }

    if not double_depth:
        for b in range(nl_old):
            for suf in ("Wq", "Wk", "Wv", "Wo"):
                out[f"attn{b}.{suf}"] = np.asarray(params[f"attn{b}.{suf}"], dtype=np.float64).copy()
            for suf in ("W1", "b1", "W2", "b2"):
                out[f"ffn{b}.{suf}"] = np.asarray(params[f"ffn{b}.{suf}"], dtype=np.float64).copy()
        return out

    eps = float(clone_symmetry_eps) if clone_symmetry_eps > 0.0 else 0.05
    for b in range(nl_old):
        b0, b1 = 2 * b, 2 * b + 1
        # Even block `2*b`: exact trained block `b`
        for suf in ("Wq", "Wk", "Wv", "Wo"):
            out[f"attn{b0}.{suf}"] = np.asarray(params[f"attn{b}.{suf}"], dtype=np.float64).copy()
        for suf in ("W1", "b1", "W2", "b2"):
            out[f"ffn{b0}.{suf}"] = np.asarray(params[f"ffn{b}.{suf}"], dtype=np.float64).copy()

        # Odd block `2*b + 1`: identity-residual block (`Wo = 0, W2 = 0, b2 = 0`) with live symmetry-broken inputs
        for suf in ("Wq", "Wk", "Wv"):
            w = np.asarray(params[f"attn{b}.{suf}"], dtype=np.float64)
            std_w = float(np.std(w)) or 0.02
            out[f"attn{b1}.{suf}"] = w + rng.normal(0.0, eps * std_w, size=w.shape)
        out[f"attn{b1}.Wo"] = np.zeros_like(params[f"attn{b}.Wo"], dtype=np.float64)

        w1 = np.asarray(params[f"ffn{b}.W1"], dtype=np.float64)
        std_w1 = float(np.std(w1)) or 0.02
        out[f"ffn{b1}.W1"] = w1 + rng.normal(0.0, eps * std_w1, size=w1.shape)
        out[f"ffn{b1}.b1"] = np.asarray(params[f"ffn{b}.b1"], dtype=np.float64).copy()
        out[f"ffn{b1}.W2"] = np.zeros_like(params[f"ffn{b}.W2"], dtype=np.float64)
        out[f"ffn{b1}.b2"] = np.zeros_like(params[f"ffn{b}.b2"], dtype=np.float64)

    return out
