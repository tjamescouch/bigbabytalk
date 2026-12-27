"""Phase 2 Simultaneous Dual-Backend DiLoCo Driver (`Mac Studio Metal` + `Colab CUDA`) for `BIG_LILY_L512`.

Trains `104,181,504`-parameter `Big-Lily` (`L = 512`, `src/models/bpe.sel`) simultaneously across:
  - Hub (`cpu`, IEEE-754 `float64`, executing `src/models/diloco.sel` outer Nesterov `eta=0.7, mu=0.9`),
  - Worker 0 (`Mac Studio M3 Ultra`, `metal-f32`, Shard 0 `[0 .. N/2)` of `train.u16.bin`, `batch=16`),
  - Worker 1 (`Google Colab CUDA`, `cuda-tc`, Shard 1 `[N/2 .. N)` of `train.u16.bin`, `batch=16`),

exchanging SHA-256-verified weights, deltas, and manifests through the Mac Hub's shared folder
mirrored headlessly via `google-colab-cli`. Designed for `< 20 Mbit/s` Mac upload bandwidth using
`float16` wire weights/deltas (`~130-165 MB` gzip-streamed, unwrapped bit-exact on arrival) and
survives dropped Colab sessions by re-staging and resuming from the Hub's latest published round.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
for _cand_s2m in (
    REPO_ROOT.parent / "sel2metal-native" / "build" / "sel2metal",
    REPO_ROOT.parent / "sel2metal-cuda" / "build" / "sel2metal",
):
    if "SEL2METAL" not in os.environ and _cand_s2m.is_file():
        os.environ["SEL2METAL"] = str(_cand_s2m)
        break

from bigbabytalk.corpus import load_sharded_corpus, make_eval_windows
from bigbabytalk.diloco import (
    DiLoCoHub,
    DiLoCoWorker,
    ShardSlice,
    WorkerManifest,
    _atomic_save_npz,
    _atomic_write_json,
    build_contiguous_shards,
    compute_file_sha256,
    compute_tensors_sha256,
    load_params_from_npz,
)
from bigbabytalk.metal import eval_on_sel2metal
from bigbabytalk.preschool_benchmarks import load_preschool_benchmark
from bigbabytalk.procedural_math import (
    evaluate_heldout_arithmetic_accuracy,
)
from bigbabytalk.procedural_subjects import (
    ALL_SUBJECTS,
    evaluate_heldout_subjects_accuracy,
    parse_subjects_arg,
    synthesize_blended_story_and_subjects_stream,
    synthesize_schoolhouse_token_stream,
)
from bigbabytalk.rungs import get_rung, param_shapes
from bigbabytalk.template_grammar import configure_default_grammar_vocab
from experiments.run_diloco import verify_locked_holdout

DEFAULT_COLAB_BIN = Path.home() / ".local" / "bin" / "colab"
DEFAULT_INIT_NPZ = Path(
    "/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_local_lexicon_critic/big_lily_lexicon_critic.npz"
)
FALLBACK_INIT_NPZ = Path(
    "/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_104m_L512/big_lily_104m_L512.npz"
)
HOT_MIRROR_TARGETS = (
    Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_104m_L512/big_lily_104m_L512.npz"),
    Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_local_lexicon_critic/big_lily_lexicon_critic.npz"),
)


# ---------------------------------------------------------------------------
# Headless `colab-cli` Transport Helpers (Parallel Split + Gzip-1 + SHA-256)
# ---------------------------------------------------------------------------


def _colab_bin() -> str:
    env_b = os.environ.get("COLAB_CLI", "").strip()
    if env_b:
        return env_b
    if DEFAULT_COLAB_BIN.is_file():
        return str(DEFAULT_COLAB_BIN)
    found = shutil.which("colab")
    if found:
        return found
    raise FileNotFoundError("Could not find `colab` CLI binary; set $COLAB_CLI")


def colab_exec(session: str, py_code: str, *, timeout: int = 1200) -> subprocess.CompletedProcess:
    exe = _colab_bin()
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(py_code)
        tf_path = tf.name
    try:
        return subprocess.run(
            [exe, "exec", "-s", session, "--timeout", str(timeout), "-f", tf_path],
            capture_output=True,
            text=True,
            timeout=timeout + 25,
        )
    finally:
        Path(tf_path).unlink(missing_ok=True)


def colab_upload_small(session: str, local_p: Path, remote_p: str, *, timeout: int = 45) -> None:
    exe = _colab_bin()
    last_err = ""
    for attempt in range(2):
        try:
            r = subprocess.run(
                [exe, "upload", "-s", session, str(local_p), remote_p],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if r.returncode == 0:
                return
            last_err = f"{r.stdout} {r.stderr}".strip()
        except subprocess.TimeoutExpired:
            last_err = f"timeout after {timeout}s"
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"colab upload failed ({local_p} -> {remote_p}): {last_err}")


def colab_download_small(session: str, remote_p: str, local_p: Path, *, timeout: int = 45) -> None:
    exe = _colab_bin()
    local_p.parent.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for attempt in range(2):
        try:
            r = subprocess.run(
                [exe, "download", "-s", session, remote_p, str(local_p)],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if r.returncode == 0:
                return
            last_err = f"{r.stdout} {r.stderr}".strip()
        except subprocess.TimeoutExpired:
            last_err = f"timeout after {timeout}s"
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"colab download failed ({remote_p} -> {local_p}): {last_err}")


def colab_upload_large_verified(session: str, local_file: Path, remote_dest: str, tag: str) -> tuple[float, int]:
    """Gzip-1 stream + 20MB 4-way parallel chunk upload with exact unwrapped SHA-256 verification on Colab."""
    t0 = time.perf_counter()
    raw_sha = compute_file_sha256(local_file)
    tmp_d = Path(tempfile.mkdtemp(prefix=f"diloco_up_{tag}_"))
    wire_bytes = 0
    try:
        gz_path = tmp_d / "payload.gz"
        with open(local_file, "rb") as f_in, gzip.open(gz_path, "wb", compresslevel=1) as f_out:
            shutil.copyfileobj(f_in, f_out, length=4 * 1024 * 1024)
        wire_bytes = int(gz_path.stat().st_size)
        subprocess.run(["split", "-b", "20m", str(gz_path), str(tmp_d / "part_")], check=True)
        gz_path.unlink(missing_ok=True)
        parts = sorted(tmp_d.glob("part_*"))
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(colab_upload_small, session, p, f"/content/.{tag}_{p.name}") for p in parts]
            for f in as_completed(futs):
                f.result()
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)

    reassemble = f"""
import glob, gzip, hashlib, os, shutil
from pathlib import Path
dest = Path({remote_dest!r})
dest.parent.mkdir(parents=True, exist_ok=True)
parts = sorted(glob.glob("/content/.{tag}_part_*"))
gz_tmp = dest.parent / f".{{dest.name}}.tmp.gz"
raw_tmp = dest.parent / f".{{dest.name}}.tmp"
with open(gz_tmp, "wb") as out_gz:
    for p in parts:
        with open(p, "rb") as in_p:
            shutil.copyfileobj(in_p, out_gz, length=4 * 1024 * 1024)
        os.remove(p)
h = hashlib.sha256()
with gzip.open(gz_tmp, "rb") as f_in, open(raw_tmp, "wb") as f_out:
    while True:
        b = f_in.read(4 * 1024 * 1024)
        if not b:
            break
        h.update(b)
        f_out.write(b)
gz_tmp.unlink(missing_ok=True)
assert h.hexdigest() == {raw_sha!r}, f"Remote SHA-256 mismatch: {{h.hexdigest()}} != {raw_sha!r}"
os.replace(raw_tmp, dest)
print("UPLOAD_VERIFIED", dest.stat().st_size)
"""
    rv = colab_exec(session, reassemble, timeout=300)
    if rv.returncode != 0:
        raise RuntimeError(f"Remote unpack/verify failed for {remote_dest}: {rv.stdout} {rv.stderr}")
    return time.perf_counter() - t0, wire_bytes


def colab_download_large_verified(session: str, remote_src: str, local_dest: Path, tag: str) -> tuple[float, int]:
    """Gzip-1 compress + 20MB 4-way parallel chunk download with exact unwrapped SHA-256 verification on Mac."""
    t0 = time.perf_counter()
    prep = f"""
import glob, gzip, hashlib, json, os, shutil, subprocess
from pathlib import Path
src = Path({remote_src!r})
assert src.is_file(), f"Missing remote file {{src}}"
for old in glob.glob("/content/.dl_{tag}_part_*"):
    os.remove(old)
h = hashlib.sha256()
gz_p = Path("/content/.dl_{tag}.gz")
with open(src, "rb") as f_in, gzip.open(gz_p, "wb", compresslevel=1) as f_out:
    while True:
        b = f_in.read(4 * 1024 * 1024)
        if not b:
            break
        h.update(b)
        f_out.write(b)
wire_sz = gz_p.stat().st_size
subprocess.run(["split", "-b", "20m", str(gz_p), "/content/.dl_{tag}_part_"], check=True)
gz_p.unlink(missing_ok=True)
parts = sorted(os.path.basename(p) for p in glob.glob("/content/.dl_{tag}_part_*"))
print("DL_READY::" + json.dumps({{"raw_sha256": h.hexdigest(), "wire_bytes": wire_sz, "parts": parts}}))
"""
    rv = colab_exec(session, prep, timeout=300)
    if rv.returncode != 0 or "DL_READY::" not in rv.stdout:
        raise RuntimeError(f"Remote download prep failed for {remote_src}: {rv.stdout} {rv.stderr}")
    info = json.loads(rv.stdout.split("DL_READY::", 1)[1].splitlines()[0])
    parts: list[str] = info["parts"]
    expected_sha: str = info["raw_sha256"]
    wire_bytes = int(info["wire_bytes"])

    tmp_d = Path(tempfile.mkdtemp(prefix=f"diloco_dl_{tag}_"))
    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(colab_download_small, session, f"/content/{p}", tmp_d / p) for p in parts]
            for f in as_completed(futs):
                f.result()
        gz_local = tmp_d / "payload.gz"
        with open(gz_local, "wb") as out_gz:
            for p in parts:
                with open(tmp_d / p, "rb") as in_p:
                    shutil.copyfileobj(in_p, out_gz, length=4 * 1024 * 1024)
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        raw_tmp = local_dest.parent / f".{local_dest.name}.dl.tmp"
        h = hashlib.sha256()
        with gzip.open(gz_local, "rb") as f_in, open(raw_tmp, "wb") as f_out:
            while True:
                b = f_in.read(4 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
                f_out.write(b)
        if h.hexdigest() != expected_sha:
            raw_tmp.unlink(missing_ok=True)
            raise ValueError(f"Downloaded SHA-256 mismatch on {local_dest}: {h.hexdigest()} != {expected_sha}")
        os.replace(raw_tmp, local_dest)
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)
        colab_exec(
            session,
            f'import glob, os\nfor p in glob.glob("/content/.dl_{tag}_part_*"): os.remove(p)\n',
            timeout=60,
        )
    return time.perf_counter() - t0, wire_bytes


# ---------------------------------------------------------------------------
# Colab Worker VM Staging & Crash-Resilient Provisioning
# ---------------------------------------------------------------------------


def ensure_and_stage_colab_worker(
    session: str,
    *,
    shards_dir: Path,
    shard1_slice: ShardSlice,
    try_upgrade_gpu: bool = False,
) -> str:
    """Ensure Colab session is active, build `sel2metal` (`CUDA=1`) if missing, and stage Shard 1."""
    exe = _colab_bin()
    sess_proc = subprocess.run([exe, "sessions"], capture_output=True, text=True, timeout=20)
    active_sessions = sess_proc.stdout if sess_proc.returncode == 0 else ""

    if f"[{session}]" not in active_sessions:
        # Per Phase 0 A3 rule: try A100 -> L4 -> T4 (single clean attempt each, zero retry storms!)
        allocated = False
        candidates = (
            (["A100", "--high-mem"], ["A100"], ["L4"], ["T4", "--high-mem"], ["T4"])
            if try_upgrade_gpu
            else (["A100"], ["L4"], ["T4", "--high-mem"], ["T4"])
        )
        for flags in candidates:
            cmd = [exe, "new", "-s", session, "--gpu", flags[0], *flags[1:]]
            print(f"[colab-stage] Requesting Colab session {session!r} ({' '.join(flags)})...", flush=True)
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if r.returncode == 0:
                allocated = True
                break
            print(f"[colab-stage] {flags[0]} unavailable ({(r.stderr or r.stdout).strip()[:120]})", flush=True)
            time.sleep(3.0)
        if not allocated:
            raise RuntimeError(f"Could not allocate Colab GPU session {session!r}")

    # Verify or compile `sel2metal` (`CUDA=1`) on the Colab VM
    check_build = """
import os, subprocess
from pathlib import Path
Path("/content/bbt_diloco/src/models").mkdir(parents=True, exist_ok=True)
Path("/content/bbt_diloco/bigbabytalk").mkdir(parents=True, exist_ok=True)
Path("/content/diloco_shards_s1").mkdir(parents=True, exist_ok=True)
Path("/content/diloco_worker/rounds").mkdir(parents=True, exist_ok=True)
s2m = Path("/content/sel2metal/build-cuda/sel2metal")
if not s2m.is_file():
    subprocess.run(["sudo", "apt-get", "update", "-qq"], check=True)
    subprocess.run(["sudo", "apt-get", "install", "-y", "-qq", "libopenblas-dev", "liblapack-dev", "zlib1g-dev"], check=True)
    if not Path("/content/sel2metal").is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/tjamescouch/sel2metal.git", "/content/sel2metal"], check=True)
    if not Path("/content/sel").is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/tjamescouch/sel.git", "/content/sel"], check=True)
    subprocess.run(["make", "-C", "/content/sel2metal", "CUDA=1", "-j4", "build-cuda/sel2metal"], check=True)
info = subprocess.run([str(s2m), "info"], capture_output=True, text=True, check=True).stdout
has_shard1 = Path("/content/diloco_shards_s1/train.u16.bin").is_file()
print("COLAB_INFO::" + json.dumps({"info": info, "has_shard1": has_shard1}))
"""
    rv = colab_exec(session, "import json\n" + check_build, timeout=120)
    if rv.returncode != 0 or "COLAB_INFO::" not in rv.stdout:
        raise RuntimeError(f"Colab VM init failed: {rv.stdout} {rv.stderr}")
    vm_info = json.loads(rv.stdout.split("COLAB_INFO::", 1)[1].splitlines()[0])
    gpu_line = next(
        (ln.strip() for ln in vm_info["info"].splitlines() if "cuda gpu" in ln.lower()),
        "CUDA GPU",
    )

    # Sync `bigbabytalk` pure-SEL models + Python package modules onto Colab
    for sel_f in sorted((REPO_ROOT / "src" / "models").glob("*.sel")):
        colab_upload_small(session, sel_f, f"/content/bbt_diloco/src/models/{sel_f.name}")
    for mod_f in sorted((REPO_ROOT / "bigbabytalk").glob("*")):
        if mod_f.is_file() and mod_f.suffix in (".py", ".txt", ".json"):
            colab_upload_small(session, mod_f, f"/content/bbt_diloco/bigbabytalk/{mod_f.name}")

    # Stage disjoint Shard 1 (`second half` of TinyStories `train.u16.bin`, 32M tokens = 64 MB) if not yet present
    if not vm_info["has_shard1"]:
        print("[colab-stage] Uploading disjoint Shard 1 slice (32M tokens from 2nd half of TinyStories)...", flush=True)
        mm = np.memmap(shards_dir / "train.u16.bin", dtype=np.uint16, mode="r")
        s_tok = int(shard1_slice.start_token)
        e_tok = min(int(shard1_slice.end_token), s_tok + 32_000_000)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            s1_bin = td_p / "train.u16.bin"
            np.asarray(mm[s_tok:e_tok], dtype=np.uint16).tofile(s1_bin)
            colab_upload_large_verified(session, s1_bin, "/content/diloco_shards_s1/train.u16.bin", "shard1_u16")
            meta = json.loads((shards_dir / "corpus.meta.json").read_text(encoding="utf-8"))
            meta["train_tokens"] = int(e_tok - s_tok)
            s1_meta = td_p / "corpus.meta.json"
            s1_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            colab_upload_small(session, s1_meta, "/content/diloco_shards_s1/corpus.meta.json")
        colab_upload_small(session, shards_dir / "hold.u16.bin", "/content/diloco_shards_s1/hold.u16.bin")
        colab_upload_small(session, shards_dir / "bpe.json", "/content/diloco_shards_s1/bpe.json")

    return gpu_line


def execute_remote_colab_worker_round(
    session: str,
    *,
    local_round_dir: Path,
    rung_name: str,
    wire_dtype: str,
    cuda_backend: str,
    worker_seed: int,
    shards_dir: Path,
    shard1_slice: ShardSlice,
) -> dict[str, Any]:
    """Sync Round `t` weights Mac -> Colab, run `H` steps on `cuda-tc`, sync delta + manifest Colab -> Mac."""
    spec_obj = json.loads((local_round_dir / "round_spec.json").read_text(encoding="utf-8"))
    r_num = int(spec_obj["round"])
    remote_rdir = f"/content/diloco_worker/rounds/round_{r_num:06d}"

    for attempt in range(2):
        try:
            colab_exec(
                session,
                f'from pathlib import Path\nPath({remote_rdir + "/inbox"!r}).mkdir(parents=True, exist_ok=True)\n',
                timeout=60,
            )
            colab_upload_small(session, local_round_dir / "round_spec.json", f"{remote_rdir}/round_spec.json")
            ul_to_colab_s, ul_wire_bytes = colab_upload_large_verified(
                session,
                local_round_dir / str(spec_obj["shared_weights_file"]),
                f"{remote_rdir}/{spec_obj['shared_weights_file']}",
                f"r{r_num:04d}_w",
            )

            remote_run = f"""
import json, os, sys
from pathlib import Path
os.environ["SEL2METAL"] = "/content/sel2metal/build-cuda/sel2metal"
sys.path.insert(0, "/content/bbt_diloco")
for _mod in [k for k in list(sys.modules) if k == "bigbabytalk" or k.startswith("bigbabytalk.")]:
    sys.modules.pop(_mod, None)
from bigbabytalk.corpus import load_sharded_corpus
from bigbabytalk.diloco import DiLoCoWorker
from bigbabytalk.rungs import get_rung

corp = load_sharded_corpus(Path("/content/diloco_shards_s1"))
spec = get_rung({rung_name!r})
w = DiLoCoWorker(
    "worker_01",
    worker_dir=Path("/content/diloco_worker/state"),
    spec=spec,
    corpus=corp,
    shard_stream=corp.open_train(),
    shard_id=1,
    backend={cuda_backend!r},
    model_name="bpe",
    wire_dtype={wire_dtype!r},
    seed={int(worker_seed)},
    binary="/content/sel2metal/build-cuda/sel2metal",
)
wm = w.execute_round(Path({remote_rdir!r}))
print("WORKER01_DONE::" + json.dumps(wm.to_dict()))
"""
            rv = colab_exec(session, remote_run, timeout=3600)
            if rv.returncode != 0 or "WORKER01_DONE::" not in rv.stdout:
                raise RuntimeError(f"Remote CUDA worker_01 failed: {rv.stdout}\n{rv.stderr}")

            wm_dict = json.loads(rv.stdout.split("WORKER01_DONE::", 1)[1].splitlines()[0])
            local_inbox = local_round_dir / "inbox"
            local_inbox.mkdir(parents=True, exist_ok=True)
            dl_from_colab_s, dl_wire_bytes = colab_download_large_verified(
                session,
                f"{remote_rdir}/inbox/{wm_dict['delta_file']}",
                local_inbox / str(wm_dict["delta_file"]),
                f"r{r_num:04d}_d1",
            )

            # Record real network download/upload seconds & compressed wire bytes in worker_01's manifest!
            wm_dict["download_s"] = round(float(ul_to_colab_s), 3)
            wm_dict["upload_s"] = round(float(dl_from_colab_s), 3)
            wm_dict["bytes_downloaded"] = int(ul_wire_bytes)
            wm_dict["bytes_uploaded"] = int(dl_wire_bytes)
            _atomic_write_json(local_inbox / "manifest_worker_01.json", wm_dict)

            # Clean remote previous round weights so `/content` disk stays O(1)
            colab_exec(
                session,
                f'import shutil\nshutil.rmtree({remote_rdir!r}, ignore_errors=True)\n',
                timeout=60,
            )
            return wm_dict
        except Exception as exc:
            if attempt == 0:
                print(
                    f"[colab-recover] Round {r_num} Colab worker hit error ({exc}); re-staging session {session!r} and retrying...",
                    flush=True,
                )
                ensure_and_stage_colab_worker(session, shards_dir=shards_dir, shard1_slice=shard1_slice)
            else:
                raise
    raise RuntimeError("Unreachable")


def _run_isolated_ood_subprocess(
    *,
    ckpt_npz: Path,
    rung_name: str,
    shards_dir: Path,
    thesaurus_vocab_limit: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run CPU NumPy OOD & Preschool evaluation in a short-lived child process so 100% of 1.73B eval RSS returns to macOS immediately on exit."""
    code = (
        "import json, math, sys, numpy as np\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from bigbabytalk.corpus import load_sharded_corpus\n"
        "from bigbabytalk.rungs import get_rung, param_shapes\n"
        "from bigbabytalk.template_grammar import configure_default_grammar_vocab\n"
        "from bigbabytalk.procedural_math import evaluate_heldout_arithmetic_accuracy\n"
        "from bigbabytalk.procedural_subjects import evaluate_heldout_subjects_accuracy\n"
        "from bigbabytalk.preschool_benchmarks import load_preschool_benchmark\n"
        "from bigbabytalk import reference as _ref\n"
        "ckpt_p, rung_s, shards_s, th_lim = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]\n"
        "corp = load_sharded_corpus(shards_s)\n"
        "spec = get_rung(rung_s)\n"
        "configure_default_grammar_vocab(th_lim, param_count=spec.param_count(corp.vocab_size))\n"
        "dims = spec.sel_data_dims(corp.vocab_size)\n"
        "shapes = param_shapes(**{k: dims[k] for k in ('V','L','DM','DK','NH','DH','NL')})\n"
        "eval_L = min(int(spec.L), 256)\n"
        "theta_f32 = {}\n"
        "with np.load(ckpt_p, allow_pickle=False) as zc:\n"
        "    for k, sh in shapes.items():\n"
        "        arr = np.asarray(zc[f'p::{k}'], dtype=np.float32).reshape(sh)\n"
        "        theta_f32[k] = np.ascontiguousarray(arr[:eval_L]) if (k == 'posenc0.P' and arr.shape[0] > eval_L) else arr\n"
        "enc_plain = lambda s: corp.encode(s, fallback=' ')\n"
        "m_res = evaluate_heldout_arithmetic_accuracy(theta_f32, enc_plain, L=eval_L)\n"
        "s_res = evaluate_heldout_subjects_accuracy(theta_f32, enc_plain, L=eval_L)\n"
        "ps_by, ps_hits, ps_tot = {}, 0, 0\n"
        "for s_name in ('babi', 'arc_easy', 'blimp'):\n"
        "    try:\n"
        "        items = load_preschool_benchmark(s_name, split='test', limit=12, shuffle=True, seed=4242)\n"
        "    except Exception:\n"
        "        continue\n"
        "    s_hit = s_cnt = 0\n"
        "    for it in (items or []):\n"
        "        if not it.choices or it.correct_index < 0: continue\n"
        "        p_ids = [int(x) for x in enc_plain(it.format_prompt() + ' ')] if it.format_prompt() else []\n"
        "        rows, spans, max_row = [], [], 8\n"
        "        for ch in it.choices:\n"
        "            c_ids = [int(x) for x in enc_plain(ch)] or [0]\n"
        "            seq = (p_ids + c_ids)[-(eval_L + 1):]\n"
        "            if len(seq) < 2: seq = [0, c_ids[0]]\n"
        "            c_eff = c_ids[-min(len(c_ids), len(seq) - 1):]\n"
        "            rows.append(seq[:-1])\n"
        "            spans.append((len(seq) - 1 - len(c_eff), c_eff))\n"
        "            max_row = max(max_row, len(seq) - 1)\n"
        "        X_b = np.zeros((len(rows), max_row), dtype=np.int32)\n"
        "        for ri, r_seq in enumerate(rows): X_b[ri, :len(r_seq)] = np.asarray(r_seq, dtype=np.int32)\n"
        "        logits_b = _ref.forward_batch({k: (v[:max_row] if k == 'posenc0.P' else v) for k, v in theta_f32.items()}, X_b)\n"
        "        best_ci, best_lp = 0, -1e30\n"
        "        for ci, (st_pos, c_eff) in enumerate(spans):\n"
        "            lp = 0.0\n"
        "            for ti, tok_id in enumerate(c_eff):\n"
        "                row_lg = np.asarray(logits_b[ci, st_pos + ti], dtype=np.float64)\n"
        "                mx = float(np.max(row_lg))\n"
        "                lp += float(row_lg[tok_id] - (mx + math.log(float(np.sum(np.exp(row_lg - mx))))))\n"
        "            lp /= float(max(1, len(c_eff)))\n"
        "            if lp > best_lp: best_lp, best_ci = lp, ci\n"
        "        s_hit += int(best_ci == it.correct_index); s_cnt += 1\n"
        "    if s_cnt > 0:\n"
        "        ps_by[s_name] = round(s_hit / float(s_cnt), 4); ps_hits += s_hit; ps_tot += s_cnt\n"
        "ps_res = {'accuracy': round(ps_hits / float(max(1, ps_tot)), 4) if ps_tot > 0 else 0.0, 'evaluated': ps_tot, 'by_suite': ps_by}\n"
        "print('OOD_SUBPROC_JSON::' + json.dumps([m_res, s_res, ps_res]), flush=True)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(ckpt_npz), str(rung_name), str(shards_dir), str(thesaurus_vocab_limit)],
        capture_output=True,
        text=True,
        check=True,
    )
    for ln in reversed(proc.stdout.splitlines()):
        if ln.startswith("OOD_SUBPROC_JSON::"):
            m_r, s_r, p_r = json.loads(ln.split("OOD_SUBPROC_JSON::", 1)[1])
            return m_r, s_r, p_r
    raise RuntimeError(f"Isolated OOD eval subprocess missing JSON payload: {proc.stderr[-400:]}")


def hot_mirror_big_lily_checkpoint(theta_f64: dict[str, np.ndarray]) -> None:
    """Atomically mirror the Hub's latest `Big-Lily` weights (`float32` `p::*`) so `chat_big_kid.py` hot-reloads live."""
    arrays = {f"p::{k}": np.ascontiguousarray(v, dtype=np.float32) for k, v in sorted(theta_f64.items())}
    for target in HOT_MIRROR_TARGETS:
        if target.parent.is_dir():
            _atomic_save_npz(target, arrays, compressed=False)


def _existing_valid_manifest(round_dir: Path, worker_id: str) -> WorkerManifest | None:
    spec_p = round_dir / "round_spec.json"
    mp = round_dir / "inbox" / f"manifest_{worker_id}.json"
    if not spec_p.is_file() or not mp.is_file():
        return None
    try:
        spec_obj = json.loads(spec_p.read_text(encoding="utf-8"))
        wm = WorkerManifest.from_dict(json.loads(mp.read_text(encoding="utf-8")))
        dp = round_dir / "inbox" / wm.delta_file
        if (
            wm.round == int(spec_obj["round"])
            and wm.steps > 0
            and wm.tokens > 0
            and wm.base_weights_sha256 == str(spec_obj["base_weights_sha256"])
            and dp.is_file()
            and compute_file_sha256(dp) == wm.delta_file_sha256
        ):
            return wm
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Main Simultaneous Dual-Hardware DiLoCo Orchestrator
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Simultaneous Mac Metal + Colab CUDA DiLoCo on L=512 Big-Lily")
    ap.add_argument("--session", default="big-lily-uni")
    ap.add_argument("--shards", default="/Users/jamescouch/dev/bigbabytalk/artifacts/ts_bpe_full")
    ap.add_argument("--lock", default=str(REPO_ROOT / "configs" / "diloco_lock.json"))
    ap.add_argument(
        "--work-dir",
        default="/Users/jamescouch/dev/bigbabytalk/checkpoints/diloco_big_lily_L512_mixed",
    )
    ap.add_argument("--rung", default="BIG_LILY_L512")
    ap.add_argument("--init-npz", default=str(DEFAULT_INIT_NPZ))
    ap.add_argument("--H", type=int, default=150, help="Inner AdamW steps per worker per DiLoCo sync round")
    ap.add_argument("--rounds", type=int, default=24, help="Total outer DiLoCo Nesterov sync rounds to run")
    ap.add_argument("--eta", type=float, default=None, help="Outer Nesterov lr (defaults to 0.7 multi-GPU, 0.80 mac-studio-only)")
    ap.add_argument("--mu", type=float, default=None, help="Outer Nesterov momentum (defaults to 0.9 multi-GPU, 0.25 mac-studio-only to prevent 7x single-GPU overshoot)")
    ap.add_argument("--wire-dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--mac-backend", default="metal-f32")
    ap.add_argument("--cuda-backend", default="cuda-tc")
    ap.add_argument(
        "--enable-cpu-math-worker",
        action="store_true",
        default=True,
        help="Run a concurrent 3rd DiLoCo worker on Mac Studio Accelerate CPU (`float64`) learning on-the-fly procedural arithmetic",
    )
    ap.add_argument("--no-cpu-math-worker", dest="enable_cpu_math_worker", action="store_false")
    ap.add_argument("--cpu-math-H", type=int, default=24, help="Inner steps per round for the Mac CPU procedural schoolhouse worker")
    ap.add_argument("--cpu-math-batch", type=int, default=4, help="Batch size for the Mac CPU procedural schoolhouse worker")
    ap.add_argument("--cpu-math-mix", type=float, default=0.10, help="Convex mix share for the Mac CPU procedural schoolhouse worker")
    ap.add_argument(
        "--subjects",
        default="default",
        help="Comma-separated procedural subjects (`default`/`all` excludes `sel_code` unless `--include-code` is set)",
    )
    ap.add_argument(
        "--include-code",
        dest="include_code",
        action="store_true",
        default=os.environ.get("BBT_INCLUDE_CODE", "0") == "1",
        help="Include `sel_code` Selection Calculus / code passages in procedural training corpora (excluded by default)",
    )
    ap.add_argument(
        "--exclude-code",
        dest="include_code",
        action="store_false",
        help="Exclude `sel_code` / code passages from training corpora (default)",
    )
    ap.add_argument(
        "--gpu-subject-blend",
        type=float,
        default=0.24,
        help="Fraction of Mac GPU Worker 0's token stream interleaved with fresh procedural schoolhouse episodes (0..0.85)",
    )
    ap.add_argument(
        "--plays-blend",
        type=float,
        default=0.18,
        help="Fraction of Mac GPU Worker 0's token stream interleaved with CC0 Standard Ebooks prose play dialogues",
    )
    ap.add_argument(
        "--preschool-blend",
        type=float,
        default=0.15,
        help="Fraction of Mac GPU Worker 0's token stream interleaved with cached ~/.cache/sel/benchmarks train-only preschool Q&A (bAbI + ARC-Easy train splits; 0.0 disables)",
    )
    ap.add_argument(
        "--bpe-dropout",
        type=float,
        default=0.0,
        help="Lossless Provilkov et al. BPE-Dropout merge-skip rate (e.g. 0.06) during procedural/play encoding (0.0 disables)",
    )
    ap.add_argument(
        "--word-dropout",
        type=float,
        default=0.0,
        help="Asymmetric whole-word input dropout rate on X (e.g. 0.08) masking full multi-subword words while keeping Y pristine",
    )
    ap.add_argument(
        "--thesaurus-vocab-limit",
        default="auto",
        help="Thesaurus dictionary vocabulary budget: 'auto' (scales with --rung brain size), 'full' (all WordNet synsets), integer word cap (e.g. 40), or fraction (e.g. 0.30)",
    )
    ap.add_argument(
        "--cuda-round-timeout",
        type=float,
        default=480.0,
        help="Max wall seconds to wait for Colab CUDA worker per round before closing on Mac GPU+CPU quorum",
    )
    ap.add_argument(
        "--mac-studio-only",
        action="store_true",
        help="Run Bigger-Lily / Big-Lily strictly on Mac Studio (Metal GPU + 32-core Accelerate CPU) with zero Colab calls",
    )
    ap.add_argument("--no-hot-mirror", action="store_true", help="Skip mirroring to emergent-inference REPL bundle")
    ap.add_argument(
        "--online-alpha",
        type=float,
        default=0.15,
        help="Convex blend share (0..0.35) for live Kindera online deltas merged each DiLoCo round (use 0.05 near plateau)",
    )
    ap.add_argument(
        "--ood-eval-every",
        type=int,
        default=1,
        help="Run pure-NumPy OOD/Preschool suite every N rounds while running fast Metal tail_loss eval every round",
    )
    ap.add_argument(
        "--sync-mode",
        default="auto",
        choices=["auto", "diloco", "direct"],
        help="Synchronization mode: 'auto' uses distributed DiLoCo Hub when >=2 compute nodes are active and direct single-node Metal AdamW bursts when 1 node is active; 'diloco' or 'direct' forces either mode.",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--try-upgrade-gpu", action="store_true")
    args = ap.parse_args(argv)
    if args.eta is None:
        args.eta = 0.80 if args.mac_studio_only else 0.70
    if args.mu is None:
        # Canonical mu=0.9 amplifies steady-state step gain by 1/(1-0.9)=10x (7x with eta=0.7), which
        # compensates 1/sqrt(K) averaging across K=8..64 GPU workers over H=500 steps, but overshoots
        # on single-GPU H=24 (`outer_vel_norm` 0.71 -> 8.97). Damping to mu=0.25 keeps gain ~1.07x.
        args.mu = 0.25 if args.mac_studio_only else 0.90

    shards_dir = Path(args.shards)
    corp = load_sharded_corpus(shards_dir)
    verify_locked_holdout(corp, shards_dir, Path(args.lock))

    spec = get_rung(args.rung)
    approx_params = spec.param_count(corp.vocab_size)
    if approx_params >= 500_000_000:
        # Never spawn a concurrent 40+ GB float64 CPU worker or 14 GB 104M hot-mirror copy on >=500M models!
        args.no_hot_mirror = True
        if args.enable_cpu_math_worker and "--enable-cpu-math-worker" not in (argv or sys.argv[1:]):
            args.enable_cpu_math_worker = False
        if int(args.ood_eval_every) <= 1 and "--ood-eval-every" not in (argv or sys.argv[1:]):
            args.ood_eval_every = 8
    vocab_budget = configure_default_grammar_vocab(
        args.thesaurus_vocab_limit,
        param_count=approx_params,
    )
    print(
        f"[diloco-L{spec.L}] Thesaurus vocabulary budget: mode={vocab_budget.mode} | "
        f"active={vocab_budget.active_unique_words}/{vocab_budget.full_unique_words} synset words "
        f"(max_per_synset={vocab_budget.max_per_synset or 'full'})",
        flush=True,
    )
    # Cap holdout windows on rapid DiLoCo sync rounds (and to 4 strided windows on >=800M / L>=2048 models to eliminate 40+ GB eval memory spikes!)
    max_ev_win = 4 if (spec.L >= 2048 or spec.param_count(corp.vocab_size) >= 800_000_000) else 64
    Xte, Yte = make_eval_windows(corp.open_hold(), spec.L, max_windows=max_ev_win, stride=spec.L2)
    clen = corp.clen_vector
    dims = spec.sel_data_dims(corp.vocab_size)
    shapes = param_shapes(**{k: dims[k] for k in ("V", "L", "DM", "DK", "NH", "DH", "NL")})

    work_dir_early = Path(args.work_dir)
    if (work_dir_early / "hub" / "hub_checkpoint.npz").is_file():
        print(f"[diloco-L{spec.L}] Resuming directly from {work_dir_early / 'hub' / 'hub_checkpoint.npz'} (skipping duplicate init_npz load)...", flush=True)
        init_params = None
    else:
        init_npz = Path(args.init_npz)
        if not init_npz.is_file() and FALLBACK_INIT_NPZ.is_file():
            init_npz = FALLBACK_INIT_NPZ
        print(f"[diloco-L{spec.L}] Loading warm L={spec.L} Big-Lily checkpoint from {init_npz}...", flush=True)
        init_params = load_params_from_npz(init_npz, shapes)

    train_mm = corp.open_train()
    n_story_shards = 1 if args.mac_studio_only else 2
    story_shards = build_contiguous_shards(int(train_mm.shape[0]), n_story_shards, min_context_L=spec.L)
    cpu_worker_id = "worker_01" if args.mac_studio_only else "worker_02"
    cpu_shard_id = 1 if args.mac_studio_only else 2
    if args.mac_studio_only:
        num_workers = 2 if args.enable_cpu_math_worker else 1
    else:
        num_workers = 3 if args.enable_cpu_math_worker else 2
    shards = (
        (*story_shards, ShardSlice(shard_id=cpu_shard_id, start_token=0, end_token=131_072))
        if args.enable_cpu_math_worker
        else story_shards
    )
    work_dir = Path(args.work_dir)
    hub_dir = work_dir / "hub"
    total_steps_per_worker = int(args.rounds) * int(args.H)

    worker_overrides: dict[str, dict[str, int]] = {}
    worker_mix: dict[str, float] = {}
    agg_mode = "token_weighted"
    if args.enable_cpu_math_worker:
        agg_mode = "norm_bounded_mix"
        m_share = min(0.25, max(0.02, float(args.cpu_math_mix)))
        if args.mac_studio_only:
            worker_mix = {"worker_00": 1.0 - m_share, cpu_worker_id: m_share}
        else:
            story_share = 0.5 * (1.0 - m_share)
            worker_mix = {"worker_00": story_share, "worker_01": story_share, cpu_worker_id: m_share}
        worker_overrides[cpu_worker_id] = {
            "steps": int(args.cpu_math_H),
            "batch_size": int(args.cpu_math_batch),
            "horizon_steps": int(args.rounds) * int(args.cpu_math_H),
        }

    hub = DiLoCoHub(
        hub_dir,
        spec=spec,
        vocab_size=corp.vocab_size,
        model_name="bpe",
        num_workers=num_workers,
        inner_steps_H=args.H,
        total_steps_per_worker=total_steps_per_worker,
        eta=args.eta,
        mu=args.mu,
        wire_dtype=args.wire_dtype,
        shards=shards,
        init_params=init_params,
        seed=args.seed,
        worker_overrides=worker_overrides,
        aggregation_mode=agg_mode,  # type: ignore[arg-type]
        worker_mix_weights=worker_mix,
    )
    # Free duplicate 7.55 GB float64 init_params dict immediately once Hub holds canonical theta
    del init_params
    import gc
    gc.collect()
    if hub.total_steps_per_worker < total_steps_per_worker:
        hub.total_steps_per_worker = total_steps_per_worker
    cur_spec_p = hub.round_dir(hub.round) / "round_spec.json"
    if cur_spec_p.is_file():
        try:
            cs = json.loads(cur_spec_p.read_text(encoding="utf-8"))
            w0_assign = (cs.get("assignments") or {}).get("worker_00") or {}
            if int(w0_assign.get("steps", 0)) <= 0 or int(w0_assign.get("horizon_steps", 0)) < total_steps_per_worker:
                for stale_f in (hub.round_dir(hub.round) / "inbox").glob("*"):
                    stale_f.unlink(missing_ok=True)
                hub.publish_round()
        except Exception:
            hub.publish_round()
    if abs(hub.eta - float(args.eta)) > 1e-9 or abs(hub.mu - float(args.mu)) > 1e-9:
        hub.eta = float(args.eta)
        hub.mu = float(args.mu)
        hub.save_hub_checkpoint()
    if hub.param_count >= hub.disk_stream_threshold:
        hub.offload_ram()

    mac_worker = DiLoCoWorker(
        "worker_00",
        worker_dir=work_dir / "workers" / "worker_00",
        spec=spec,
        corpus=corp,
        shard_stream=train_mm[story_shards[0].start_token : story_shards[0].end_token],
        shard_id=0,
        backend=args.mac_backend,
        model_name="bpe",
        wire_dtype=args.wire_dtype,
        seed=args.seed,
        Xte_eval=Xte,
        Yte_eval=Yte,
    )

    active_subjects = parse_subjects_arg(args.subjects, include_code=bool(args.include_code))
    cpu_math_worker: DiLoCoWorker | None = None
    if args.enable_cpu_math_worker:
        init_math_stream = synthesize_schoolhouse_token_stream(
            lambda s: corp.encode(s, fallback=" "),
            seed=args.seed + 900_000,
            subjects=active_subjects,
            min_tokens=max(131_072, spec.L * max(args.cpu_math_batch, 4) * max(args.cpu_math_H, 8) + 4096),
        )
        cpu_math_worker = DiLoCoWorker(
            cpu_worker_id,
            worker_dir=work_dir / "workers" / f"{cpu_worker_id}_cpu_math",
            spec=spec,
            corpus=corp,
            shard_stream=init_math_stream,
            shard_id=cpu_shard_id,
            backend="cpu",
            model_name="bpe",
            wire_dtype=args.wire_dtype,
            seed=args.seed + 2 * 10_007,
            Xte_eval=Xte[:8],
            Yte_eval=Yte[:8],
        )

    colab_ready = False
    if args.mac_studio_only:
        gpu_desc = "disabled (--mac-studio-only: Mac Metal GPU + Mac 32-core CPU)"
    else:
        try:
            gpu_desc = ensure_and_stage_colab_worker(
                args.session,
                shards_dir=shards_dir,
                shard1_slice=story_shards[1],
                try_upgrade_gpu=args.try_upgrade_gpu,
            )
            colab_ready = True
        except Exception as stage_exc:
            gpu_desc = f"offline ({str(stage_exc)[:120]}) — running Mac Metal full-corpus quorum"
            mac_worker.shard_stream = train_mm
    print(
        f"[diloco-L{spec.L}] Colab CUDA Worker 1: {gpu_desc} | Mac GPU subject_blend={args.gpu_subject_blend:.0%} across {','.join(active_subjects)}",
        flush=True,
    )
    if cpu_math_worker is not None:
        print(
            f"[diloco-L{spec.L}] Mac Studio CPU Worker 2 ready: cpu-accelerate-f64 "
            f"(on-the-fly 6-subject schoolhouse: {','.join(active_subjects)}, H={args.cpu_math_H}, batch={args.cpu_math_batch}, mix={args.cpu_math_mix:.0%})",
            flush=True,
        )
    active_compute_nodes = 1 + (1 if colab_ready else 0) + (1 if cpu_math_worker is not None else 0)
    if args.sync_mode == "auto":
        effective_sync_mode = "diloco" if active_compute_nodes >= 2 else "direct"
    else:
        effective_sync_mode = str(args.sync_mode)
    direct_weights_p = work_dir / "direct_weights_f32.npz"
    print(
        f"[sync-mode] requested={args.sync_mode} | active_compute_nodes={active_compute_nodes} -> effective_sync_mode={effective_sync_mode}",
        flush=True,
    )
    if effective_sync_mode == "direct":
        hub.offload_ram()
        if not direct_weights_p.is_file():
            from bigbabytalk.diloco import _StreamingNpzWriter, _open_npz_nocache
            src_seed_npz = hub.checkpoint_path if hub.checkpoint_path.is_file() else Path(args.init_npz)
            print(
                f"[direct-metal] Seeding float32 direct checkpoint {direct_weights_p} from {src_seed_npz} (eliminating 27.6 GB float64 DiLoCo Hub round-trips)...",
                flush=True,
            )
            with _open_npz_nocache(src_seed_npz) as zs, _StreamingNpzWriter(direct_weights_p, compressed=False) as wd:
                s_files = set(zs.files)
                for k_s in sorted(shapes):
                    sh_s = shapes[k_s]
                    pk_s = f"p::{k_s}" if f"p::{k_s}" in s_files else k_s
                    arr_s = np.ascontiguousarray(np.asarray(zs[pk_s], dtype=np.float32).reshape(sh_s))
                    wd.write(f"p::{k_s}", arr_s)
                    del arr_s
                wd.commit()
    elif direct_weights_p.is_file() and hub.checkpoint_path.is_file():
        # Seamless handoff back to multi-node DiLoCo if single-node direct bursts ran more recently!
        if direct_weights_p.stat().st_mtime > hub.checkpoint_path.stat().st_mtime + 1.0:
            from bigbabytalk.diloco import _StreamingNpzWriter, _open_npz_nocache
            print(
                f"[sync-mode] Promoting newer direct single-node weights {direct_weights_p} into multi-node DiLoCo Hub checkpoint...",
                flush=True,
            )
            with _open_npz_nocache(direct_weights_p) as zd, _open_npz_nocache(hub.checkpoint_path) as zh, _StreamingNpzWriter(
                hub.checkpoint_path, compressed=False
            ) as wh:
                for hk in zh.files:
                    if not hk.startswith("p::"):
                        wh.write(hk, np.asarray(zh[hk]))
                for k_s in sorted(shapes):
                    sh_s = shapes[k_s]
                    wh.write(f"p::{k_s}", np.ascontiguousarray(np.asarray(zd[f"p::{k_s}"], dtype=np.float64).reshape(sh_s)))
                wh.commit()
            hub.publish_round()
            hub.offload_ram()

    def _build_preschool_train_tokens(enc_callable: Any, *, rng_seed: int, target_tokens: int) -> np.ndarray:
        """Encode train-only preschool Q&A (`babi/train` + `arc_easy/train` from `~/.cache/sel/benchmarks/`) into native-BPE dialogue tokens."""
        import random as _ps_rng

        rng = _ps_rng.Random(rng_seed)
        pool = []
        for s_name in ("babi", "arc_easy"):
            try:
                pool.extend(
                    load_preschool_benchmark(
                        s_name,  # type: ignore[arg-type]
                        split="train",
                        limit=512,
                        shuffle=True,
                        seed=rng_seed + (17 if s_name == "babi" else 31),
                    )
                )
            except Exception:
                continue
        if not pool:
            return np.zeros((0,), dtype=np.uint16)
        rng.shuffle(pool)
        out_ids: list[int] = []
        idx = 0
        while len(out_ids) < target_tokens:
            it = pool[idx % len(pool)]
            idx += 1
            q_body = f"{it.context} {it.question}".strip().replace('"', "'")
            a_body = it.answer_text.strip().replace('"', "'")
            if not q_body or not a_body:
                continue
            q_verb = "asked" if q_body.endswith("?") else "said"
            a_end = "" if a_body[-1] in ".!?" else "."
            episode = f'"{q_body}" {q_verb} Sam.\n"{a_body}{a_end}" said Lily.\n\n'
            out_ids.extend(int(t) for t in enc_callable(episode))
        return np.asarray(out_ids[:target_tokens], dtype=np.uint16)

    def _eval_fast_ood_and_preschool(theta_dict: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Evaluate held-out math, 12-subject OOD, and held-out preschool test benchmarks using compact float32 views & L<=256."""
        from bigbabytalk import reference as _ref

        eval_L = min(int(spec.L), 256)
        theta_f32: dict[str, np.ndarray] = {}
        for k, v in theta_dict.items():
            if k == "posenc0.P" and v.shape[0] > eval_L:
                theta_f32[k] = np.asarray(v[:eval_L], dtype=np.float32)
            else:
                theta_f32[k] = np.asarray(v, dtype=np.float32)
        enc_plain = lambda s: corp.encode(s, fallback=" ")
        m_res = evaluate_heldout_arithmetic_accuracy(theta_f32, enc_plain, L=eval_L)
        s_res = evaluate_heldout_subjects_accuracy(theta_f32, enc_plain, L=eval_L)

        # Held-out preschool test evaluation (`babi/test` + `arc_easy/test` + `blimp/test`, strictly disjoint from `train`!)
        ps_by_suite: dict[str, float] = {}
        ps_hits = 0
        ps_tot = 0
        for s_name in ("babi", "arc_easy", "blimp"):
            try:
                items = load_preschool_benchmark(s_name, split="test", limit=12, shuffle=True, seed=4242)  # type: ignore[arg-type]
            except Exception:
                continue
            if not items:
                continue
            s_hit = 0
            s_cnt = 0
            for it in items:
                if not it.choices or it.correct_index < 0:
                    continue
                p_ids = [int(x) for x in enc_plain(it.format_prompt() + " ")] if it.format_prompt() else []
                rows: list[list[int]] = []
                spans: list[tuple[int, list[int]]] = []
                max_row = 8
                for ch in it.choices:
                    c_ids = [int(x) for x in enc_plain(ch)] or [0]
                    seq = (p_ids + c_ids)[-(eval_L + 1) :]
                    if len(seq) < 2:
                        seq = [0, c_ids[0]]
                    c_eff = c_ids[-min(len(c_ids), len(seq) - 1) :]
                    st_pos = len(seq) - 1 - len(c_eff)
                    rows.append(seq[:-1])
                    spans.append((st_pos, c_eff))
                    max_row = max(max_row, len(seq) - 1)
                X_b = np.zeros((len(rows), max_row), dtype=np.int32)
                for ri, r_seq in enumerate(rows):
                    X_b[ri, : len(r_seq)] = np.asarray(r_seq, dtype=np.int32)
                logits_b = _ref.forward_batch(
                    {k: (v[:max_row] if k == "posenc0.P" else v) for k, v in theta_f32.items()},
                    X_b,
                )
                best_ci = 0
                best_lp = -1e30
                for ci, (st_pos, c_eff) in enumerate(spans):
                    lp = 0.0
                    for ti, tok_id in enumerate(c_eff):
                        row_lg = np.asarray(logits_b[ci, st_pos + ti], dtype=np.float64)
                        mx = float(np.max(row_lg))
                        lp += float(row_lg[tok_id] - (mx + math.log(float(np.sum(np.exp(row_lg - mx))))))
                    lp /= float(max(1, len(c_eff)))
                    if lp > best_lp:
                        best_lp = lp
                        best_ci = ci
                hit = int(best_ci == it.correct_index)
                s_hit += hit
                s_cnt += 1
            if s_cnt > 0:
                ps_by_suite[s_name] = round(s_hit / float(s_cnt), 4)
                ps_hits += s_hit
                ps_tot += s_cnt
        del theta_f32
        gc.collect()
        ps_res = {
            "accuracy": round(ps_hits / float(max(1, ps_tot)), 4) if ps_tot > 0 else 0.0,
            "evaluated": ps_tot,
            "by_suite": ps_by_suite,
        }
        return m_res, s_res, ps_res

    def _load_eval_theta_f32_from_hub() -> dict[str, np.ndarray]:
        """Load compact `float32` (`3.77 GB` instead of `7.55 GB` `float64`) view from disk when `hub.theta` is offloaded."""
        if hub.theta:
            return {k: np.asarray(v, dtype=np.float32) for k, v in hub.theta.items()}
        with np.load(hub.checkpoint_path, allow_pickle=False) as zc:
            return {
                k: np.asarray(zc[f"p::{k}"], dtype=np.float32).reshape(sh)
                for k, sh in shapes.items()
            }

    progress_path = work_dir / "diloco_big_lily_progress.json"
    if progress_path.is_file() and hub.round > 0:
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        progress["subjects"] = list(active_subjects)
        progress["gpu_subject_blend"] = float(args.gpu_subject_blend)
        progress["preschool_blend"] = float(args.preschool_blend)
        print(
            f"[diloco-L{spec.L} | resume round={hub.round}] Skipping redundant Round-0 re-eval; entering Round {hub.round + 1} immediately!",
            flush=True,
        )
    else:
        r0_weights_npz = hub.round_dir(hub.round) / "shared_weights.npz"
        if not r0_weights_npz.is_file():
            hub.publish_round()
        hub.offload_ram()
        ev0 = eval_on_sel2metal(
            model="bpe",
            spec=spec,
            params=None,
            params_npz=r0_weights_npz if r0_weights_npz.is_file() else hub.checkpoint_path,
            Xte=Xte,
            Yte=Yte,
            vocab_size=corp.vocab_size,
            clen=clen,
            sel2metal_backend=args.mac_backend,
        )
        if hub.param_count >= 250_000_000:
            math0, subj0, preschool0 = _run_isolated_ood_subprocess(
                ckpt_npz=r0_weights_npz if r0_weights_npz.is_file() else hub.checkpoint_path,
                rung_name=args.rung,
                shards_dir=shards_dir,
                thesaurus_vocab_limit=args.thesaurus_vocab_limit,
            )
        else:
            theta0_f32 = _load_eval_theta_f32_from_hub()
            math0, subj0, preschool0 = _eval_fast_ood_and_preschool(theta0_f32)
            del theta0_f32
            gc.collect()
        print(
            f"[diloco-L{spec.L} | start round={hub.round}] L={spec.L} holdout full={ev0['loss']:.5f} | "
            f"strided_tail={ev0['tail_loss']:.5f} nats/char | OOD_subjects={float(subj0['accuracy'])*100:.1f}% "
            f"(math={math0['accuracy']*100:.1f}%) | preschool_test={float(preschool0['accuracy'])*100:.1f}% {preschool0['by_suite']}",
            flush=True,
        )
        progress = (
            json.loads(progress_path.read_text(encoding="utf-8"))
            if progress_path.is_file()
            else {
                "rung": args.rung,
                "params": hub.param_count,
                "context_L": spec.L,
                "num_workers": num_workers,
                "aggregation_mode": agg_mode,
                "worker_mix_weights": worker_mix,
                "batch_per_gpu_worker": spec.batch,
                "inner_steps_H": args.H,
                "cpu_math_H": args.cpu_math_H if args.enable_cpu_math_worker else 0,
                "cpu_math_batch": args.cpu_math_batch if args.enable_cpu_math_worker else 0,
                "wire_dtype": args.wire_dtype,
                "eta": args.eta,
                "mu": args.mu,
                "mac_backend": args.mac_backend,
                "cuda_backend": args.cuda_backend,
                "cuda_gpu": gpu_desc,
                "start_full_nats_per_char": ev0["loss"],
                "start_tail_nats_per_char": ev0["tail_loss"],
                "start_ood_math_accuracy": math0["accuracy"],
                "start_ood_subjects_accuracy": subj0["accuracy"],
                "start_ood_by_subject": subj0["by_subject"],
                "start_preschool_test_accuracy": preschool0["accuracy"],
                "start_preschool_by_suite": preschool0["by_suite"],
                "subjects": list(active_subjects),
                "gpu_subject_blend": float(args.gpu_subject_blend),
                "preschool_blend": float(args.preschool_blend),
                "rounds": [],
            }
        )
    progress["sync_mode"] = effective_sync_mode
    progress["requested_sync_mode"] = args.sync_mode
    progress["active_compute_nodes"] = active_compute_nodes
    progress["inner_steps_H"] = args.H
    _atomic_write_json(progress_path, progress)

    t_run0 = time.perf_counter()
    cur_round = max(int(hub.round), len(progress.get("rounds") or []))
    cur_tokens_seen = max(
        int(hub.total_tokens_seen),
        int((progress.get("rounds") or [{}])[-1].get("tokens_seen", 0)) if (progress.get("rounds")) else 0,
    )
    while cur_round < args.rounds:
        r_num = cur_round
        if effective_sync_mode == "direct":
            print(
                f"\n=== [Direct Single-Node Metal L={spec.L} | Burst {r_num + 1}/{args.rounds}] "
                f"Mac GPU ({args.mac_backend}, steps={args.H}, +{args.gpu_subject_blend:.0%} subj, +{args.plays_blend:.0%} plays, zero DiLoCo Hub overhead) ===",
                flush=True,
            )
            t_round0 = time.perf_counter()
            import random as _py_random
            drop_rng = _py_random.Random(args.seed + 5_000_000 + r_num * 31_337)
            bpe_drop_p = max(0.0, min(0.25, float(args.bpe_dropout)))
            enc_fn = lambda s: corp.encode(s, fallback=" ", bpe_dropout=bpe_drop_p, rng=drop_rng)
            total_gpu_toks = max(262_144, int(args.H) * int(spec.batch) * int(spec.L) + 16_384)
            fresh_mac_gpu_stream = (
                synthesize_blended_story_and_subjects_stream(
                    train_mm[story_shards[0].start_token : story_shards[0].end_token],
                    enc_fn,
                    seed=args.seed + 2_000_000 + r_num * 17_389,
                    total_tokens=total_gpu_toks,
                    subject_fraction=float(args.gpu_subject_blend),
                    plays_fraction=float(args.plays_blend),
                    block_tokens=max(2048, int(spec.L) * 2),
                    subjects=active_subjects,
                )
                if (float(args.gpu_subject_blend) > 0.0 or float(args.plays_blend) > 0.0 or float(args.preschool_blend) > 0.0)
                else None
            )
            if fresh_mac_gpu_stream is not None and float(args.preschool_blend) > 0.0:
                ps_frac = min(0.50, max(0.0, float(args.preschool_blend)))
                ps_tok_budget = int(round(len(fresh_mac_gpu_stream) * ps_frac))
                if ps_tok_budget >= max(512, int(spec.L)):
                    ps_toks = _build_preschool_train_tokens(
                        enc_fn,
                        rng_seed=args.seed + 3_000_000 + r_num * 23_563,
                        target_tokens=ps_tok_budget,
                    )
                    if len(ps_toks) > 0:
                        blk = max(1024, int(spec.L))
                        n_blks = max(1, len(ps_toks) // blk)
                        stride_dst = max(blk, len(fresh_mac_gpu_stream) // n_blks)
                        stream_mut = np.array(fresh_mac_gpu_stream, dtype=np.uint16, copy=True)
                        for bi in range(n_blks):
                            s_src = bi * blk
                            e_src = min(len(ps_toks), s_src + blk)
                            s_dst = min(max(0, len(stream_mut) - (e_src - s_src)), bi * stride_dst)
                            stream_mut[s_dst : s_dst + (e_src - s_src)] = ps_toks[s_src:e_src]
                        fresh_mac_gpu_stream = stream_mut

            burst_res = mac_worker.execute_direct_burst(
                direct_weights_p,
                burst_index=r_num,
                steps=int(args.H),
                batch_size=int(spec.batch),
                horizon_steps=max(total_steps_per_worker, mac_worker.local_step + int(args.H) * max(1, args.rounds - r_num)),
                warmup_steps=int(spec.warmup_steps),
                shard_stream_override=fresh_mac_gpu_stream,
            )
            ev = eval_on_sel2metal(
                model="bpe",
                spec=spec,
                params=None,
                params_npz=direct_weights_p,
                Xte=Xte,
                Yte=Yte,
                vocab_size=corp.vocab_size,
                clen=clen,
                sel2metal_backend=args.mac_backend,
            )
            cur_round = r_num + 1
            cur_tokens_seen += int(burst_res["tokens"])
            ood_every = max(1, int(args.ood_eval_every))
            prev_rounds = progress.get("rounds") or []
            need_ood = (cur_round % ood_every == 0) or (cur_round == args.rounds) or not prev_rounds
            if need_ood:
                try:
                    math_ev, subj_ev, preschool_ev = _run_isolated_ood_subprocess(
                        ckpt_npz=direct_weights_p,
                        rung_name=args.rung,
                        shards_dir=shards_dir,
                        thesaurus_vocab_limit=args.thesaurus_vocab_limit,
                    )
                except Exception as ood_exc:
                    print(f"[direct-metal] Warning: isolated OOD eval skipped ({ood_exc}); carrying prior OOD metrics.", flush=True)
                    last_r = prev_rounds[-1] if prev_rounds else {}
                    math_ev = {"accuracy": float(last_r.get("ood_math_accuracy", 0.0))}
                    subj_ev = {
                        "accuracy": float(last_r.get("ood_subjects_accuracy", 0.0)),
                        "by_subject": dict(last_r.get("ood_by_subject", {})),
                    }
                    preschool_ev = {
                        "accuracy": float(last_r.get("preschool_test_accuracy", 0.0)),
                        "by_suite": dict(last_r.get("preschool_by_suite", {})),
                    }
            else:
                last_r = prev_rounds[-1]
                math_ev = {"accuracy": float(last_r.get("ood_math_accuracy", 0.0))}
                subj_ev = {
                    "accuracy": float(last_r.get("ood_subjects_accuracy", 0.0)),
                    "by_subject": dict(last_r.get("ood_by_subject", {})),
                }
                preschool_ev = {
                    "accuracy": float(last_r.get("preschool_test_accuracy", 0.0)),
                    "by_suite": dict(last_r.get("preschool_by_suite", {})),
                }
            round_wall_s = time.perf_counter() - t_round0
            chars_seen = int(round(cur_tokens_seen * corp.chars_per_token))
            rec = {
                "round": cur_round,
                "sync_mode": "direct",
                "steps": int(args.H),
                "tokens_seen": cur_tokens_seen,
                "chars_seen": chars_seen,
                "full_nats_per_char": ev["loss"],
                "strided_tail_nats_per_char": ev["tail_loss"],
                "tok_tail_nats_per_tok": ev["tok_tail_loss"],
                "ood_math_accuracy": math_ev["accuracy"],
                "ood_subjects_accuracy": subj_ev["accuracy"],
                "ood_by_subject": subj_ev["by_subject"],
                "preschool_test_accuracy": preschool_ev["accuracy"],
                "preschool_by_suite": preschool_ev["by_suite"],
                "kindera_online_diloco": {"merged": False, "updates": 0, "edited_tensors": [], "norm": 0.0},
                "cos_metal_vs_cuda": 0.0,
                "cos_metal_vs_cpu_math": 0.0,
                "pairwise_cosines": {},
                "delta_norm_metal": round(float(burst_res["delta_norm"]), 6),
                "delta_norm_cuda": 0.0,
                "delta_norm_cpu_math": 0.0,
                "averaged_delta_norm": round(float(burst_res["delta_norm"]), 6),
                "outer_vel_norm": round(float(burst_res["delta_norm"]), 6),
                "mac_train_s": round(float(burst_res["gpu_train_s"]), 2),
                "cuda_train_s": 0.0,
                "cpu_math_train_s": 0.0,
                "mac_to_colab_upload_s": 0.0,
                "colab_to_mac_download_s": 0.0,
                "hub_outer_sel_s": 0.0,
                "direct_save_s": round(float(burst_res["save_s"]), 2),
                "round_wall_s": round(round_wall_s, 2),
                "wire_bytes_round": 0,
                "cumulative_wall_min": round((time.perf_counter() - t_run0) / 60.0, 2),
                "theta_f64_sha256": burst_res["weights_f32_sha256"],
            }
            progress["rounds"].append(rec)
            _atomic_write_json(progress_path, progress)
            hub_status_p = hub_dir / "hub_status.json"
            if hub_status_p.is_file():
                try:
                    hs = json.loads(hub_status_p.read_text(encoding="utf-8"))
                    hs["round"] = cur_round
                    hs["total_tokens_seen"] = cur_tokens_seen
                    hs["sync_mode"] = "direct"
                    _atomic_write_json(hub_status_p, hs)
                except Exception:
                    pass
            print(
                f"[Direct Metal L={spec.L} Burst {cur_round}/{args.rounds} DONE in {round_wall_s:.1f}s] "
                f"+{chars_seen:,} chars | full={ev['loss']:.5f} | tail={ev['tail_loss']:.5f} nats/char | "
                f"MacGPU={burst_res['gpu_train_s']:.1f}s, Save={burst_res['save_s']:.1f}s, HubTax=0.0s!",
                flush=True,
            )
            continue

        rdir = hub.round_dir(r_num)
        if not (rdir / "round_spec.json").is_file():
            hub.publish_round()

        w_banner = (
            f"Mac GPU ({args.mac_backend}, H={args.H}, +{args.gpu_subject_blend:.0%} 7-subj, +{args.plays_blend:.0%} modern-plays) || "
            f"Mac CPU (float64 7-subject schoolhouse, H={args.cpu_math_H})"
            if (args.mac_studio_only and cpu_math_worker is not None)
            else (
                f"Mac GPU ({args.mac_backend}, H={args.H}, +{args.gpu_subject_blend:.0%} 7-subj, +{args.plays_blend:.0%} modern-plays) || "
                f"Colab GPU ({args.cuda_backend}, H={args.H}) || "
                f"Mac CPU (float64 7-subject schoolhouse, H={args.cpu_math_H})"
                if cpu_math_worker is not None
                else f"Mac ({args.mac_backend}, Shard 0) || Colab ({args.cuda_backend}, Shard 1), H={args.H}"
            )
        )
        print(
            f"\n=== [DiLoCo Tri-Backend L={spec.L} | Round {r_num + 1}/{args.rounds}] {w_banner} ===",
            flush=True,
        )
        t_round0 = time.perf_counter()

        # Synthesize fresh on-the-fly procedural multi-subject tokens in RAM for this round (zero corpora!)
        import random as _py_random
        drop_rng = _py_random.Random(args.seed + 5_000_000 + r_num * 31_337)
        bpe_drop_p = max(0.0, min(0.25, float(args.bpe_dropout)))
        enc_fn = lambda s: corp.encode(s, fallback=" ", bpe_dropout=bpe_drop_p, rng=drop_rng)
        fresh_math_stream = (
            synthesize_schoolhouse_token_stream(
                enc_fn,
                seed=args.seed + 1_000_000 + r_num * 9_973,
                subjects=active_subjects,
                min_tokens=max(131_072, spec.L * max(args.cpu_math_batch, 4) * max(args.cpu_math_H, 8) + 4096),
                exclude_heldout=True,
            )
            if cpu_math_worker is not None
            else None
        )
        total_gpu_toks = max(262_144, int(args.H) * int(spec.batch) * int(spec.L) + 16_384)
        fresh_mac_gpu_stream = (
            synthesize_blended_story_and_subjects_stream(
                train_mm[story_shards[0].start_token : story_shards[0].end_token],
                enc_fn,
                seed=args.seed + 2_000_000 + r_num * 17_389,
                total_tokens=total_gpu_toks,
                subject_fraction=float(args.gpu_subject_blend),
                plays_fraction=float(args.plays_blend),
                block_tokens=max(2048, int(spec.L) * 2),
                subjects=active_subjects,
            )
            if (float(args.gpu_subject_blend) > 0.0 or float(args.plays_blend) > 0.0 or float(args.preschool_blend) > 0.0)
            else None
        )
        if fresh_mac_gpu_stream is not None and float(args.preschool_blend) > 0.0:
            ps_frac = min(0.50, max(0.0, float(args.preschool_blend)))
            ps_tok_budget = int(round(len(fresh_mac_gpu_stream) * ps_frac))
            if ps_tok_budget >= max(512, int(spec.L)):
                ps_toks = _build_preschool_train_tokens(
                    enc_fn,
                    rng_seed=args.seed + 3_000_000 + r_num * 23_563,
                    target_tokens=ps_tok_budget,
                )
                if len(ps_toks) > 0:
                    blk = max(1024, int(spec.L))
                    n_blks = max(1, len(ps_toks) // blk)
                    stride_dst = max(blk, len(fresh_mac_gpu_stream) // n_blks)
                    stream_mut = np.array(fresh_mac_gpu_stream, dtype=np.uint16, copy=True)
                    for bi in range(n_blks):
                        s_src = bi * blk
                        e_src = min(len(ps_toks), s_src + blk)
                        s_dst = min(max(0, len(stream_mut) - (e_src - s_src)), bi * stride_dst)
                        stream_mut[s_dst : s_dst + (e_src - s_src)] = ps_toks[s_src:e_src]
                    fresh_mac_gpu_stream = stream_mut

        # Offload 14+ GiB float64 Hub theta & vel from Python RAM while Metal GPU subprocess executes!
        if hub.param_count > 250_000_000:
            hub.offload_ram()

        # Run Mac Metal GPU, Colab CUDA GPU, and Mac Accelerate CPU Schoolhouse Specialist SIMULTANEOUSLY
        # (reusing any already-completed valid worker manifest in `inbox/` on resume!)
        cached_mac = _existing_valid_manifest(rdir, "worker_00")
        cached_cuda = None if args.mac_studio_only else _existing_valid_manifest(rdir, "worker_01")
        cached_cpu = _existing_valid_manifest(rdir, cpu_worker_id) if cpu_math_worker is not None else None

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            fut_mac = (
                pool.submit(mac_worker.execute_round, rdir, shard_stream_override=fresh_mac_gpu_stream)
                if cached_mac is None
                else None
            )
            fut_cuda = (
                pool.submit(
                    execute_remote_colab_worker_round,
                    args.session,
                    local_round_dir=rdir,
                    rung_name=args.rung,
                    wire_dtype=args.wire_dtype,
                    cuda_backend=args.cuda_backend,
                    worker_seed=args.seed + 10_007,
                    shards_dir=shards_dir,
                    shard1_slice=story_shards[1],
                )
                if (cached_cuda is None and colab_ready)
                else None
            )
            fut_cpu = (
                pool.submit(
                    cpu_math_worker.execute_round,
                    rdir,
                    shard_stream_override=fresh_math_stream,
                )
                if (cpu_math_worker is not None and cached_cpu is None)
                else None
            )
            wm_mac: WorkerManifest = cached_mac if cached_mac is not None else fut_mac.result()  # type: ignore[union-attr]
            wm_cpu: WorkerManifest | None = (
                cached_cpu
                if cached_cpu is not None
                else (fut_cpu.result() if fut_cpu is not None else None)
            )
            wm_cuda: dict[str, Any] | None = None
            if cached_cuda is not None:
                wm_cuda = cached_cuda.to_dict()
            elif fut_cuda is not None:
                try:
                    wm_cuda = fut_cuda.result(timeout=float(args.cuda_round_timeout))
                except Exception as cuda_exc:
                    print(f"[diloco-quorum] Colab worker_01 missed round {r_num} ({cuda_exc}); closing on Mac GPU+CPU quorum!", flush=True)

        # Merge any live online Kindera learning / CT brush deltas (`hub/online_inbox/`) via norm-bounded DiLoCo mix
        # (`85%` broad corpus/preschool/menagerie Worker 0 + `15%` online Kindera deltas) so online learning persists without catastrophic forgetting!
        online_merged_info: dict[str, Any] = {"merged": False, "updates": 0, "edited_tensors": [], "norm": 0.0}
        online_inbox = hub_dir / "online_inbox"
        online_manifest_p = online_inbox / "kindera_manifest.json"
        online_delta_p = online_inbox / "kindera_sparse_delta.npz"
        w0_manifest_p = rdir / "inbox" / "manifest_worker_00.json"
        if online_manifest_p.is_file() and online_delta_p.is_file() and w0_manifest_p.is_file():
            try:
                om = json.loads(online_manifest_p.read_text(encoding="utf-8"))
                wm0_raw = json.loads(w0_manifest_p.read_text(encoding="utf-8"))
                w0_delta_p = rdir / "inbox" / str(wm0_raw["delta_file"])
                if w0_delta_p.is_file():
                    from bigbabytalk.diloco import (
                        _IncrementalTensorsSha256,
                        _StreamingNpzWriter,
                        resolve_wire_dtype as _res_wdt,
                    )
                    _, w0_dt = _res_wdt(str(wm0_raw["wire_dtype"]))
                    with np.load(online_delta_p, allow_pickle=False) as zo:
                        sparse_k = {k[3:]: np.asarray(zo[k], dtype=np.float32) for k in zo.files if k.startswith("d::")}
                    if sparse_k:
                        # Pass 1: compute ||delta_worker_00||_2 streaming one tensor at a time from disk (`<=51 MB` RAM)
                        w0_sq = 0.0
                        with np.load(w0_delta_p, allow_pickle=False) as zw0:
                            for k_s in sorted(shapes):
                                af = np.asarray(zw0[f"d::{k_s}"], dtype=w0_dt).astype(np.float32, copy=False).ravel()
                                w0_sq += float(np.dot(af, af))
                                del af
                        k_sq = sum(float(np.dot(v.ravel(), v.ravel())) for v in sparse_k.values())
                        w0_norm = max(1e-6, math.sqrt(max(0.0, w0_sq)))
                        k_norm = math.sqrt(max(0.0, k_sq))
                        if k_norm > 1e-8 and float(args.online_alpha) > 0.0:
                            alpha_online = min(0.35, max(0.0, float(args.online_alpha)))
                            norm_cap_mult = 0.30 if alpha_online <= 0.06 else 0.65
                            cap_scale = min(1.0, (norm_cap_mult * w0_norm) / k_norm)
                            d_hasher = _IncrementalTensorsSha256(str(wm0_raw["wire_dtype"]))
                            with np.load(w0_delta_p, allow_pickle=False) as zw0, _StreamingNpzWriter(
                                w0_delta_p, compressed=False
                            ) as w_out:
                                for k_s in sorted(shapes):
                                    sh_s = shapes[k_s]
                                    arr0 = np.asarray(zw0[f"d::{k_s}"], dtype=w0_dt).reshape(sh_s)
                                    if k_s in sparse_k:
                                        blended = (1.0 - alpha_online) * arr0.astype(np.float32) + (
                                            alpha_online * cap_scale
                                        ) * sparse_k[k_s].reshape(sh_s)
                                        arr0 = np.ascontiguousarray(blended.astype(w0_dt))
                                    else:
                                        arr0 = np.ascontiguousarray(arr0)
                                    d_hasher.update(k_s, arr0)
                                    w_out.write(f"d::{k_s}", arr0)
                                    del arr0
                                new_bytes = w_out.commit()
                            wm0_raw["delta_file_sha256"] = compute_file_sha256(w0_delta_p)
                            wm0_raw["delta_tensors_sha256"] = d_hasher.hexdigest()
                            wm0_raw["bytes_uploaded"] = int(new_bytes)
                            _atomic_write_json(w0_manifest_p, wm0_raw)
                            online_merged_info = {
                                "merged": True,
                                "updates": int(om.get("update_count", 0)),
                                "edited_tensors": list(om.get("edited_tensors", [])),
                                "norm": round(k_norm, 6),
                                "alpha": round(alpha_online, 4),
                            }
                            print(
                                f"[diloco-online] Merged Kindera online deltas ({online_merged_info['updates']} updates across {online_merged_info['edited_tensors']}, norm={k_norm:.5f}) on disk at {alpha_online:.0%} norm-bounded DiLoCo share!",
                                flush=True,
                            )
                        del sparse_k
                        gc.collect()
                online_manifest_p.unlink(missing_ok=True)
                online_delta_p.unlink(missing_ok=True)
            except Exception as onl_exc:
                print(f"[diloco-online] Skipped online delta merge: {onl_exc}", flush=True)

        # Outer Nesterov step on Hub (`src/models/diloco.sel` on `--backend cpu` in IEEE-754 float64)
        min_quorum = 2 if cpu_math_worker is not None else 1
        keep_deltas = hub.param_count < 150_000_000
        entry = hub.close_round(quorum=min_quorum, preserve_deltas_for_replay=keep_deltas)
        hub.offload_ram()
        next_shared_npz = hub.round_dir(hub.round) / "shared_weights.npz"
        ev = eval_on_sel2metal(
            model="bpe",
            spec=spec,
            params=None,
            params_npz=next_shared_npz if next_shared_npz.is_file() else hub.checkpoint_path,
            Xte=Xte,
            Yte=Yte,
            vocab_size=corp.vocab_size,
            clen=clen,
            sel2metal_backend=args.mac_backend,
        )
        ood_every = max(1, int(args.ood_eval_every))
        prev_rounds = progress.get("rounds") or []
        need_ood = (hub.round % ood_every == 0) or (hub.round == args.rounds) or not prev_rounds
        if hub.param_count >= 250_000_000:
            # Zero-leak path for >=250M models: parent Python NEVER loads 7 GB weights or runs NumPy forward_batch!
            if need_ood:
                math_ev, subj_ev, preschool_ev = _run_isolated_ood_subprocess(
                    ckpt_npz=next_shared_npz if next_shared_npz.is_file() else hub.checkpoint_path,
                    rung_name=args.rung,
                    shards_dir=shards_dir,
                    thesaurus_vocab_limit=args.thesaurus_vocab_limit,
                )
            else:
                last_r = prev_rounds[-1]
                math_ev = {"accuracy": float(last_r.get("ood_math_accuracy", 0.0))}
                subj_ev = {
                    "accuracy": float(last_r.get("ood_subjects_accuracy", 0.0)),
                    "by_subject": dict(last_r.get("ood_by_subject", {})),
                }
                preschool_ev = {
                    "accuracy": float(last_r.get("preschool_test_accuracy", 0.0)),
                    "by_suite": dict(last_r.get("preschool_by_suite", {})),
                }
            gc.collect()
        elif not args.no_hot_mirror or need_ood:
            eval_theta_f32 = _load_eval_theta_f32_from_hub()
            if not args.no_hot_mirror:
                hot_mirror_big_lily_checkpoint(eval_theta_f32)
            if need_ood:
                math_ev, subj_ev, preschool_ev = _eval_fast_ood_and_preschool(eval_theta_f32)
            else:
                last_r = prev_rounds[-1]
                math_ev = {"accuracy": float(last_r.get("ood_math_accuracy", 0.0))}
                subj_ev = {
                    "accuracy": float(last_r.get("ood_subjects_accuracy", 0.0)),
                    "by_subject": dict(last_r.get("ood_by_subject", {})),
                }
                preschool_ev = {
                    "accuracy": float(last_r.get("preschool_test_accuracy", 0.0)),
                    "by_suite": dict(last_r.get("preschool_by_suite", {})),
                }
            del eval_theta_f32
            gc.collect()
        else:
            last_r = prev_rounds[-1]
            math_ev = {"accuracy": float(last_r.get("ood_math_accuracy", 0.0))}
            subj_ev = {
                "accuracy": float(last_r.get("ood_subjects_accuracy", 0.0)),
                "by_subject": dict(last_r.get("ood_by_subject", {})),
            }
            preschool_ev = {
                "accuracy": float(last_r.get("preschool_test_accuracy", 0.0)),
                "by_suite": dict(last_r.get("preschool_by_suite", {})),
            }
        round_wall_s = time.perf_counter() - t_round0
        cos_mc = 0.0 if args.mac_studio_only else entry["pairwise_delta_cosines"].get("worker_00_vs_worker_01", 0.0)
        cos_mm = entry["pairwise_delta_cosines"].get(f"worker_00_vs_{cpu_worker_id}", 0.0)
        chars_seen = int(round(hub.total_tokens_seen * corp.chars_per_token))

        rec = {
            "round": hub.round,
            "tokens_seen": hub.total_tokens_seen,
            "chars_seen": chars_seen,
            "full_nats_per_char": ev["loss"],
            "strided_tail_nats_per_char": ev["tail_loss"],
            "tok_tail_nats_per_tok": ev["tok_tail_loss"],
            "ood_math_accuracy": math_ev["accuracy"],
            "ood_subjects_accuracy": subj_ev["accuracy"],
            "ood_by_subject": subj_ev["by_subject"],
            "preschool_test_accuracy": preschool_ev["accuracy"],
            "preschool_by_suite": preschool_ev["by_suite"],
            "kindera_online_diloco": online_merged_info,
            "cos_metal_vs_cuda": cos_mc,
            "cos_metal_vs_cpu_math": cos_mm,
            "pairwise_cosines": entry["pairwise_delta_cosines"],
            "delta_norm_metal": entry["worker_delta_l2_norms"].get("worker_00", 0.0),
            "delta_norm_cuda": 0.0 if args.mac_studio_only else entry["worker_delta_l2_norms"].get("worker_01", 0.0),
            "delta_norm_cpu_math": entry["worker_delta_l2_norms"].get(cpu_worker_id, 0.0),
            "averaged_delta_norm": entry["averaged_delta_l2_norm"],
            "outer_vel_norm": entry["outer_vel_l2_norm"],
            "mac_train_s": round(wm_mac.train_s, 2),
            "cuda_train_s": round(float(wm_cuda["train_s"]), 2) if wm_cuda is not None else 0.0,
            "cpu_math_train_s": round(wm_cpu.train_s, 2) if wm_cpu is not None else 0.0,
            "mac_to_colab_upload_s": round(float(wm_cuda["download_s"]), 2) if wm_cuda is not None else 0.0,
            "colab_to_mac_download_s": round(float(wm_cuda["upload_s"]), 2) if wm_cuda is not None else 0.0,
            "hub_outer_sel_s": round(entry["timing"]["hub_step_s"], 3),
            "round_wall_s": round(round_wall_s, 2),
            "wire_bytes_round": int(wm_cuda["bytes_downloaded"] + wm_cuda["bytes_uploaded"]) if wm_cuda is not None else 0,
            "cumulative_wall_min": round((time.perf_counter() - t_run0) / 60.0, 2),
            "theta_f64_sha256": entry["theta_next_f64_sha256"],
        }
        progress["rounds"].append(rec)
        _atomic_write_json(progress_path, progress)
        cur_round = hub.round
        cur_tokens_seen = hub.total_tokens_seen

        cpu_str = f", CPU-Math={wm_cpu.train_s:.1f}s" if wm_cpu is not None else ""
        cuda_str = (
            f"CUDA={float(wm_cuda['train_s']):.1f}s, up={float(wm_cuda['download_s']):.1f}s, down={float(wm_cuda['upload_s']):.1f}s"
            if wm_cuda is not None
            else "CUDA=quorum-skipped"
        )
        print(
            f"[DiLoCo L={spec.L} Round {hub.round}/{args.rounds} DONE in {round_wall_s:.1f}s] "
            f"+{chars_seen:,} chars | tail={ev['tail_loss']:.5f} nats/char | "
            f"OOD_subj={float(subj_ev['accuracy'])*100:.1f}% (math={math_ev['accuracy']*100:.1f}%) | "
            f"preschool_test={float(preschool_ev['accuracy'])*100:.1f}% | "
            f"cos(M,C)={cos_mc:.4f} cos(M,Subj)={cos_mm:.4f} | MacGPU={wm_mac.train_s:.1f}s{cpu_str}, {cuda_str} "
            f"({rec['wire_bytes_round']/1e6:.1f} MB wire) | hot-mirrored to chat_big_kid.py!",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
