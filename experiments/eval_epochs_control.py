#!/usr/bin/env python3
"""Phase 2 `results/epochs/` control evaluation:
  1. Verbatim-span provenance statistics (`max LCS`, `% passages with LCS >= 48c`,
     `% characters in >= 48c spans`, `novel 16-gram %`, `novel 32-gram %`) on the
     400 untouched held-out `test` TinyStories stories themselves (both full-length
     and continuation-length-matched slices skipping the opening prompt prefix).
  2. Exact same statistics across all 50 blind prompts in `prompts/blind_50.txt`,
     both greedy (`T = 0.0`) and sampled (`T = 0.72, top_p = 0.90, rep = 1.12`,
     3 seeds `0, 1, 2`), for:
       - `checkpoints/chat_r2_08` (`45.2x` passes on `22.5 MB` `valid`, `21.49M` c)
       - `checkpoints/chat_r2_08_train` (`2.41x` passes on `400 MB` `train`, `392.0M` c)
     scored against each checkpoint's seen `train` split AND an unseen split to
     separate corpus-template boilerplate from training-split memorization.

Includes a single-pass C++20 `uint32_t` rolling-hash + exact `memcmp`-verified
batch matcher (with pure-Python `trace_text_provenance` fallback) verified
bit-for-bit against `bigbabytalk.provenance.trace_text_provenance`.
"""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk.bpe import BPETokenizer  # noqa: E402
from bigbabytalk.chat import (  # noqa: E402
    ALiBiSwiGLUDecoder,
    CHAT_END_TAG,
    generate_reply,
    load_chat_bundle,
)
from bigbabytalk.provenance import (  # noqa: E402
    flatten_training_whitespace,
    trace_text_provenance,
)

_CPP_BATCH_MATCHER = r"""
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

namespace {

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x ? x : 1ULL;
}

struct SubEntry {
    uint64_t hash = 0;      // 0 = empty slot
    int32_t q_off = -1;     // witness offset into flat query_u32
    int32_t head = -1;      // linked list of all query positions sharing this exact L-gram
    uint8_t seen = 0;
};

struct TableL {
    int L = 16;
    uint64_t base = 0x9e3779b97f4a7c15ULL;
    uint64_t base_pow_L = 1;
    uint64_t mask = 0;
    std::vector<SubEntry> slots;
    std::vector<int32_t> next_pos;   // size = total_q_len

    void init(int len, const uint32_t* q_u32, int n_q, const int32_t* q_starts, const int32_t* q_lens, int total_q) {
        L = len;
        base_pow_L = 1;
        for (int i = 0; i < L; ++i) base_pow_L *= base;

        size_t cap = 1024;
        while (cap < static_cast<size_t>(total_q) * 3 + 1024) cap <<= 1;
        slots.assign(cap, SubEntry{});
        mask = cap - 1;
        next_pos.assign(total_q, -1);

        for (int q = 0; q < n_q; ++q) {
            int st = q_starts[q];
            int ln = q_lens[q];
            if (ln < L) continue;
            uint64_t h = 0;
            for (int k = 0; k < L; ++k) h = h * base + mix64(q_u32[st + k]);
            for (int i = 0; i <= ln - L; ++i) {
                if (i > 0) {
                    uint64_t out_v = mix64(q_u32[st + i - 1]) * base_pow_L;
                    h = h * base - out_v + mix64(q_u32[st + i + L - 1]);
                }
                uint64_t key = h ? h : 1ULL;
                size_t idx = key & mask;
                int gpos = st + i;
                while (true) {
                    SubEntry& e = slots[idx];
                    if (e.hash == 0) {
                        e.hash = key;
                        e.q_off = gpos;
                        e.head = gpos;
                        e.seen = 0;
                        break;
                    }
                    if (e.hash == key && std::memcmp(q_u32 + e.q_off, q_u32 + gpos, sizeof(uint32_t) * L) == 0) {
                        next_pos[gpos] = e.head;
                        e.head = gpos;
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }
    }

    inline SubEntry* find_exact(uint64_t h, const uint32_t* c_ptr, const uint32_t* q_u32) {
        uint64_t key = h ? h : 1ULL;
        size_t idx = key & mask;
        while (true) {
            SubEntry& e = slots[idx];
            if (e.hash == 0) return nullptr;
            if (e.hash == key && std::memcmp(q_u32 + e.q_off, c_ptr, sizeof(uint32_t) * L) == 0) {
                return &e;
            }
            idx = (idx + 1) & mask;
        }
    }
};

} // namespace

extern "C" void batch_provenance_scan(
    const uint32_t* corpus,
    int64_t cn,
    const uint32_t* q_u32,
    int32_t total_q,
    int32_t n_q,
    const int32_t* q_starts,
    const int32_t* q_lens,
    uint8_t* hit16,
    uint8_t* hit20,
    uint8_t* hit32,
    uint8_t* hit48,
    int32_t* max_len_ge16
) {
    std::memset(hit16, 0, total_q);
    std::memset(hit20, 0, total_q);
    std::memset(hit32, 0, total_q);
    std::memset(hit48, 0, total_q);
    std::memset(max_len_ge16, 0, sizeof(int32_t) * total_q);
    if (cn < 16 || total_q == 0) return;

    // Map every global position back to its query end offset for fast extension
    std::vector<int32_t> q_end_for_pos(total_q, 0);
    for (int q = 0; q < n_q; ++q) {
        int st = q_starts[q];
        int en = st + q_lens[q];
        for (int p = st; p < en; ++p) q_end_for_pos[p] = en;
    }

    TableL t16, t20, t32, t48;
    t16.init(16, q_u32, n_q, q_starts, q_lens, total_q);
    t20.init(20, q_u32, n_q, q_starts, q_lens, total_q);
    t32.init(32, q_u32, n_q, q_starts, q_lens, total_q);
    t48.init(48, q_u32, n_q, q_starts, q_lens, total_q);

    const uint64_t B = t16.base;
    uint64_t h16 = 0, h20 = 0, h32 = 0, h48 = 0;
    for (int k = 0; k < 16 && k < cn; ++k) h16 = h16 * B + mix64(corpus[k]);
    for (int k = 0; k < 20 && k < cn; ++k) h20 = h20 * B + mix64(corpus[k]);
    for (int k = 0; k < 32 && k < cn; ++k) h32 = h32 * B + mix64(corpus[k]);
    for (int k = 0; k < 48 && k < cn; ++k) h48 = h48 * B + mix64(corpus[k]);

    for (int64_t pos = 0; pos <= cn - 16; ++pos) {
        if (pos > 0) {
            uint64_t out0 = mix64(corpus[pos - 1]);
            h16 = h16 * B - out0 * t16.base_pow_L + mix64(corpus[pos + 15]);
            if (pos <= cn - 20) h20 = h20 * B - out0 * t20.base_pow_L + mix64(corpus[pos + 19]);
            if (pos <= cn - 32) h32 = h32 * B - out0 * t32.base_pow_L + mix64(corpus[pos + 31]);
            if (pos <= cn - 48) h48 = h48 * B - out0 * t48.base_pow_L + mix64(corpus[pos + 47]);
        }

        if (SubEntry* e16 = t16.find_exact(h16, corpus + pos, q_u32)) {
            e16->seen = 1;
            // Extend matches in [16..31] when max_len_ge16 < 32 so LCS in 16..31 is exact too
            for (int32_t gp = e16->head; gp != -1; gp = t16.next_pos[gp]) {
                int32_t cur_best = max_len_ge16[gp];
                if (cur_best >= 32) continue;
                int32_t q_rem = std::min<int32_t>(32, q_end_for_pos[gp] - gp);
                int64_t c_rem = cn - pos;
                int32_t lim = static_cast<int32_t>(std::min<int64_t>(q_rem, c_rem));
                if (lim <= cur_best) continue;
                if (cur_best >= 16 && corpus[pos + cur_best] != q_u32[gp + cur_best]) continue;
                int32_t ext = 16;
                while (ext < lim && corpus[pos + ext] == q_u32[gp + ext]) ++ext;
                if (ext > cur_best) max_len_ge16[gp] = ext;
            }
        }
        if (pos <= cn - 20) {
            if (SubEntry* e20 = t20.find_exact(h20, corpus + pos, q_u32)) e20->seen = 1;
        }
        if (pos <= cn - 32) {
            if (SubEntry* e32 = t32.find_exact(h32, corpus + pos, q_u32)) {
                e32->seen = 1;
                for (int32_t gp = e32->head; gp != -1; gp = t32.next_pos[gp]) {
                    int32_t cur_best = max_len_ge16[gp];
                    int32_t q_rem = q_end_for_pos[gp] - gp;
                    int64_t c_rem = cn - pos;
                    int32_t lim = static_cast<int32_t>(std::min<int64_t>(q_rem, c_rem));
                    if (lim <= cur_best) continue;
                    if (cur_best >= 32 && corpus[pos + cur_best] != q_u32[gp + cur_best]) continue;
                    int32_t ext = 32;
                    while (ext < lim && corpus[pos + ext] == q_u32[gp + ext]) ++ext;
                    if (ext > cur_best) max_len_ge16[gp] = ext;
                }
            }
        }
        if (pos <= cn - 48) {
            if (SubEntry* e48 = t48.find_exact(h48, corpus + pos, q_u32)) e48->seen = 1;
        }
    }

    for (const SubEntry& e : t16.slots) {
        if (e.hash && e.seen) {
            for (int32_t gp = e.head; gp != -1; gp = t16.next_pos[gp]) hit16[gp] = 1;
        }
    }
    for (const SubEntry& e : t20.slots) {
        if (e.hash && e.seen) {
            for (int32_t gp = e.head; gp != -1; gp = t20.next_pos[gp]) hit20[gp] = 1;
        }
    }
    for (const SubEntry& e : t32.slots) {
        if (e.hash && e.seen) {
            for (int32_t gp = e.head; gp != -1; gp = t32.next_pos[gp]) hit32[gp] = 1;
        }
    }
    for (const SubEntry& e : t48.slots) {
        if (e.hash && e.seen) {
            for (int32_t gp = e.head; gp != -1; gp = t48.next_pos[gp]) hit48[gp] = 1;
        }
    }
}
"""


def _compile_batch_lib(cache_dir: Path) -> ctypes.CDLL:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpp_p = cache_dir / "batch_prov.cpp"
    so_p = cache_dir / "batch_prov.so"
    if (not so_p.exists()) or (not cpp_p.exists()) or cpp_p.read_text(encoding="utf-8") != _CPP_BATCH_MATCHER:
        cpp_p.write_text(_CPP_BATCH_MATCHER, encoding="utf-8")
        subprocess.run(
            ["clang++", "-O3", "-std=c++20", "-shared", "-fPIC", str(cpp_p), "-o", str(so_p)],
            check=True,
        )
    lib = ctypes.CDLL(str(so_p))
    lib.batch_provenance_scan.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.batch_provenance_scan.restype = None
    return lib


def batch_score_provenance(
    texts: list[str],
    corpus: str,
    lib: ctypes.CDLL,
    *,
    verify_sample: int = 10,
) -> list[dict[str, float | int]]:
    """Compute exact `{chars, lcs_length, ge48_chars, ge48_frac, novel_16_ratio, novel_32_ratio}`
    for every string in `texts` against `corpus`, cross-checking `verify_sample` items
    bit-for-bit against `bigbabytalk.provenance.trace_text_provenance`.
    """
    c_u32 = np.ascontiguousarray(np.frombuffer(corpus.encode("utf-32-le"), dtype=np.uint32))
    q_parts = [np.frombuffer(t.encode("utf-32-le"), dtype=np.uint32) for t in texts]
    q_lens = np.array([len(a) for a in q_parts], dtype=np.int32)
    q_starts = np.zeros((len(texts),), dtype=np.int32)
    if len(texts) > 1:
        q_starts[1:] = np.cumsum(q_lens[:-1], dtype=np.int32)
    q_u32 = (
        np.ascontiguousarray(np.concatenate(q_parts))
        if any(len(a) > 0 for a in q_parts)
        else np.zeros((1,), dtype=np.uint32)
    )
    total_q = int(np.sum(q_lens))

    hit16 = np.zeros((max(1, total_q),), dtype=np.uint8)
    hit20 = np.zeros((max(1, total_q),), dtype=np.uint8)
    hit32 = np.zeros((max(1, total_q),), dtype=np.uint8)
    hit48 = np.zeros((max(1, total_q),), dtype=np.uint8)
    max_ge16 = np.zeros((max(1, total_q),), dtype=np.int32)

    lib.batch_provenance_scan(
        c_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_int64(len(c_u32)),
        q_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_int32(total_q),
        ctypes.c_int32(len(texts)),
        q_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        q_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        hit16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        hit20.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        hit32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        hit48.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        max_ge16.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )

    reports: list[dict[str, float | int]] = []
    for idx_t, txt in enumerate(texts):
        n = int(q_lens[idx_t])
        st = int(q_starts[idx_t])
        if n == 0:
            reports.append({
                "chars": 0,
                "lcs_length": 0,
                "ge48_chars": 0,
                "ge48_frac": 0.0,
                "novel_16_ratio": 1.0,
                "novel_32_ratio": 1.0,
            })
            continue

        lcs = int(np.max(max_ge16[st : st + n]))
        if lcs == 0:
            # Exact fallback for short passages whose max match is < 16 chars
            ref_r = trace_text_provenance(txt, corpus, count_occurrences=False)
            b_cnt = ref_r.bucket_counts()
            reports.append({
                "chars": n,
                "lcs_length": int(ref_r.lcs_length),
                "ge48_chars": int(b_cnt["ge48"]),
                "ge48_frac": float(b_cnt["ge48"]) / float(n),
                "novel_16_ratio": float(ref_r.novel_16_ratio),
                "novel_32_ratio": float(ref_r.novel_32_ratio),
            })
            continue

        h16 = hit16[st : st + n]
        h32 = hit32[st : st + n]
        h48 = hit48[st : st + n]

        nov16 = float(np.sum(h16[: n - 15] == 0)) / float(n - 15) if n >= 16 else 1.0
        nov32 = float(np.sum(h32[: n - 31] == 0)) / float(n - 31) if n >= 32 else 1.0

        if n >= 48 and np.any(h48[: n - 47]):
            cov48 = np.zeros((n,), dtype=bool)
            for j in np.flatnonzero(h48[: n - 47]):
                cov48[int(j) : int(j) + 48] = True
            ge48_c = int(np.sum(cov48))
        else:
            ge48_c = 0

        reports.append({
            "chars": n,
            "lcs_length": lcs,
            "ge48_chars": ge48_c,
            "ge48_frac": float(ge48_c) / float(n),
            "novel_16_ratio": nov16,
            "novel_32_ratio": nov32,
        })

    # Bit-exact referee check against `bigbabytalk.provenance.trace_text_provenance`
    if verify_sample > 0 and len(texts) > 0:
        check_indices = np.linspace(0, len(texts) - 1, min(verify_sample, len(texts)), dtype=int)
        for ci in check_indices:
            i = int(ci)
            ref = trace_text_provenance(texts[i], corpus, count_occurrences=False)
            got = reports[i]
            assert got["lcs_length"] == ref.lcs_length, f"LCS mismatch on idx {i}: {got['lcs_length']} vs {ref.lcs_length}"
            assert got["ge48_chars"] == ref.bucket_counts()["ge48"], f"ge48 mismatch on idx {i}"
            assert abs(float(got["novel_16_ratio"]) - ref.novel_16_ratio) < 1e-12, f"nov16 mismatch on idx {i}"
            assert abs(float(got["novel_32_ratio"]) - ref.novel_32_ratio) < 1e-12, f"nov32 mismatch on idx {i}"

    return reports


def summarize_group(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    lcs = np.array([float(r["lcs_length"]) for r in rows], dtype=np.float64)
    ge48_any = np.array([1.0 if int(r["lcs_length"]) >= 48 else 0.0 for r in rows], dtype=np.float64)
    ge48_frac = np.array([float(r["ge48_frac"]) for r in rows], dtype=np.float64)
    nov16 = np.array([float(r["novel_16_ratio"]) for r in rows], dtype=np.float64)
    nov32 = np.array([float(r["novel_32_ratio"]) for r in rows], dtype=np.float64)
    chars = np.array([float(r["chars"]) for r in rows], dtype=np.float64)
    q25, q50, q75 = np.percentile(lcs, [25.0, 50.0, 75.0])
    return {
        "n": int(len(rows)),
        "chars_mean": float(np.mean(chars)),
        "chars_std": float(np.std(chars)),
        "lcs_mean": float(np.mean(lcs)),
        "lcs_std": float(np.std(lcs)),
        "lcs_median": float(q50),
        "lcs_iqr": [float(q25), float(q75)],
        "lcs_max": int(np.max(lcs)),
        "pct_passages_ge48": float(100.0 * np.mean(ge48_any)),
        "pct_chars_in_ge48_mean": float(100.0 * np.mean(ge48_frac)),
        "pct_chars_in_ge48_std": float(100.0 * np.std(ge48_frac)),
        "novel_16_mean_pct": float(100.0 * np.mean(nov16)),
        "novel_16_std_pct": float(100.0 * np.std(nov16)),
        "novel_32_mean_pct": float(100.0 * np.mean(nov32)),
        "novel_32_std_pct": float(100.0 * np.std(nov32)),
    }


def extract_all_test_stories(shards_dir: Path, limit: int = 400) -> list[str]:
    bpe = BPETokenizer.load(shards_dir / "bpe.json")
    mm = np.memmap(shards_dir / "test.u16.bin", dtype=np.uint16, mode="r")
    txt = bpe.decode(np.asarray(mm, dtype=np.int64).tolist())
    stories = [" ".join(s.split()) for s in txt.split("\n\n") if len(s.strip()) >= 20]
    return stories[:limit]


def make_length_matched_slices(
    stories: list[str],
    prompt_lens: list[int],
    target_cont_lens: list[int],
    seed: int = 0,
) -> list[str]:
    """Slice each held-out story starting after a prompt-matched opening offset
    (`~70` chars) to match the exact continuation length distribution of `blind_50`.
    """
    rng = np.random.default_rng(seed)
    out: list[str] = []
    for i, st in enumerate(stories):
        p_off = int(prompt_lens[i % len(prompt_lens)])
        t_len = int(target_cont_lens[int(rng.integers(0, len(target_cont_lens)))])
        if len(st) <= p_off + 32:
            out.append(st[: min(len(st), t_len)])
        else:
            rem = st[p_off:]
            out.append(rem[: min(len(rem), max(32, t_len))])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Phase 2 results/epochs/ 400-story + blind-50 control.")
    ap.add_argument("--precomputed-gen", type=Path, default=None, help="Optional JSON from generate_epochs_blind50.py")
    ap.add_argument("--dev-root", type=Path, default=Path("/Users/jamescouch/dev/bigbabytalk"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    lib = _compile_batch_lib(Path(tempfile.gettempdir()) / "bbt_batch_prov_v1")

    prompts_file = REPO_ROOT / "prompts" / "blind_50.txt"
    prompts = [
        ln.strip()
        for ln in prompts_file.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    prompt_lens = [len(p) for p in prompts]

    if args.precomputed_gen and args.precomputed_gen.exists():
        gen_data = json.loads(args.precomputed_gen.read_text(encoding="utf-8"))
        models_gen = gen_data["models"]
    else:
        models_gen = {}
        for key, cname in (("valid_45x", "chat_r2_08"), ("train400_2x", "chat_r2_08_train")):
            cdir = args.dev_root / "checkpoints" / cname
            params, bpe, meta = load_chat_bundle(cdir)
            L = int(meta.get("L", 192))
            dec = ALiBiSwiGLUDecoder(params, max_seq=max(512, L * 3), dtype=np.float32)
            stops = ("\n\n", CHAT_END_TAG, "\nUser:", "\nBaby:")
            greedy = [
                " ".join(
                    generate_reply(
                        dec, bpe, p, context_limit=L, max_new_tokens=120,
                        temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                        stop_strings=stops, seed=0,
                    ).split()
                )
                for p in prompts
            ]
            sampled = {
                str(sd): [
                    " ".join(
                        generate_reply(
                            dec, bpe, p, context_limit=L, max_new_tokens=120,
                            temperature=0.72, top_p=0.90, top_k=50, repetition_penalty=1.12,
                            stop_strings=stops, seed=sd * 10_000 + i,
                        ).split()
                    )
                    for i, p in enumerate(prompts)
                ]
                for sd in (0, 1, 2)
            }
            models_gen[key] = {
                "ckpt_dir": str(cdir),
                "step": meta["step"],
                "weights_sha256": meta["weights_sha256"],
                "shards_dir": meta["shards_dir"],
                "greedy": greedy,
                "sampled": sampled,
            }

    # Load flattened seen training corpora (`21.49M` valid train & `392.0M` 400MB train)
    sdir_valid = Path(models_gen["valid_45x"]["shards_dir"])
    sdir_tr400 = Path(models_gen["train400_2x"]["shards_dir"])

    print("[load] decoding valid (21.5M chars) & train400 (392.0M chars) corpora ...", flush=True)
    bpe_v = BPETokenizer.load(sdir_valid / "bpe.json")
    T_valid = flatten_training_whitespace(
        bpe_v.decode(np.asarray(np.memmap(sdir_valid / "train.u16.bin", dtype=np.uint16, mode="r"), dtype=np.int64).tolist())
    )
    bpe_t = BPETokenizer.load(sdir_tr400 / "bpe.json")
    T_tr400 = flatten_training_whitespace(
        bpe_t.decode(np.asarray(np.memmap(sdir_tr400 / "train.u16.bin", dtype=np.uint16, mode="r"), dtype=np.int64).tolist())
    )
    print(f"[load] T_valid={len(T_valid):,} chars | T_tr400={len(T_tr400):,} chars ({time.time()-t0:.1f}s)", flush=True)

    held_valid_full = extract_all_test_stories(sdir_valid, limit=400)
    held_tr400_full = extract_all_test_stories(sdir_tr400, limit=400)

    v_sampled_all = [s for sd in ("0", "1", "2") for s in models_gen["valid_45x"]["sampled"][sd]]
    t_sampled_all = [s for sd in ("0", "1", "2") for s in models_gen["train400_2x"]["sampled"][sd]]

    held_valid_matched = make_length_matched_slices(
        held_valid_full, prompt_lens, [len(s) for s in v_sampled_all], seed=0
    )
    held_tr400_matched = make_length_matched_slices(
        held_tr400_full, prompt_lens, [len(s) for s in t_sampled_all], seed=0
    )

    # Batch 1: Score against `T_valid` (`21.49M` chars — SEEN by `valid_45x`, UNSEEN by `train400_2x`!)
    # Note: verify exclusion of any exact overlap when using T_valid as unseen split for train400_2x
    t1 = time.time()
    q_for_valid: list[str] = (
        held_valid_full
        + held_valid_matched
        + models_gen["valid_45x"]["greedy"]
        + v_sampled_all
        + held_tr400_matched
        + models_gen["train400_2x"]["greedy"]
        + t_sampled_all
    )
    rep_on_valid = batch_score_provenance(q_for_valid, T_valid, lib, verify_sample=10)
    print(f"[scan] T_valid ({len(T_valid):,}c) across {len(q_for_valid)} passages in {time.time()-t1:.1f}s (10/10 referee exact)", flush=True)

    # Unpack T_valid scan slices
    c = 0
    def _take(arr, k):
        nonlocal c
        sl = arr[c : c + k]
        c += k
        return sl

    nv_full = len(held_valid_full)
    nv_mat = len(held_valid_matched)
    nt_mat = len(held_tr400_matched)
    rv_held_full = _take(rep_on_valid, nv_full)
    rv_held_mat = _take(rep_on_valid, nv_mat)
    rv_v45_greedy = _take(rep_on_valid, 50)
    rv_v45_sampled = _take(rep_on_valid, 150)
    rv_t2_held_unseen = _take(rep_on_valid, nt_mat)
    rv_t2_greedy_unseen = _take(rep_on_valid, 50)
    rv_t2_sampled_unseen = _take(rep_on_valid, 150)

    # Batch 2: Score against `T_tr400` (`392.0M` chars — SEEN by `train400_2x`, UNSEEN by `valid_45x`!)
    t2 = time.time()
    q_for_tr400: list[str] = (
        held_tr400_full
        + held_tr400_matched
        + models_gen["train400_2x"]["greedy"]
        + t_sampled_all
        + held_valid_matched
        + models_gen["valid_45x"]["greedy"]
        + v_sampled_all
    )
    rep_on_tr400 = batch_score_provenance(q_for_tr400, T_tr400, lib, verify_sample=6)
    print(f"[scan] T_tr400 ({len(T_tr400):,}c) across {len(q_for_tr400)} passages in {time.time()-t2:.1f}s (6/6 referee exact)", flush=True)

    c = 0
    nt_full = len(held_tr400_full)
    rt_held_full = _take(rep_on_tr400, nt_full)
    rt_held_mat = _take(rep_on_tr400, nt_mat)
    rt_t2_greedy = _take(rep_on_tr400, 50)
    rt_t2_sampled = _take(rep_on_tr400, 150)
    rt_v45_held_unseen = _take(rep_on_tr400, nv_mat)
    rt_v45_greedy_unseen = _take(rep_on_tr400, 50)
    rt_v45_sampled_unseen = _take(rep_on_tr400, 150)

    def _seed_spread(rows150: list[dict[str, float | int]]) -> dict[str, float]:
        per_seed = [summarize_group(rows150[s * 50 : (s + 1) * 50]) for s in range(3)]
        return {
            "seed_lcs_means": [p["lcs_mean"] for p in per_seed],
            "seed_lcs_mean_of_means": float(np.mean([p["lcs_mean"] for p in per_seed])),
            "seed_lcs_std_of_means": float(np.std([p["lcs_mean"] for p in per_seed])),
            "seed_pct_ge48_means": [p["pct_passages_ge48"] for p in per_seed],
            "seed_pct_ge48_std": float(np.std([p["pct_passages_ge48"] for p in per_seed])),
            "seed_nov32_means": [p["novel_32_mean_pct"] for p in per_seed],
            "seed_nov32_std": float(np.std([p["novel_32_mean_pct"] for p in per_seed])),
        }

    results = {
        "against_T_train400_392M": {
            "corpus_chars": len(T_tr400),
            "heldout_400_full": summarize_group(rt_held_full),
            "heldout_400_len_matched": summarize_group(rt_held_mat),
            "train400_2x_seen_greedy_50": summarize_group(rt_t2_greedy),
            "train400_2x_seen_sampled_150": {**summarize_group(rt_t2_sampled), **_seed_spread(rt_t2_sampled)},
            "valid_45x_unseen_greedy_50": summarize_group(rt_v45_greedy_unseen),
            "valid_45x_unseen_sampled_150": {**summarize_group(rt_v45_sampled_unseen), **_seed_spread(rt_v45_sampled_unseen)},
            "valid_heldout_400_unseen_len_matched": summarize_group(rt_v45_held_unseen),
        },
        "against_T_valid_21M": {
            "corpus_chars": len(T_valid),
            "heldout_400_full": summarize_group(rv_held_full),
            "heldout_400_len_matched": summarize_group(rv_held_mat),
            "valid_45x_seen_greedy_50": summarize_group(rv_v45_greedy),
            "valid_45x_seen_sampled_150": {**summarize_group(rv_v45_sampled), **_seed_spread(rv_v45_sampled)},
            "train400_2x_unseen_greedy_50": summarize_group(rv_t2_greedy_unseen),
            "train400_2x_unseen_sampled_150": {**summarize_group(rv_t2_sampled_unseen), **_seed_spread(rv_t2_sampled_unseen)},
            "tr400_heldout_400_unseen_len_matched": summarize_group(rv_t2_held_unseen),
        },
    }

    print("\n=== SUMMARY AGAINST T_train400 (392.0M chars) ===", flush=True)
    for k, v in results["against_T_train400_392M"].items():
        if isinstance(v, dict):
            print(
                f"  {k:38s} | n={v['n']:3d} | len={v['chars_mean']:5.0f}c | "
                f"LCS={v['lcs_mean']:5.1f}±{v['lcs_std']:4.1f} (med {v['lcs_median']:4.0f}, max {v['lcs_max']:3d}) | "
                f"pass>=48c={v['pct_passages_ge48']:5.1f}% | ch>=48c={v['pct_chars_in_ge48_mean']:4.1f}% | "
                f"nov16={v['novel_16_mean_pct']:4.1f}% | nov32={v['novel_32_mean_pct']:4.1f}%",
                flush=True,
            )

    print("\n=== SUMMARY AGAINST T_valid (21.5M chars) ===", flush=True)
    for k, v in results["against_T_valid_21M"].items():
        if isinstance(v, dict):
            print(
                f"  {k:38s} | n={v['n']:3d} | len={v['chars_mean']:5.0f}c | "
                f"LCS={v['lcs_mean']:5.1f}±{v['lcs_std']:4.1f} (med {v['lcs_median']:4.0f}, max {v['lcs_max']:3d}) | "
                f"pass>=48c={v['pct_passages_ge48']:5.1f}% | ch>=48c={v['pct_chars_in_ge48_mean']:4.1f}% | "
                f"nov16={v['novel_16_mean_pct']:4.1f}% | nov32={v['novel_32_mean_pct']:4.1f}%",
                flush=True,
            )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved receipt -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
