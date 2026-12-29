# multihead-sel-transformer

one-page multi-head selection calculus (`sel`) transformer model family, byte-level bpe sharding pipeline, `sel2metal` metal/cuda execution bridge, and independent `float64` numpy `nats/char` referee.

## state

- pure `.sel` model programs under `src/models/`:
  - `char.sel` and `bpe.sel`: stacked pre-norm multi-head causal soft-selection transformers (`embed(V, DM) >> posenc(L, DM) >> (block(DM, DK, NH, DH) ** NL) >> out(DM, V)`) scaling from `tiny` (`111k` / `168k` weights) through `A0` (`1.44M` / `2.93M`), `A2_5M` (`6.86M`), `A2_20M` (`23.01M`), `A3_40M` (`44.63M`), `A2_80M` / `A4_80M` (`84.29M`), `A4` (`162.88M`), and `DILOCO` / `BIG_LILY` / `HYPERCLONE` rungs (`bigbabytalk/rungs.py`)
  - `taught.sel`: `34,112`-weight post-norm soft-distillation student matching `babytalk`'s q5.11 verilog storyteller (`talk_lm.v`)
  - `grpo.sel` and `dream.sel`: `r2_08` (`ALiBi + RMSNorm + SwiGLU`) continual dialogue models for critic-free clipped grpo and offline dream-phase context distillation
  - `diloco.sel`: outer nesterov momentum step (`vel_next`, `lookahead`, `theta_next`) for low-communication multi-island distributed training (`bigbabytalk/diloco.py`)
- leak-filtered binary corpus shards (`uint8` character shards and `uint16` byte-level bpe shards with `bpe.json` merge tables and `Clen[V]` character-length vectors) plus frozen 297-story `babytalk` exclusion hashes (`data/babytalk_297_sha256.txt`)
- atomic `.npz` + `.json` checkpoints (`step_XXXXXXXX.{npz,json}`, `best.{npz,json}`, `latest.json`) storing `p::*` weights, `m::*` and `v::*` adamw moments, step counters, and deterministic `weights_sha256` digests (`bigbabytalk/checkpoint.py`)

## capabilities

- express multi-head scaled causal attention without hardware or mask primitives via soft selection `y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])] v[h, j]` (or `alibi[h, i, j]` distance slopes in `r2_08`)
- convert subword token cross-entropy directly into exact character-normalized `nats/char` (`loss` and strided `tail_loss` over `L2..L-1`) inside `bpe.sel` using `Clen[y[i]]`, placing `char.sel`, `bpe.sel`, and `1..4`-gram count baselines on one universal yardstick
- compile any `.sel` program in `src/models/` via `sel2metal` into standalone apple silicon metal shaders (`.metal` in `f32` or `df64`), ranked tensor ssa ir (`.ir.txt`), and native metal (`metal-f32`, `metal-df64`), nvidia cuda (`cuda-f32`, `cuda-tc`, `cuda-df64`, `cuda-f64`), or cpu execution (`bigbabytalk/metal.py`)
- train and resume across `> 2^31`-token 64-bit memory-mapped streams over `2.23 GB` TinyStories (`2.19B` characters) and human-authored dialogue tracks (`CC0` Standard Ebooks plays, `OpenAssistant/oasst2`, `SimpleWiki + Dolly-15k`)
- fit empirical scaling laws `L(N) = E_inf + A * N^(-alpha)` with moving-block bootstrap confidence intervals (`bigbabytalk/scaling.py`, `bigbabytalk/reference.py`) and audit generated text for memorization via `2.19B`-character longest common substring (`bigbabytalk/memorization.py`) and greedy lz77 provenance decomposition (`bigbabytalk/provenance.py`)

## interfaces

exposes:
- cli entrypoints `python3 -m bigbabytalk {prepare,train,verify,sample,bench,models,compile-metal,simulate-ladder,family-receipt}`
- python package modules (`bigbabytalk.rungs`, `bigbabytalk.bpe`, `bigbabytalk.corpus`, `bigbabytalk.engine`, `bigbabytalk.metal`, `bigbabytalk.reference`, `bigbabytalk.checkpoint`, `bigbabytalk.scaling`, `bigbabytalk.diloco`)

depends on:
- `sel` (`selection-calculus`), `jax[cpu]`, `numpy`, `matplotlib`, `pyyaml`, and optional native `sel2metal` compiler binary

## invariants

- every `.sel` file in `src/models/` round-trips losslessly through both `sel` and `sel2metal parse` in canonical ascii and unicode without mentioning devices, kernels, or distributed transport
- byte-level `BPETokenizer` losslessly round-trips arbitrary utf-8 text (`decode(encode(s)) == s`) and learns merges strictly on the training split
- 100% of the 297 `babytalk/corpus.txt` stories are stripped prior to TinyStories sharding, and dialogue datasets split strictly on whole-play or whole-tree boundaries
- `float64` numpy referee (`bigbabytalk/reference.py`) agrees with `sel`, `jax`, and `sel2metal` (`< 3e-7 nats/char` against `metal-f32`/`cuda-f32`, `< 2e-14` against `df64`, and `< 1e-15` against `cuda-f64`), and analytical gradients match central finite differences to `< 1e-6`
- atomic checkpoint crash-and-resume reproduces uninterrupted training bit-for-bit (`< 1e-12` in `float64`) and unlinks temporary per-chunk `.npz` staging files after every chunk
