# multihead-sel-transformer

one-page multi-head selection calculus (`sel`) transformer model family, byte-level bpe sharding pipeline, `sel2metal` metal/cuda execution bridge, and independent `float64` `nats/char` referee.

## state

- one-page `.sel` model programs under `src/models/`:
  - `char.sel` and `bpe.sel`: stacked pre-norm multi-head causal soft-selection transformers (`embed(V, DM) >> posenc(L, DM) >> (block(DM, DK, NH, DH) ** NL) >> out(DM, V)`) scaling from `tiny` (`111k` / `168k` weights) through `A0` (`1.44M` / `2.93M`), `A2_5M` (`6.86M`), `A2_20M` (`23.01M`), `A3_40M` (`44.63M`), `A2_80M` / `A4_80M` (`84.29M`), and `A4` (`162.88M`)
  - `taught.sel`: `34,112`-weight post-norm soft-distillation student matching `babytalk`'s q5.11 silicon storyteller
  - `grpo.sel` and `dream.sel`: continual dialogue models (`ALiBi + RMSNorm + SwiGLU`) for critic-free clipped GRPO and offline dream-phase context distillation
  - `diloco.sel`: outer Nesterov momentum step (`vel_next`, `lookahead`, `theta_next`) for low-communication multi-island distributed training
- leak-filtered binary corpus shards (`uint8` character shards and `uint16` byte-level BPE shards with `bpe.json` merge tables and `Clen[V]` character-length vectors) plus frozen 297-story `babytalk` exclusion hashes
- atomic `.npz` and `.json` checkpoints storing parameter weights, AdamW moments, step counters, and deterministic `weights_sha256` digests

## capabilities

- express multi-head scaled causal attention without hardware or mask primitives via soft selection `y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])] v[h, j]` (or linear `ALiBi` distance slopes on dialogue rungs)
- convert subword token cross-entropy directly into exact character-normalized `nats/char` (`loss` and strided `tail_loss` over `L2..L-1`) inside `bpe.sel` using `Clen[y[i]]`, placing `char.sel`, `bpe.sel`, and `1..4`-gram count baselines on one universal yardstick
- compile any `.sel` program in `src/models/` via `sel2metal` into standalone Apple Silicon Metal shaders (`f32` or `df64`), ranked tensor SSA IR, NVIDIA CUDA (`f32`, `tc`, `df64`, `f64`), or CPU execution
- train and resume across `> 2^31`-token 64-bit memory-mapped streams over `2.23 GB` TinyStories (`2.19B` characters) and human-authored dialogue tracks (`CC0` Standard Ebooks plays, `OpenAssistant/oasst2`, `SimpleWiki + Dolly-15k`)
- fit empirical scaling laws `L(N) = E_inf + A * N^(-alpha)` with moving-block bootstrap confidence intervals and audit generated text for memorization via `2.19B`-character longest common substring and greedy LZ77 provenance decomposition
- scale a rotary-position and gated-FFN Ladder B rung sweep (`1.4M` to `160M+` parameters) from a single one-page `.sel` specification to measure `nats/char` scaling exponents against additive positional Ladder A [not-implemented: multi-head RoPE & SwiGLU scaling-law rung ladder expressed in single-source .sel]

## interfaces

exposes:
- CLI entrypoints `python3 -m bigbabytalk {prepare,train,verify,sample,bench,models,compile-metal,simulate-ladder,family-receipt}`
- Python modules for rung definitions, byte-level BPE coding, shard streaming, `sel2metal` compilation, `float64` reference evaluation, atomic checkpointing, scaling-law regression, and outer DiLoCo synchronization

depends on:
- `sel` (`selection-calculus`), `jax[cpu]`, `numpy`, `matplotlib`, `pyyaml`, and optional native `sel2metal` compiler binary

## invariants

- every `.sel` file in `src/models/` round-trips losslessly through both `sel` and `sel2metal parse` in canonical ASCII and Unicode without mentioning devices, kernels, or distributed transport
- byte-level BPE encoding and decoding losslessly round-trip arbitrary UTF-8 text (`decode(encode(s)) == s`) and learn merges strictly on the training split
- `100%` of the `297` `babytalk/corpus.txt` stories are stripped prior to TinyStories sharding, and dialogue datasets split strictly on whole-play or whole-tree boundaries
- the `float64` reference referee agrees with `sel`, `jax`, and `sel2metal` (`< 3e-7 nats/char` against `metal-f32`/`cuda-f32`, `< 2e-14` against `df64`, and `< 1e-15` against `cuda-f64`), and analytical gradients match central finite differences to `< 1e-6`
- atomic checkpoint crash-and-resume reproduces uninterrupted training bit-for-bit (`< 1e-12` in `float64`) and unlinks temporary per-chunk staging archives after every chunk
