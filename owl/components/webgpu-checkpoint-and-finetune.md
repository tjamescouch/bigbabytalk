# webgpu-checkpoint-and-finetune

browser web-worker runtime performing chunked range-request checkpoint streaming, lossless in-browser byte-level bpe encoding/decoding, kv-cached webgpu autoregressive decoding, and live lora or last-block `.sel` symbolic vjp fine-tuning on user-pasted micro-corpora.

## state

- lossless javascript port of `BPETokenizer` loaded from `bpe.json` (`V = 512` to `4,096` merges and `Clen[V]` character-length vector) plus raw `uint8` character vocabulary mode [not-implemented: webgpu browser playground]
- chunked weight store in webgpu storage buffers (with indexeddb / opfs cache and `weights_sha256` manifest verification) streaming quantized (`fp16` / `q8_0`) or `f32` Ladder A (`tiny` through `A2_80M`) and dialogue (`plays`, `oasst2`) checkpoints from hugging face (`tjamescouch/kindera-lily-84m` and companion rung bundles) [not-implemented: webgpu browser playground]
- per-layer `K` and `V` cache buffers (`[NL, NH, L_max, DK]`) for single-step causal decoding and per-head soft-selection matrix readback [not-implemented: webgpu browser playground]
- trainable adapter state in gpu buffers: frozen trunk weights `W_frozen` paired with either low-rank `.sel` adapters (`W_frozen x + B (A x)`, `? A[r, dm], B[dout, r]`) or unfrozen last-block + output-head parameters (`block_{NL-1}`, `out0.Wo`) plus adamw moments `(m, v)` over a user-pasted micro-corpus (`Dtr_micro`, `Dte_micro`) [not-implemented: webgpu browser playground]

## capabilities

- stream multi-megabyte model checkpoints progressively over http range / chunked fetches with live progress telemetry, verifying tensor shapes and sha-256 digests before binding gpu buffers [not-implemented: webgpu browser playground]
- execute `sel2metal`-lowered webgpu wgsl forward + kv-cache decode kernels achieving `60+ tokens/sec` (`~240+ chars/sec` on `V = 4,096` bpe) for interactive story and dialogue generation on desktop and laptop gpus, with a wasm/typed-array cpu fallback for `tiny` and `A2_1M4` rungs [not-implemented: webgpu browser playground]
- tokenize any user-pasted micro-corpus (`2 KB` to `2 MB` of custom stories, plays, or dialogue) strictly client-side into `90/10` train and holdout windows (`Dtr_micro`, `Dte_micro`) and compute exact `Clen`-normalized `nats/char` before and during adaptation [not-implemented: webgpu browser playground]
- run live in-browser `.sel` symbolic vjp backward and adamw steps updating either rank-`r` lora adapters (`r in {4, 8, 16}`) or the final transformer block while holding earlier trunk blocks frozen in gpu memory, with instant one-click rollback to the frozen base checkpoint and downloadable adapter `.npz` / `.json` export [not-implemented: webgpu browser playground]
- compute live greedy lz77 / longest-common-substring overlap of generated samples against the user's pasted micro-corpus so readers can distinguish genuine style adaptation from verbatim parroting [not-implemented: webgpu browser playground]

## interfaces

exposes:
- web-worker rpc protocol handling `load-rung`, `generate`, `abort-generate`, `inspect-attention`, `prepare-micro-corpus`, `finetune-step`, `reset-adapters`, and `export-adapter` messages [not-implemented: webgpu browser playground]
- streaming token, `tok/s` throughput, `nats/char` validation loss, per-head `A[l, h, i, j]` attention slices, and provenance span events back to the ui thread [not-implemented: webgpu browser playground]

depends on:
- [multihead-sel-transformer](multihead-sel-transformer.md) `.sel` definitions (`char.sel`, `bpe.sel`, `r2_08`), `bpe.json` tokenizer specs, and checkpoint format (`bigbabytalk/checkpoint.py`)
- static checkpoint manifests and remote cors-enabled tensor chunks (such as hugging face hub resolve urls) [not-implemented: webgpu browser playground]

## invariants

- browser bpe `encode` and `decode` produce token id arrays identical to `bigbabytalk/bpe.py` on all utf-8 inputs, and `Clen`-normalized `tail_loss` matches `bigbabytalk/reference.py` within `1e-4 nats/char` [not-implemented: webgpu browser playground]
- fine-tuning wgsl backward kernels are lowered symbolically from `.sel` via `sel2metal` rather than hand-authored javascript or wgsl derivative code [not-implemented: webgpu browser playground]
- user-pasted micro-corpora never leave the browser tab (`zero` network uploads) and holdout `Dte_micro` windows are never sampled by fine-tuning updates [not-implemented: webgpu browser playground]
