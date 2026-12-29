# webgpu-checkpoint-and-finetune

browser web-worker runtime performing chunked range-request checkpoint streaming, lossless in-browser byte-level bpe encoding/decoding, kv-cached webgpu autoregressive decoding, and live lora or last-block `.sel` symbolic vjp fine-tuning on user-pasted micro-corpora.

## state

- lossless javascript port of `BPETokenizer` (`viewer/bpe.mjs`) loaded from `bpe.json` (`V = 512` to `4,096` merges and `Clen[V]` character-length vector) plus raw `uint8` character vocabulary mode (`CharTokenizer`)
- chunked weight store in webgpu storage buffers (`viewer/npz_streamer.mjs` + `viewer/wgsl_transformer.mjs`, with indexeddb cache and `weights_sha256` manifest verification) streaming quantized (`fp16`) or `f32` Ladder A (`tiny` through `A2_80M`) and dialogue (`plays`, `oasst2`) checkpoints from hugging face (`tjamescouch/bigbabytalk-webgpu` and companion `tjamescouch/kindera-lily-84m`)
- per-layer `K` and `V` cache buffers (`[NL, L_max, NH * DK]`) for single-step causal decoding and per-head soft-selection matrix readback
- trainable adapter state in gpu buffers: frozen trunk weights `W_frozen` paired with either low-rank `.sel` adapters (`W_frozen x + B (A x)`, `R = 8`) or unfrozen last-block + output-head parameters (`ffn{NL-1}.W2`, `ffn{NL-1}.b2`, `out0.Wo`) plus adamw moments `(m, v)` over a user-pasted micro-corpus (`Dtr_micro`, `Dte_micro`)

## capabilities

- stream multi-megabyte model checkpoints progressively over http chunked fetches with live progress telemetry, verifying tensor shapes and `weights_sha256` digests before binding gpu buffers
- execute webgpu wgsl forward + kv-cache decode kernels achieving `60+ tokens/sec` (`300+ tok/s` / `~1,200+ chars/sec` on `V = 4,096` bpe on desktop gpus) for interactive story and dialogue generation, with a manual Settings override for `CPU Float32Array` fallback on `tiny`, `A2_1M4`, `A2_5M`, `plays`, and `oasst2`
- tokenize any user-pasted micro-corpus (`2 KB` to `2 MB` of custom stories, plays, or dialogue) strictly client-side into `90/10` train and holdout windows (`Dtr_micro`, `Dte_micro`) and compute exact `Clen`-normalized `nats/char` before and during adaptation
- run live in-browser `.sel` symbolic vjp backward (`viewer/sel/finetune_vjp.sel` lowered via `sel2metal emit --target wgsl --plan` into `viewer/sel_vjp_wgsl.mjs`) and adamw steps updating either rank-`8` lora adapters or the final transformer block + output head while holding earlier trunk blocks frozen, with instant one-click rollback to `best` or frozen base weights and downloadable `.npz` adapter export
- compute live greedy lz77 / longest-common-substring overlap (`viewer/provenance.mjs`) of generated samples against the user's pasted micro-corpus so readers can distinguish genuine style adaptation from verbatim parroting

## interfaces

exposes:
- web-worker rpc protocol (`viewer/worker.mjs`) handling `init`, `set-backend`, `load-rung`, `generate`, `abort-generate`, `inspect-attention`, `prepare-micro-corpus`, `finetune-step`, `reset-adapters`, and `export-adapter` messages
- streaming token, `tok/s` throughput, `nats/char` validation loss, per-head `A[l, h, i, j]` attention slices, and provenance span events back to the ui thread

depends on:
- [multihead-sel-transformer](multihead-sel-transformer.md) `.sel` definitions (`char.sel`, `bpe.sel`, `grpo.sel`), `bpe.json` tokenizer specs, and checkpoint format (`bigbabytalk/checkpoint.py`)
- static checkpoint manifests (`viewer/scaling_data.mjs`) and remote cors-enabled tensor bundles on hugging face hub (`tjamescouch/bigbabytalk-webgpu`)

## invariants

- browser bpe `encode` and `decode` produce token id arrays identical to `bigbabytalk/bpe.py` on all utf-8 inputs, and `Clen`-normalized `tail_loss` matches `bigbabytalk/reference.py` within `1e-4 nats/char` (`tests/test_viewer_webgpu.py`)
- fine-tuning wgsl backward kernels (`lora_grad`, `blk_grad`) are lowered symbolically from `viewer/sel/finetune_vjp.sel` via `sel2metal emit --target wgsl --plan` (`experiments/compile_viewer_wgsl.py`) rather than hand-authored wgsl derivative code, matching central finite differences to `< 1e-4`
- user-pasted micro-corpora never leave the browser tab (`zero` network uploads) and holdout `Dte_micro` windows are never sampled by fine-tuning updates
