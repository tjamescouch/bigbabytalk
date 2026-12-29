# webgpu-checkpoint-and-finetune

browser web-worker runtime performing chunked checkpoint streaming, lossless in-browser byte-level bpe encoding and decoding, kv-cached webgpu autoregressive generation, and live lora or last-block `.sel` symbolic gradient fine-tuning on user-pasted micro-corpora.

## state

- lossless JavaScript byte-level BPE codec (`V = 512` to `4,096` merges and `Clen[V]` character-length vector) plus raw `uint8` character vocabulary mode
- chunked weight store in WebGPU storage buffers (with IndexedDB cache and `weights_sha256` manifest verification) streaming `FP16` or `F32` Ladder A (`tiny` through `A2_80M`) and dialogue (`plays`, `oasst2`) checkpoints from Hugging Face
- per-layer key and value cache buffers (`[NL, L_max, NH * DK]`) for single-step causal decoding and per-head soft-selection matrix readback
- trainable adapter state in GPU buffers: frozen trunk weights paired with either rank-`8` low-rank `.sel` adapters (`W_frozen x + B (A x)`) or unfrozen final transformer block and output-head parameters plus AdamW moments over a user-pasted micro-corpus (`90/10` train and holdout split)

## capabilities

- stream multi-megabyte model checkpoints progressively over HTTP chunked fetches with live progress telemetry, verifying tensor shapes and `weights_sha256` digests before binding GPU buffers
- execute WebGPU forward and KV-cache decode kernels achieving `60+ tok/s` (`300+ tok/s` / `~1,200+ chars/s` on `V = 4,096` BPE on desktop GPUs) for interactive story and dialogue generation, with a manual Settings override for `CPU Float32Array` fallback on `tiny`, `A2_1M4`, `A2_5M`, `plays`, and `oasst2`
- tokenize any user-pasted micro-corpus (`2 KB` to `2 MB` of custom stories, plays, or dialogue) strictly client-side into `90/10` training and holdout windows and compute exact `Clen`-normalized `nats/char` before and during adaptation
- run live in-browser `.sel` symbolic reverse-mode gradient (`viewer/sel/finetune_vjp.sel` lowered to WGSL) and AdamW steps updating either rank-`8` LoRA adapters or the final transformer block plus output head while holding earlier trunk blocks frozen, with one-click rollback to best or frozen base weights and downloadable `.npz` adapter export
- compute live greedy LZ77 and longest-common-substring overlap of generated samples against the pasted micro-corpus so readers distinguish style adaptation from verbatim parroting
- synchronize outer Nesterov momentum adapter deltas (`diloco.sel`) across multiple browser tabs or devices over WebRTC data channels without uploading raw micro-corpus text [not-implemented: browser-to-browser federated DiLoCo micro-corpus fine-tuning across WebRTC peers]

## interfaces

exposes:
- Web Worker command protocol handling backend selection, rung loading, token generation, generation abort, attention probing, micro-corpus sharding, fine-tuning steps, adapter rollback, and `.npz` adapter export
- non-blocking worker events streaming decoded tokens, `tok/s` throughput, `nats/char` validation loss, per-head `A[l, h, i, j]` attention slices, and LZ77 provenance spans back to the UI thread

depends on:
- [multihead-sel-transformer](multihead-sel-transformer.md) `.sel` definitions, `bpe.json` tokenizer specs, and checkpoint format
- static checkpoint manifests and CORS-enabled tensor bundles hosted on Hugging Face Hub (`tjamescouch/bigbabytalk-webgpu`)

## invariants

- browser BPE `encode` and `decode` produce token ID arrays identical to `bigbabytalk/bpe.py` on all UTF-8 inputs, and `Clen`-normalized `tail_loss` matches `bigbabytalk/reference.py` within `1e-4 nats/char`
- fine-tuning WGSL backward kernels are lowered symbolically from `viewer/sel/finetune_vjp.sel` via `sel2metal` rather than hand-authored derivative shaders, matching central finite differences to `< 1e-4`
- user-pasted micro-corpora never leave the browser tab (`0` network uploads) and holdout micro-corpus windows are never sampled by fine-tuning updates
