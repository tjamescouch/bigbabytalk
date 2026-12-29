# train-and-sample

end-to-end flow from leak-filtered sharding, native `sel2metal` training, and three-way ci parity verification to streaming checkpoints into the browser for `60+ tok/s` generation, head inspection, and live micro-corpus fine-tuning.

## flow

1. offline preparation (`python3 -m bigbabytalk prepare`) hashes and removes all `297` `babytalk/corpus.txt` stories, fits the byte-level BPE tokenizer strictly on the training split (or maps raw `uint8` bytes for `char.sel`), and writes memory-mapped training and holdout shards in local cache/artifacts.
2. native training (`python3 -m bigbabytalk train`) lowers unmodified `src/models/*.sel` via `sel2metal` onto Apple Silicon Metal or NVIDIA CUDA (or coordinates outer Nesterov rounds across islands via `src/models/diloco.sel`), saving atomic SHA-256-verified `.npz` and `.json` checkpoints and unlinking temporary staging archives after each chunk.
3. verification (`python3 -m bigbabytalk verify` and CI) re-evaluates strided `tail_loss` (`nats/char`) in the independent `float64` referee, checks 3-way `sel == jax == numpy` parity (`< 1e-4`), fits `L(N) = E_inf + A * N^(-alpha)`, and runs `2.19B`-character longest-common-substring and LZ77 memorization audits.
4. reader opens [bigbabytalk-workbench](../components/bigbabytalk-workbench.md) (`viewer/index.html`) and selects a rung on the scaling-curve phosphor scope (`A2_1M4`, `A2_5M`, `A2_20M`, `A2_80M`) or a dialogue preset (`plays`, `oasst2`).
5. [webgpu-checkpoint-and-finetune](../components/webgpu-checkpoint-and-finetune.md) streams the selected checkpoint chunks into WebGPU storage buffers (caching SHA-256-verified bundles in IndexedDB), compiles the WGSL compute pipelines, and loads the matching `bpe.json` vocabulary.
6. reader enters a story prompt or chat turn; the worker runs KV-cached WebGPU decoding at `60+ tok/s`, streaming decoded text, live `tok/s`, LZ77 novelty spans, and layer/head causal soft-selection matrices `A[l, h, i, j]` into the inspector.
7. optionally, reader pastes a custom micro-corpus into the fine-tuning studio and starts WebGPU fine-tuning; the worker splits `90/10` train/holdout windows client-side, runs live `.sel` symbolic gradient and AdamW steps on LoRA or last-block parameters, plots real-time holdout `nats/char` descent, and updates side-by-side base vs. fine-tuned samples.

## failure modes

- resumed checkpoint dimensions disagree with the requested rung or context override: training and compilation raise an immediate parameter shape mismatch error before overwriting any checkpoint files.
- corrupted or truncated checkpoint file on disk or over HTTP streaming: SHA-256 digest verification detects the mismatch against `weights_sha256` in the manifest, aborts loading, and evicts the partial browser cache entry.
- browser lacks WebGPU or user selects `CPU Float32Array` in Settings: [bigbabytalk-workbench](../components/bigbabytalk-workbench.md) disables large `23M`/`84M` GPU-only streaming rungs with a clear hardware notice while keeping the scaling-law phosphor explorer and CPU fallback inference/fine-tuning on `tiny`, `A2_1M4`, `A2_5M`, `plays`, and `oasst2` active.
- micro-corpus fine-tuning overfits (holdout `nats/char` rises while training loss falls, or LZ77 verbatim span length crosses the `48`-character parrot threshold): [bigbabytalk-workbench](../components/bigbabytalk-workbench.md) flags overfitting on the validation trace and lets the reader roll back to best or frozen base weights in one click.
