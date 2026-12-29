# train-and-sample

end-to-end flow from leak-filtered sharding, native `sel2metal` training, and three-way ci parity verification to streaming checkpoints into the browser for `60+ tok/s` generation, head inspection, and live micro-corpus fine-tuning.

## flow

1. offline preparation (`python3 -m bigbabytalk prepare`) hashes and removes all 297 `babytalk/corpus.txt` stories (`data/babytalk_297_sha256.txt`), fits `BPETokenizer` strictly on the training split (or maps raw `uint8` bytes for `char.sel`), and writes memory-mapped train and holdout shards (`train.u16.bin`, `hold.u16.bin`, `bpe.json`) in local cache/artifacts.
2. native training (`python3 -m bigbabytalk train` or `experiments/run_ladder_*.py`) lowers unmodified `src/models/*.sel` via `sel2metal` onto Apple Silicon Metal or NVIDIA CUDA (or coordinates outer Nesterov rounds across islands via `src/models/diloco.sel`), saving atomic SHA-256-verified `.npz` + `.json` checkpoints (`bigbabytalk/checkpoint.py`) and unlinking temporary chunk `.npz` files after each chunk.
3. verification (`python3 -m bigbabytalk verify` and `.github/workflows/ci.yml`) re-evaluates strided `tail_loss` (`nats/char`) in the independent `float64` NumPy referee (`bigbabytalk/reference.py`), checks 3-way `sel == jax == numpy` parity (`< 1e-4`), fits `L(N) = E_inf + A * N^(-alpha)`, and runs `2.19B`-character LCS and LZ77 memorization audits.
4. reader opens [bigbabytalk-workbench](../components/bigbabytalk-workbench.md) (`viewer/index.html`) on github pages (`https://tjamescouch.github.io/bigbabytalk/`) and clicks a rung on the scaling-curve phosphor scope (e.g. `A2_1M4`, `A2_5M`, `A2_20M`, or `A2_80M`) or a dialogue preset (`plays`, `oasst2`).
5. [webgpu-checkpoint-and-finetune](../components/webgpu-checkpoint-and-finetune.md) streams the selected checkpoint chunks into WebGPU storage buffers (caching SHA-256-verified bundles in IndexedDB), compiles the WGSL compute pipelines (`viewer/wgsl_transformer.mjs`, `viewer/sel_vjp_wgsl.mjs`), and loads the matching `bpe.json` vocabulary (`viewer/bpe.mjs`).
6. reader enters a story prompt or chat turn; the worker (`viewer/worker.mjs`) runs KV-cached WebGPU decoding at `60+ tok/s`, streaming decoded text, live `tok/s`, LZ77 novelty spans (`viewer/provenance.mjs`), and layer/head causal soft-selection matrices `A[l, h, i, j]` into the inspector.
7. optionally, reader pastes a custom micro-corpus into the fine-tuning studio and clicks `FINE-TUNE ON WEBGPU`; the worker splits `90/10` train/holdout windows client-side, runs live `sel2metal`-lowered `.sel` symbolic VJP + AdamW steps on LoRA or last-block parameters, plots real-time `Dte_micro` `nats/char` descent, and updates side-by-side base vs. fine-tuned samples.

## failure modes

- resumed checkpoint dimensions disagree with the requested rung or context override: `train_rung` and `compile_to_metal` raise an immediate `ValueError` parameter shape mismatch before overwriting any checkpoint files.
- corrupted or truncated checkpoint file on disk or over HTTP streaming: `compute_weights_sha256` (`bigbabytalk/checkpoint.py` and `viewer/npz_streamer.mjs`) detects the digest mismatch against `weights_sha256` in the manifest, aborts loading, and evicts the partial browser cache entry.
- browser lacks WebGPU (`navigator.gpu` undefined or adapter creation fails, or user selects `CPU Float32Array` in Settings): workbench disables large `23M`/`84M` GPU-only streaming rungs with a clear hardware notice while keeping the scaling-law phosphor explorer and CPU fallback inference/fine-tuning on `tiny`, `A2_1M4`, `A2_5M`, `plays`, and `oasst2` active.
- micro-corpus fine-tuning overfits (`Dte_micro` `nats/char` rises while `Dtr_micro` falls, or LZ77 verbatim span length crosses the `48`-char parrot threshold): workbench flags overfitting on the validation trace and lets the user roll back to `best` or frozen base weights in one click.
