# bigbabytalk-workbench

zero-backend browser playground (`viewer/index.html`) uniting an interactive Ladder A scaling-curve phosphor scope, a `60+ tok/s` webgpu story and dialogue generator, a live micro-corpus fine-tuning studio, and a multi-layer head-by-head causal selection inspector.

## state

- scaling-law scope state: empirical Ladder A and baseline points (`1..4`-gram tables, `babytalk` `34k` `talk` and `taught`, `A0`, `A1` context sweep, `A2_1M4` `2.93M` `0.406`, `A2_5M` `6.86M` `0.360`, `A2_20M` `23.01M` `0.323`, `A3_40M` `44.63M` `0.305`, `A2_80M` `84.29M` `0.295 nats/char`), parameter-axis convention toggle (`total N`, `tied N - V*DM`, `non-embed N - 2*V*DM`), unit toggle (`nats/char` vs `bits/char`), and live `L(N) = E_inf + A * N^(-alpha)` curve overlay
- active checkpoint and generation state: selected rung or dialogue preset (`tiny`, `A2_1M4`, `A2_5M`, `A2_20M`, `A2_80M`, `plays`, `oasst2`), chunked download progress, prompt or multi-turn chat buffer, sampling controls (`temperature`, `top-p`, deterministic `seed`), compute backend selector (`WebGPU` vs `CPU Float32Array`), live `tok/s` and `chars/s` meter, and LZ77 novelty readout
- fine-tuning studio state: pasted micro-corpus editor, adapter mode selector (`LoRA r=8` vs `Last Block`), learning-rate and step controls, dual train and holdout `nats/char` phosphor trace, and side-by-side base-vs-adapted continuation diff
- head-by-head causal inspector state: active layer (`0..NL-1`) and head (`0..NH-1`) selector grid, token-level `T x T` soft-selection matrix (with `ALiBi` slope readout on dialogue presets), and subword token-boundary character ruler

## capabilities

- plot the full empirical scaling trajectory from `babytalk`'s 1-layer `34,112`-weight character model (`1.497 nats/char`) down to `84.29M`-weight `bpe.sel` (`0.295 nats/char`) on a calibrated phosphor log-scale scope on frame 1; selecting any rung point loads its `.sel` config, pre-committed gate verdict, and streamable WebGPU checkpoint
- generate TinyStories continuations (including the `50` blind evaluation prompts from `prompts/blind_50.txt`) or multi-turn `plays` and `oasst2` dialogue live in the browser at `60+ tok/s` on WebGPU, streaming subword tokens and character-per-token compression stats in real time
- inspect every layer and head of the multi-head soft-selection operator on any generated or user-typed passage, classifying head roles (`prev-token`, `anchor/BOS`, `local/self`, `induction/context`) alongside top-k next-token probability bars
- fine-tune a loaded checkpoint live in the browser on a user-pasted micro-corpus, plotting real-time `nats/char` descent alongside live before-and-after sample comparisons and greedy LZ77 splice provenance spans
- display the exact 1-page `.sel` source (`char.sel`, `bpe.sel`, `taught.sel`, `grpo.sel`, `dream.sel`, `diloco.sel`, or `finetune_vjp.sel`) driving the active model with zero hidden framework boilerplate

## interfaces

exposes:
- static zero-backend web application at `viewer/index.html` deployable directly to GitHub Pages or any static HTTP server
- URL hash state (`#rung=...&prompt=...&unit=...&axis=...`) for shareable experiments and keyboard-accessible navigation across scope, generator, fine-tuner, and head inspector panels

depends on:
- [webgpu-checkpoint-and-finetune](webgpu-checkpoint-and-finetune.md) for chunked weight streaming, BPE tokenization, `60+ tok/s` WebGPU inference, attention extraction, and live `.sel` symbolic gradient fine-tuning
- [multihead-sel-transformer](multihead-sel-transformer.md) for `.sel` sources, Ladder A receipts, and `prompts/blind_50.txt`

## invariants

- runs `100%` client-side with zero backend compute servers and zero committed `.npz` or third-party corpus binaries inside git
- frame 1 renders synchronously on page load while multi-megabyte checkpoint streaming, `60+ tok/s` generation, and live WebGPU fine-tuning steps execute off-thread in the Web Worker
- every loss plotted or reported in the workbench uses exact `Clen`-normalized `nats/char` (or `bpc = nats / ln(2)`) so raw-character and BPE checkpoints are never compared in incompatible token units
