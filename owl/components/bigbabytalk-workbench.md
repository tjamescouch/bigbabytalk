# bigbabytalk-workbench

zero-backend github pages browser playground (`viewer/index.html`) uniting an interactive Ladder A scaling-curve phosphor scope, a `60+ tok/s` webgpu story and dialogue generator, a live micro-corpus fine-tuning studio, and a multi-layer head-by-head causal selection inspector.

## state

- scaling-law scope state: empirical Ladder A & baseline points (`1..4`-gram tables, `babytalk` `34k` `talk` & `taught`, `A0`, `A1` context sweep, `A2_1M4` `2.93M` `0.406`, `A2_5M` `6.86M` `0.360`, `A2_20M` `23.01M` `0.323`, `A3_40M` `44.63M` `0.305`, `A2_80M` `84.29M` `0.295 nats/char`), parameter-axis convention toggle (`total N`, `tied N - V*DM`, `non-embed N - 2*V*DM`), unit toggle (`nats/char` vs `bits/char`), and live `L(N) = E_inf + A * N^(-alpha)` curve overlay [not-implemented: webgpu browser playground]
- active checkpoint & generation state: selected rung or dialogue preset (`tiny`, `A2_1M4`, `A2_5M`, `A2_20M`, `A2_80M`, `plays`, `oasst2`), chunked download progress bar, prompt / multi-turn chat buffer, sampling controls (`temperature`, `top-p`, deterministic `seed`), live `tok/s` and `chars/s` meter, and lz77 novelty / anti-parrot readout [not-implemented: webgpu browser playground]
- fine-tuning studio state: pasted micro-corpus editor, adapter mode selector (`LoRA r=8` vs `Last Block`), learning-rate and step controls, dual `Dtr_micro` / `Dte_micro` `nats/char` phosphor trace, and side-by-side base-vs-adapted continuation diff [not-implemented: webgpu browser playground]
- head-by-head causal inspector state: active layer `0..NL-1` and head `0..NH-1` grid, token-level `L x L` soft-selection matrix `%[j; sqrt(dk)]` (with `ALiBi` slope overlay on `r2_08`), and subword token boundary / `Clen` character ruler [not-implemented: webgpu browser playground]

## capabilities

- plot the full empirical scaling trajectory from `babytalk`'s 1-layer `34,112`-weight character model (`1.497 nats/char`) down to `84.29M`-weight `bpe.sel` (`0.295 nats/char`) on a calibrated phosphor log-scale scope; clicking any rung point loads its `.sel` config, pre-committed gate verdict, and streamable WebGPU checkpoint [not-implemented: webgpu browser playground]
- generate TinyStories continuations (including the 50 blind evaluation prompts from `prompts/blind_50.txt`) or multi-turn `plays` / `oasst2` dialogue live in the browser at `60+ tok/s` on WebGPU, streaming subword tokens and character-per-token compression stats in real time [not-implemented: webgpu browser playground]
- inspect every layer `l` and head `h` of the multi-head soft-selection operator on any generated or user-typed passage, highlighting induction heads, previous-token heads, quotation/speaker-tracking heads, and top-k next-token probability bars [not-implemented: webgpu browser playground]
- fine-tune a loaded checkpoint live in the browser on a user-pasted micro-corpus, plotting real-time `nats/char` descent alongside live before-and-after sample comparisons and greedy lz77 splice provenance spans [not-implemented: webgpu browser playground]
- display the exact 1-page `.sel` source (`char.sel`, `bpe.sel`, `taught.sel`, `grpo.sel`, `dream.sel`, or `r2_08`) driving the active model with zero hidden framework boilerplate [not-implemented: webgpu browser playground]

## interfaces

exposes:
- static zero-backend web application at `viewer/index.html` served directly from github pages or any static http server [not-implemented: webgpu browser playground]
- url hash state (`#rung=...&prompt=...`) for reproducible shareable experiments and keyboard-accessible navigation across scope, generator, fine-tuner, and head inspector panels [not-implemented: webgpu browser playground]

depends on:
- [webgpu-checkpoint-and-finetune](webgpu-checkpoint-and-finetune.md) for chunked weight streaming, bpe tokenization, `60+ tok/s` webgpu inference, attention extraction, and live `.sel` vjp fine-tuning
- [multihead-sel-transformer](multihead-sel-transformer.md) for `.sel` sources, Ladder A receipts, and `prompts/blind_50.txt`

## invariants

- runs completely client-side with zero backend compute servers and zero committed `.npz` or third-party corpus binaries inside git [not-implemented: webgpu browser playground]
- UI thread remains non-blocking during multi-megabyte checkpoint streaming, `60+ tok/s` generation, and live WebGPU fine-tuning steps [not-implemented: webgpu browser playground]
- every loss plotted or reported in the workbench uses exact `Clen`-normalized `nats/char` (or `bpc = nats / ln(2)`) so raw-character and BPE checkpoints are never compared in incompatible token units [not-implemented: webgpu browser playground]
