# constraints

architectural, numerical, data-hygiene, and deployment rules governing all `.sel` models, `sel2metal` builds, and the browser workbench.

## one-page hardware-agnostic `.sel` models

> every model in `src/models/` (`char.sel`, `bpe.sel`, `taught.sel`, `grpo.sel`, `dream.sel`, `diloco.sel`) and `viewer/sel/` (`finetune_vjp.sel`) must remain a one-page selection calculus specification that parses identically in `sel` and `sel2metal` without device, precision, kernel, or networking primitives inside `net`.

- never hand-write custom Metal, CUDA, or WebGPU backward gradient shaders outside `sel2metal`'s symbolic lowering of `.sel` expressions
- preserve `128`-token context length across Ladder A rungs (`A2_1M4`, `A2_5M`, `A2_20M`, `A2_80M`, `A3_40M`, `A4_80M`, `A3`, `A4`) unless `--context` is explicitly passed for a controlled context ablation

## universal `nats/char` yardstick and corpus hygiene

- report and compare all raw-character, subword BPE, and `n`-gram baselines in exact character-normalized `nats/char` (`bpc = nats / ln(2)`), using `Clen[y]` over strided tail windows (`positions L2..L-1`)
- strip all `297` `babytalk/corpus.txt` stories (`data/babytalk_297_sha256.txt`) before sharding TinyStories, and split dialogue corpora (`plays`, `oasst2`) strictly on whole-play or whole-tree boundaries
- commit zero redistributed third-party corpus text, binary shards, `bpe.json` vocabularies, or `.npz` model checkpoints to git; keep generated data in `~/.cache/sel/` or gitignored `artifacts/`, and stream pretrained weights for the browser workbench from external Hugging Face hosting (`tjamescouch/bigbabytalk-webgpu` and `tjamescouch/kindera-lily-84m`)
- unlink temporary per-chunk staging `.npz` archives immediately after every `sel2metal` chunk so long multi-pass runs consume `O(1)` temporary disk space

## stack and zero-backend browser deployment

- core Python package and CI: Python 3.11+, `numpy`, `pyyaml`, `matplotlib`, `jax[cpu]`, `sel` (`selection-calculus`), and native C++20 `sel2metal` (Metal / CUDA / WebGPU WGSL / CPU)
- browser workbench (`viewer/`): static `viewer/index.html`, vanilla ES modules, Web Workers, IndexedDB chunk cache, Canvas 2D phosphor plots, and WebGPU WGSL compute shaders with `Float32Array` CPU fallback (`0` backend servers)

## markdown, math, and ci integrity

- in GitHub-flavored ` ```math ` blocks across markdown documentation, never write `<` immediately followed by an ASCII letter (use `\lt m` instead of `<m`) so GitHub's HTML sanitizer never corrupts TeX expressions
- every relative link in repository markdown and `owl/` specifications must resolve cleanly on disk with zero orphan spec files
- license all original source code, `.sel` programs, and specifications under `MIT` (`LICENSE`)
