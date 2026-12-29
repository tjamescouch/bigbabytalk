# bigbabytalk

[![The bigbabytalk page: scaling curves across model sizes, beside a story prompt](viewer/hero.jpg)](https://tjamescouch.github.io/bigbabytalk/)

**[Open it in your browser](https://tjamescouch.github.io/bigbabytalk/)**

[babytalk](https://github.com/tjamescouch/babytalk)'s `talk` has one layer,
sixteen characters of context, and `255 KB` of stories; it scores `1.497` nats
per character (single run). `bigbabytalk` asks how far that same idea goes: a
transformer whose entire definition is an `@` (`argmin`) on one page of
[Selection Calculus (`sel`)](https://github.com/tjamescouch/sel), compiled to
Apple Silicon Metal and NVIDIA CUDA compute kernels by
[`sel2metal`](https://github.com/tjamescouch/sel2metal) across the `2.23 GB`
(`2.19 billion` characters, `2.72 million` stories)
[TinyStories](https://arxiv.org/abs/2305.07759) corpus—and separately onto
dialogue corpora labeled human-authored by their dataset cards—without adding
device, autograd, or kernel lines to the model.

```math
\hat\theta \;=\; \arg\min_{\theta}\ \mathbb{E}_{(x,\,y) \sim D_{\mathrm{tr}}}\ \frac{1}{L}\sum_{i=0}^{L-1} \mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\; y_i\big)
```

```sel
embed(v, d)  ? Em[v, d] = \x. Em[x]
posenc(n, d) ? P[n, d]  = \xs. xs + P

attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \xs. y
  where q[h, i] = Wq[h] norm(xs[i]),
        k[h, j] = Wk[h] norm(xs[j]),
        v[h, j] = Wv[h] norm(xs[j]),
        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])] v[h, j]

ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\x. x + W2 relu(W1 norm(x) + b1) + b2)
out(dm, v)  ? Wo[v, dm] = map(\x. Wo norm(x))

block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)
net = embed(V, DM) >> posenc(L, DM) >> (block(DM, DK, NH, DH) ** NL) >> out(DM, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.008, 578) >> adam(0.0024, 153) >> adam(0.0008, 119) batch 24 warmup 51 measure 128
```

*(Note: [`src/models/char.sel`](src/models/char.sel) and [`src/models/bpe.sel`](src/models/bpe.sel)
carry a default `adam(0.001, 1000) ... decay cosine` line for Ladder A; the
`tiny` sweeps in [`results/prototyping/`](results/prototyping/README.md) found
single-stage cosine at low learning rate undertuned relative to piecewise `>>`
warmup-stable-decay above.)*

Soft selection `%[j; t] s[j]` weights index $j$ by $\exp(-s_j / t)$, so
`M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)` masks future positions without a
dedicated causal-mask primitive.

To compare raw character models ([`src/models/char.sel`](src/models/char.sel)),
byte-level BPE subword models ([`src/models/bpe.sel`](src/models/bpe.sel)), and
character $n$-gram count tables in the same unit, every model is evaluated in
**nats per character** ($\mathrm{bpc} = \ell / \ln 2$; implemented in
`bigbabytalk.reference.char_tail_loss`). Because canonical BPE maps each string
injectively into one token sequence of length $\sum_i \mathrm{Clen}[y_i]$, two
lines inside `bpe.sel` compute an upper bound on character negative
log-likelihood:

```sel
tail_chars = E[(x, y) ~ Dte] +[i: L2..L-1] Clen[y[i]]
tail_loss  = (E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i])) / tail_chars
```

## The results

Empirical studies and mechanism write-ups live in **[`results/`](results/README.md)**.
Unless noted as `3 seeds`, reported losses below are **single runs** (`seed = 0`),
rounded to three decimal places and re-evaluated in a `float64` NumPy forward
pass (`bigbabytalk/reference.py`, `|Metal - NumPy| < 3e-7 nats/char`). Synthetic
TinyStories prose and dialogue corpora are kept on separate tracks:

| Track & rung | Program | Params $N$ | Corpus & chars read | Seeds | Held-out tail ($\mathrm{nats/c}$) | Tail ($\mathrm{bpc}$) | Study |
| --- | --- | ---: | --- | --- | ---: | ---: | --- |
| TinyStories 4-gram counts | count table | — | `2.19B` (`2.23 GB`) | deterministic | `1.252` | `1.807` | [`results/ladder/`](results/ladder/README.md) |
| `babytalk` 1-layer `talk` | `talk.sel` | `34,112` | `0.23M` (`255 KB`) | single run | `1.497` (`1.430` taught) | `2.160` | [`results/silicon/`](results/silicon/README.md) |
| Prototyping (`tiny` `char.sel`) | `WSD-3` vs. `r2_08` | `111.4K` / `107.6K` | `1.31M` (`230 KB`, `5.7x`) | `3 seeds` | `1.317 ± 0.014` $\to$ `1.252 ± 0.005` | `1.806` | [`results/prototyping/`](results/prototyping/README.md) |
| Ladder A · `A1` (`L=128`) | `char.sel` / `bpe.sel` | `1.44M` / `2.93M` | `110.0M` TinyStories | single run | `0.717` / `0.554` | `0.800` | [`results/tokenizer/`](results/tokenizer/README.md) |
| Ladder A · `A2_1M4` (1 pass) | `bpe.sel` | `2,927,424` | `2,200.0M` TinyStories | single run | `0.406` | `0.585` | [`results/ladder/`](results/ladder/README.md) |
| Ladder A · `A2_5M` (1 pass) | `bpe.sel` | `6,856,192` | `2,200.0M` TinyStories | single run | `0.360` | `0.519` | [`results/ladder/`](results/ladder/README.md) |
| Ladder A · `A2_20M` (1 pass) | `bpe.sel` | `23,012,864` | `2,200.0M` TinyStories | single run | `0.323` | `0.466` | [`results/ladder/`](results/ladder/README.md) |
| Ladder A · `A2_80M` (1 pass) | `bpe.sel` | `84,288,768` | `2,200.0M` TinyStories | single run | `0.295` | `0.425` | [`results/ladder/`](results/ladder/README.md) |
| Ladder A · `A3_40M` (4 passes) | `bpe.sel` | `44,631,168` | `8,800.0M` TinyStories (`4.0x`) | single run | `0.305` | `0.440` | [`results/ladder/`](results/ladder/README.md) |
| CC0 drama (`113` plays, best `val`) | `r2_08` `large` | `4,201,816` | `43.0M` (`2.71x`, `CC0-1.0`) | single run | `1.165` (`val` @ `03:48`) | `1.680` | [`results/plays/`](results/plays/README.md) |
| OASST2 trees (best `val`) | `r2_08` `large` | `4,201,816` | `124.5M` (`8.10x`, `Apache-2.0`) | single run | `1.005` (`val` @ `10:45`) | `1.450` | [`results/oasst2/`](results/oasst2/README.md) |
| SimpleWiki + chat (`0.20`-pass run) | `r2_08` `max` | `70,036,224` | `87.4M` (`SimpleWiki` mix) | single run | `0.989` (`val`) / `1.028` (`test`) | `1.484` | [`results/oasst2/`](results/oasst2/README.md) |

<table align="center">
  <tr>
    <td align="center"><a href="results/ladder/README.md"><img src="results/ladder/a2_prelim.png" width="420" alt="Ladder A Rung A2 single-pass 2.20B-character trajectories across all 4 sizes on 2.23 GB TinyStories"></a></td>
    <td align="center"><a href="results/prototyping/README.md"><img src="results/prototyping/prototyping.png" width="420" alt="55-run Selection Calculus prototyping ablation on Apple Silicon Metal"></a></td>
  </tr>
  <tr>
    <td align="center"><a href="results/plays/README.md"><img src="results/plays/plays.png" width="420" alt="20-minute Apple M3 Ultra training curve on 113 CC0 Standard Ebooks plays"></a></td>
    <td align="center"><a href="results/plays/README.md"><img src="results/plays/plays_provenance.png" width="420" alt="Greedy LZ77 verbatim span and splice decomposition on CC0 plays dialogue"></a></td>
  </tr>
</table>

| | What it shows |
| --- | --- |
| [`results/tokenizer/`](results/tokenizer/README.md) | [`src/models/char.sel`](src/models/char.sel) vs. [`src/models/bpe.sel`](src/models/bpe.sel) at equal optimizer steps (`2.41–3.94` chars/token); equal-weight and equal-context controls pending |
| [`results/ladder/`](results/ladder/README.md) | Ladder A on `2.23 GB` TinyStories: `4` single-pass `A2` sizes drop from `0.406` to `0.295 nats/char` (`0.294` on official `valid`; 1-pass `L = 128` asymptote `~0.21–0.28`), 4-pass `A3_40M` (`44.63M`) finishes at `0.305 nats/char` (`[0.299, 0.312]`, `0.304` on official `valid`), `5.55e-17` `cuda-f64` parity holds on `84.3M` `A2_80M`, and an independent CUDA `A2_80M` training cross-check is live (`0.327` @ `917M` c) |
| [`results/prototyping/`](results/prototyping/README.md) | 12 published transformer variants (`ALiBi`, `RMSNorm`, `ReLU^2`, `SwiGLU`, tied `codec`, `>>` WSD) across 55 M3 Ultra Metal runs (`3 seeds` on key variants) with zero C++ compiler edits |
| [`results/epochs/`](results/epochs/README.md) | Single-run comparison of `2.41` passes on `400 MB` (`0.424 nats/char`) vs. `45.2` passes on `22.5 MB` (`0.479 nats/char`, `2,167,552` weights), plus unseen-split LZ77 evidence from two replies |
| [`results/plays/`](results/plays/README.md) | `113` `CC0-1.0` Standard Ebooks prose plays (pre-1929 US public domain): `val` minimum `1.165 nats/char` at `2.71x` passes (single run) and greedy LZ77 splice analysis of three REPL turns |
| [`results/oasst2/`](results/oasst2/README.md) | `OpenAssistant/oasst2` conversation trees (`val` minimum `1.005 nats/char` at `8.1x` passes, single run) and a separate `0.20`-pass `70.04M`-weight throughput run on `SimpleWiki + Dolly-15k + oasst2` |
| [`results/grpo/`](results/grpo/README.md) | Continual GRPO ([`src/models/grpo.sel`](src/models/grpo.sel)) & Dream context distillation ([`src/models/dream.sel`](src/models/dream.sel), [`docs/DREAM.md`](docs/DREAM.md)): **mechanisms + negative/diagnostic controls** (`4.20M` Step 0 gap `+0.002` null; `0.20`-pass `70.04M` `+0.026 [+0.007, +0.047]`, `+8.5 pp` behav, stops at Step 0 `+0.010` CI gate) |
| [`results/emergent/`](results/emergent/README.md) | Multi-agent signalling games, persistent Twin Kids (`Lily` & `Sam`), and `dream_bpe.sel` Wake–Sleep distillation on Ladder A checkpoints (`tjamescouch/emergent-inference`): **`100.0%` live & `100.0%` stranger (`A6`)** 3-word map play on `23.01M` `A2_20M`, `7/7` pure-SEL Crawford–Sobel cheap-talk equilibria, `100.0%` weight-baked self-name (`0` prompt hints), **`0.0% -> 75.0% -> 83.0%`** 1-token Dream-distilled `A15` OOD addition, `100%`-precision `A5` vocabulary pruning, and **`100.0%` zero-shot unseen-name Operational Theory of Mind** |
| [`results/silicon/`](results/silicon/README.md) | [`src/models/taught.sel`](src/models/taught.sel) soft distillation into `babytalk`'s 34,112-weight `Q5.11` `talk_lm.v` chip (`1.483 -> 1.430 nats/char`, single run, verified byte-for-byte in `qref.py`, Icarus Verilog, and `owaveform`) |

See [`docs/MODELS.md`](docs/MODELS.md) for all five pure-SEL programs under [`src/models/`](src/models/),
[`experiments/README.md`](experiments/README.md) for AST-level `.sel` ablations (`sel_mutator.py`), sweep, and REPL harnesses,
and [`docs/`](docs/) for [`PLAN.md`](docs/PLAN.md),
[`DISTRIBUTED.md`](docs/DISTRIBUTED.md), [`DREAM.md`](docs/DREAM.md),
[`DATA_LOADERS.md`](docs/DATA_LOADERS.md), and [`WORKPLAN.md`](docs/WORKPLAN.md).

## What is checked

- **Held-out isolation:** all `297` stories from `babytalk/corpus.txt` are hashed and dropped before sharding TinyStories; plays and conversation trees split at whole-play and whole-tree boundaries.
- **Independent `float64` forward pass:** pure NumPy (`bigbabytalk/reference.py`) re-evaluates saved checkpoints within `< 3e-7 nats/char` of Metal and CUDA `f32` (`< 2e-14` against `metal-df64` and `cuda-df64`; `5.55e-17` against `cuda-f64` on `84.29M` `A2_80M`).
- **Verbatim overlap checks:** Ladder A verify reports longest shared character runs across all `2.19B` training characters (`bigbabytalk/memorization.py`), and dialogue studies report greedy LZ77 splice factorizations (`bigbabytalk/provenance.py`).
- **Zero redistributed data in git:** third-party text, BPE vocabularies, binary shards, and `.npz` checkpoints are gitignored and built locally in `~/.cache/sel/` and `artifacts/`; pretrained `.npz` tensors are published separately on Hugging Face at [`tjamescouch/kindera-lily-84m`](https://huggingface.co/tjamescouch/kindera-lily-84m) and [`tjamescouch/bigbabytalk-webgpu`](https://huggingface.co/tjamescouch/bigbabytalk-webgpu) ([`huggingface.co/tjamescouch`](https://huggingface.co/tjamescouch)).
- **Zero-backend WebGPU browser workbench ([`viewer/index.html`](viewer/index.html), live at [`tjamescouch.github.io/bigbabytalk`](https://tjamescouch.github.io/bigbabytalk/)):** streams compact FP16 Ladder A (`tiny` through `A2_80M`) and `plays`/`oasst2` checkpoints in a background Web Worker, runs KV-cached WebGPU story/dialogue decoding (`60+ tok/s`), inspects per-layer/per-head causal soft-selection heatmaps, and fine-tunes live on user-pasted micro-corpora via `sel2metal`-lowered `.sel` symbolic VJP (`viewer/sel/finetune_vjp.sel`).

## Run it

```sh
pip install -e ".[train,test]"
python3 -m unittest discover -s tests -v

python3 -m bigbabytalk family-receipt --steps 850 --schedule-steps 850 --batch 24 --bpe-vocab 512
python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy

python3 experiments/train_and_chat.py --corpus plays --preset large --minutes 20
python3 experiments/train_and_chat.py --corpus oasst2 --preset large --minutes 12
python3 experiments/train_and_chat.py --corpus simplewiki --preset max --minutes 120

python3 -m bigbabytalk compile-metal --model bpe --rung A0 --out artifacts/metal/bpe_a0.metal
python3 experiments/ablate_sel.py --model bpe --mode singles
```
