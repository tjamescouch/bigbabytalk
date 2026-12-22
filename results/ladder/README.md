# Scaling across `2.23 GB` TinyStories (Ladder A)

[babytalk](https://github.com/tjamescouch/babytalk)'s 1-layer `talk` (`34,112`
weights, `16` characters of context, `255 KB` of stories) scores **`1.4970`
nats/char**. Ladder A ([`docs/PLAN.md`](../../docs/PLAN.md)) scales that same
one-page [`models/bpe.sel`](../../models/bpe.sel) and
[`models/char.sel`](../../models/char.sel) architecture across all **`2.23 GB`
(`2.19 billion` training characters, `2.72 million` stories)** of
[TinyStories](https://arxiv.org/abs/2305.07759) on Apple Silicon Metal.

```math
\hat\theta \;=\; \arg\min_{\theta}\ \mathbb{E}_{(x,\,y) \sim D_{\mathrm{tr}}}\ \frac{1}{L}\sum_{i=0}^{L-1} \mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\; y_i\big),
\qquad
L(N) \;=\; E_\infty + A\,N^{-\alpha}
```

```sh
python3 experiments/fetch_tinystories.py --full
python3 -m bigbabytalk prepare --corpus ~/.cache/sel/TinyStoriesV2-GPT4-train.txt --out artifacts/ts_bpe_full --model bpe --bpe-vocab 4096
python3 -m bigbabytalk train --rung A2_5M --model bpe --shards artifacts/ts_bpe_full --out checkpoints/A2_5M_bpe
python3 -m bigbabytalk verify --ckpt checkpoints/A2_5M_bpe --shards artifacts/ts_bpe_full
python3 experiments/plot_results_gallery.py
```

<img src="a2_prelim.png" width="880" alt="Preliminary Ladder A Rung A2 single-pass 2.20B-character descent and two-anchor scaling envelope on leak-filtered 2.23 GB TinyStories">

## Full Ladder A scoreboard (`float64` NumPy referee)

Before sharding, all `297` stories shipped in `babytalk/corpus.txt` are hashed
by normalized SHA-256 and dropped (`86` exact duplicates removed from the
`2.23 GB` file), and a contiguous `524,288`-character evaluation tail is held
out. Classical add-$\alpha$ smoothed `1..4`-gram character tables are counted
over all `2.19B` training characters on the exact same split:

| Rung & program | Params $N$ | Vocab $V$ | Chars / tok | Context (chars) | Train chars read | Held-out full ($\mathrm{nats/c}$) | Strided tail ($\mathrm{nats/c}$) | Tail ($\mathrm{bpc}$) | Max shared LCS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-gram (`mumble`, full `2.19B` tr) | 216 | 216 | 1.00 | 1 | `2.19B` | 3.0583 | 3.0583 | 4.4122 | — |
| 2-gram (`parrot`, full `2.19B` tr) | 46,656 | 216 | 1.00 | 1 | `2.19B` | 2.2842 | 2.2842 | 3.2954 | — |
| 3-gram smoothed counts | — | 216 | 1.00 | 2 | `2.19B` | 1.6523 | 1.6523 | 2.3838 | — |
| `babytalk` 1-layer `talk` (`255 KB`) | 34,112 | 65 | 1.00 | 16 | `0.23M` | 1.4970 | — | 2.1597 | — |
| 4-gram smoothed counts | — | 216 | 1.00 | 3 | `2.19B` | 1.2524 | 1.2524 | 1.8069 | — |
| **A0 · `char.sel`** (`L=128`) | 1,437,504 | 216 | 1.00 | 128 | `17.2M` | 0.9806 | **0.9629** | **1.3892** | `< 48c` |
| **A0 · `bpe.sel`** (`L=128`) | 2,927,424 | 4,096 | 3.94 | 505 | `17.2M` | 0.8558 | **0.8326** | **1.2012** | `< 48c` |
| **A1 · `char.sel`** (`L=128` winner) | 1,437,504 | 216 | 1.00 | 128 | `110.0M` | 0.7684 | **0.7170** | **1.0344** | `< 48c` |
| **A1 · `bpe.sel`** (`L=128` winner) | 2,927,424 | 4,096 | 3.94 | 505 | `110.0M` | 0.5760 | **0.5542** | **0.7996** | `< 48c` |
| **A2 · `bpe.sel` (`A2_1M4`, 1 pass)** | 2,927,424 | 4,096 | 3.94 | 505 | `2,200.0M` | 0.4390 | **0.4055** | **0.5850** | `46c` (`18.8%` novel 16-g) |
| **A2 · `bpe.sel` (`A2_5M`, 1 pass)** | **6,856,192** | **4,096** | **3.94** | **505** | **`2,200.0M`** | **0.3977** | **0.3599** | **0.5193** | **`43c`** (`26.0%` novel 16-g) |
| *A2 · `bpe.sel` (`A2_20M`, live @ 25%)* | *23,012,864* | *4,096* | *3.94* | *505* | *`550.2M / 2,200M`* | *0.4342* | *`0.3947` (`pred ~0.32`)* | *`0.5694`* | *running* |
| *A2 · `bpe.sel` (`A2_80M`, queued)* | *84,288,768* | *4,096* | *3.94* | *505* | *`2,200.0M`* | *queued* | *`pred 0.281–0.301`* | *`pred 0.41–0.43`* | *queued* |

## 1. Rung `A0`: beating 4-gram counts in `17.2M` characters

On `17.2M` streamed characters (`< 1%` of TinyStories), both `char.sel`
(`0.9629 nats/char`) and `bpe.sel` (`0.8326 nats/char`) clear the full-corpus
`2.19B`-character 4-gram count ceiling (`1.2524 nats/char`) cleanly:

<img src="a0_progress.png" width="860" alt="Ladder A Rung A0 training progress crossing classical n-gram baselines">

## 2. Rung `A1`: why fixed-compute sweeps pick `L = 128` (`505` characters)

Rung `A1` sweeps $L \in \{128, 256, 512, 1024\}$ tokens at a fixed `110M`-character
budget across both tokenizers:

<img src="ladder.png" width="860" alt="Ladder A Rung A1 context-window sweep across L = 128, 256, 512, 1024 on leak-filtered 2.23 GB TinyStories">

| Model (`110M` chars) | `L = 128` | `L = 256` | `L = 512` | `L = 1024` | `judge_a1` pick |
| --- | ---: | ---: | ---: | ---: | --- |
| `models/char.sel` ($1.00\ \mathrm{ch/tok}$) | **0.7170** | 0.7600 | 0.8549 | 1.0041 | **`L = 128`** (`1.034 bpc`) |
| `models/bpe.sel` ($3.94\ \mathrm{ch/tok}$) | **0.5542** | 0.6356 | 0.7489 | 0.7968 | **`L = 128`** (`0.800 bpc`) |

At fixed characters read ($\text{chars/step} \approx 3.94 \cdot B \cdot L$),
doubling $L$ halves the number of Adam updates. Because `128` BPE tokens already
span **`505` characters** (more than half an average `900`-character TinyStory),
keeping `4x` as many gradient steps as `L = 512` wins decisively on both models.

## 3. Rung `A2` *(preliminary)*: single-pass scaling across `2.20B` characters

Rung `A2` locks in `A1`'s winning `L = 128` (`505` characters) and reads the
entire `2.23 GB` corpus **exactly once** (`34,058` steps at $B = 128$,
`558.0M` subword tokens = `2.20B` characters, `64.6k` chars/step) across four
pre-registered model capacities ($N \in \{2.93\mathrm{M},\, 6.86\mathrm{M},\, 23.01\mathrm{M},\, 84.29\mathrm{M}\}$)
compiled directly from unmodified [`models/bpe.sel`](../../models/bpe.sel) via
`sel2metal` (`<metal_simdgroup_matrix>` register-tiled GEMM + disjoint
live-range `MTLBuffer` arena reuse).

| Rung (`models/bpe.sel`, `L = 128`) | Geometry $(d_m,\, N_H,\, d_h,\, N_L)$ | Params $N$ | M3 Ultra step | `@ 550M c` (`25%`) | `@ 1.10B c` (`50%`) | `@ 1.65B c` (`75%`) | `@ 2.20B c` (`float64` ref) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`A2_1M4`** *(done)* | `(192, 4, 768, 4)` | `2,927,424` | `102.4 ms` | `0.4680` | `0.4354` | `0.4158` | **`0.4055` (`0.5850 bpc`)** |
| **`A2_5M`** *(done)* | `(320, 5, 1280, 5)` | `6,856,192` | `230.1 ms` | `0.4307` | `0.3918` | `0.3712` | **`0.3599` (`0.5193 bpc`)** |
| *`A2_20M` (running)* | `(512, 8, 2048, 6)` | `23,012,864` | `471.0 ms` | **`0.3947`** | *running* | *running* | *`pred 0.314–0.322`* |
| *`A2_80M` (queued)* | `(896, 14, 3584, 8)` | `84,288,768` | *`~1.14 s`* | *queued* | *queued* | *queued* | *`pred 0.281–0.301`* |

Three preliminary findings are already locked in:

1. **Streaming fresh stories (`-0.4271 nats/char` at fixed $N = 2.93\mathrm{M}$):**
   holding [`models/bpe.sel`](../../models/bpe.sel) fixed at `2,927,424` weights
   and expanding single-pass exposure `128x` (`A0` `17.2M` $\to$ `A1` `110M` $\to$
   `A2_1M4` `2,200M` chars) lowers strided-tail loss `0.8326 -> 0.5542 -> 0.4055 nats/char`
   (`0.5850 bpc`), crossing below Shannon's `~0.60 bpc` (`0.4159 nats/char`)
   unrestricted-English bound because TinyStories restricts diction to
   preschool-level vocabulary and story arcs.
2. **Capacity lowers loss *and* verbatim overlap simultaneously:** scaling
   `2.34x` to **`A2_5M` (`6,856,192` weights)** beats `A2_1M4`'s full-pass score
   after just `0.82B` characters (`2.7x` less text) and finishes at
   **`0.3599 nats/char` (`0.5193 bpc`)**, while longest shared substring across
   all `2.19B` training characters *shrinks* from `46` to `43` characters and
   novel 16-grams *climb* from `18.8%` to `26.0%`. At the `25%`-pass mark
   (`550.2M` chars), live **`A2_20M` (`23,012,864` weights)** already reaches
   **`0.3947 nats/char` (`0.5694 bpc`)** — `-0.0360 nats/char` ahead of `A2_5M`
   at the identical character count and `-0.0108 nats/char` below `A2_1M4`'s
   full `2.20B`-character endpoint using `4x` less data.
3. **Two-anchor pre-registered prediction band for `judge_a2`:** anchoring
   $L(N) = E_\infty + A\,N^{-\alpha}$ through `(2.93M, 0.4055)` and
   `(6.86M, 0.3599)` across $E_\infty \in [0.22, 0.28]\ \mathrm{nats/char}$
   (`0.317–0.404 bpc`, corresponding to $\alpha \in [0.331, 0.530]$) brackets
   `A2_20M` (`23.01M`) to **`0.314–0.322 nats/char` (`0.453–0.465 bpc`)** and
   `A2_80M` (`84.29M`) to **`0.281–0.301 nats/char` (`0.405–0.435 bpc`)**.
   Completing `A2_20M` and `A2_80M` will replace this two-anchor envelope with
   the unconstrained 4-point nonlinear `judge_a2` fit of $(E_\infty,\, A,\, \alpha)$.

Matched-seed (`seed = 0`, $T = 0.8$) continuations of `"Once upon a time, "` on
the finished 1-pass checkpoints:

- **`A2_1M4` (`0.4055 nats/c`, `LCS = 46c`, `18.8%` novel 16-grams, `sha256 = 279d4e609efe8417...`):**
  > *"Once upon a time, Yeaa saw an elderly man who lived there, watching. He was living in a small house and very quiet place. Everywhere she went, people would look at him. One day, a little girl named Daisy wanted to help him. She decided t..."*
- **`A2_5M` (`0.3599 nats/c`, `LCS = 43c`, `26.0%` novel 16-grams, `sha256 = 5a11398884b8c2cf...`):**
  > *"Once upon a time, Quacky saw an elephant walking by his door. He was scared, but he was brave, so he walked over to keep nearby. Quacky asked, "Where are you going, little one?" The elephant replied, "I am going to find some animal to ea..."*

## The checks

- **SHA-256 leak filter:** verified by unit test and recorded in shard metadata
  (`86` `babytalk/corpus.txt` stories excluded before BPE training or sharding).
- **Independent `float64` NumPy forward pass:** `2,081` strided evaluation
  windows (`524,288` chars) re-evaluated in pure NumPy within `< 3e-7 nats/char`
  of Metal `f32`.
- **Full-stream `2.19B`-character anti-parrot audit:** exact longest common
  substring and 16-gram novelty scanned across the entire `2.19B`-character
  training stream (`is_parrot = False` on every rung).
