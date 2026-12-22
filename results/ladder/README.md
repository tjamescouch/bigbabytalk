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
python3 -m bigbabytalk train --rung A0 --model bpe --shards artifacts/ts_bpe_full --out checkpoints/A0_bpe
python3 -m bigbabytalk verify --ckpt checkpoints/A0_bpe --shards artifacts/ts_bpe_full
```

<img src="ladder.png" width="880" alt="Ladder A Rung A1 context-window sweep across L = 128, 256, 512, 1024 on leak-filtered 2.23 GB TinyStories">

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
| *A2 · `bpe.sel` (`A2_20M`, `A2_80M`)* | *23.0M–84.3M* | *4,096* | *3.94* | *505* | *`2,200.0M`* | *in progress* | *in progress* | *in progress* | *—* |

## 1. Rung `A0`: beating 4-gram counts in `17.2M` characters

On `17.2M` streamed characters (`< 1%` of TinyStories), both `char.sel`
(`0.9629 nats/char`) and `bpe.sel` (`0.8326 nats/char`) clear the full-corpus
`2.19B`-character 4-gram count ceiling (`1.2524 nats/char`) cleanly:

<img src="a0_progress.png" width="860" alt="Ladder A Rung A0 training progress crossing classical n-gram baselines">

## 2. Rung `A1`: why fixed-compute sweeps pick `L = 128` (`505` characters)

Rung `A1` sweeps $L \in \{128, 256, 512, 1024\}$ tokens at a fixed `110M`-character
budget across both tokenizers:

| Model (`110M` chars) | `L = 128` | `L = 256` | `L = 512` | `L = 1024` | `judge_a1` pick |
| --- | ---: | ---: | ---: | ---: | --- |
| `models/char.sel` ($1.00\ \mathrm{ch/tok}$) | **0.7170** | 0.7600 | 0.8549 | 1.0041 | **`L = 128`** (`1.034 bpc`) |
| `models/bpe.sel` ($3.94\ \mathrm{ch/tok}$) | **0.5542** | 0.6356 | 0.7489 | 0.7968 | **`L = 128`** (`0.800 bpc`) |

At fixed characters read ($\text{chars/step} \approx 3.94 \cdot B \cdot L$),
doubling $L$ halves the number of Adam updates. Because `128` BPE tokens already
span **`505` characters** (more than half an average `900`-character TinyStory),
keeping `4x` as many gradient steps as `L = 512` wins decisively on both models.

## 3. Rung `A2`: single-pass scaling across `2.20B` characters

Reading the entire `2.23 GB` corpus once at `L = 128` (`34,058` steps at
$B = 128$, `558M` subword tokens = `2.20B` characters):

- **`A2_1M4` (`2,927,424` weights, `58 min` on M3 Ultra):** drops strided-tail
  loss from `A1`'s `0.5542` down to **`0.4055 nats/char` (`0.5850 bpc`)** —
  already below Shannon's `~0.60 bpc` estimate for unrestricted English,
  reflecting TinyStories' restricted toddler-level vocabulary and narrative
  templates (`longest_shared_char_lcs = 46`, `is_parrot = False`).
- **`A2_5M` (`6,856,192` weights, `131 min` on M3 Ultra):** drops a further
  `-0.0456 nats/char` to **`0.3599 nats/char` (`0.5193 bpc`)**, while its longest
  shared verbatim substring against all `2.19B` training characters *shrinks* to
  `43` characters and novel 16-grams rise from `18.8%` to `26.0%`.

<img src="plan.png" width="820" alt="Ladder A planned A2-A4 scaling curve toward the empirical TinyStories entropy floor">

## The checks

- **SHA-256 leak filter:** verified by unit test and recorded in shard metadata
  (`86` `babytalk/corpus.txt` stories excluded before BPE training or sharding).
- **Independent `float64` NumPy forward pass:** `2,081` strided evaluation
  windows (`524,288` chars) re-evaluated in pure NumPy within `< 3e-7 nats/char`
  of Metal `f32`.
- **Full-stream `2.19B`-character anti-parrot audit:** exact longest common
  substring and 16-gram novelty scanned across the entire `2.19B`-character
  training stream (`is_parrot = False` on every rung).
