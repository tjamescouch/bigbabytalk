# bigbabytalk

[babytalk](https://github.com/tjamescouch/babytalk)'s `talk` has one layer,
sixteen characters of context, and `255 KB` of stories; it scores **`1.497` nats
per character**. `bigbabytalk` asks how far that same idea goes: a transformer
whose entire definition is an `@` (`argmin`) you can read on one page of
[Selection Calculus (`sel`)](https://github.com/tjamescouch/sel), compiled
straight to Apple Silicon Metal compute shaders by
[`sel2metal`](https://github.com/tjamescouch/sel2metal) across all **`2.23 GB`
(`2.19 billion` characters, `2.72 million` stories)** of
[TinyStories](https://arxiv.org/abs/2305.07759)—and then out onto 100%-human
dialogue—without adding a single device, autograd, or kernel line to the model.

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
fit via adam(0.001, 1000) batch 64 warmup 100 decay cosine measure 1024
```

Soft selection `%[j; t] s[j]` weights index $j$ by $\exp(-s_j / t)$, so
`M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)` removes future positions without a
built-in causal mask primitive.

To put raw character models ([`models/char.sel`](models/char.sel)), byte-level
BPE subword models ([`models/bpe.sel`](models/bpe.sel)), and classical
$n$-gram tables on one honest scale, every model is measured in **nats per
character** ($\mathrm{bpc} = \ell / \ln 2$). Because canonical BPE maps each
string injectively into one token sequence of total length
$\sum_i \mathrm{Clen}[y_i]$, two extra lines inside `bpe.sel` turn subword
cross-entropy into an exact upper bound on character negative log-likelihood:

```sel
tail_chars = E[(x, y) ~ Dte] +[i: L2..L-1] Clen[y[i]]
tail_loss  = (E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i])) / tail_chars
```

## The climb on `2.23 GB` TinyStories (Ladder A)

After dropping the `297` stories shipped in `babytalk/corpus.txt` by SHA-256
hash (`86` exact duplicates removed from the `2.23 GB` train file) and holding
out `524,288` untouched characters, every checkpoint is re-scored by an
independent `float64` NumPy forward pass (`|Metal - NumPy| < 3e-7 nats/char`)
alongside smoothed `1..4`-gram character tables counted over all `2.19B`
training characters:

| Rung & program | Params $N$ | Vocab $V$ | Chars / tok | Context (chars) | Train chars read | Held-out full ($\mathrm{nats/c}$) | Strided tail ($\mathrm{nats/c}$) | Tail ($\mathrm{bpc}$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-gram (`mumble`, full `2.19B` tr) | 216 | 216 | 1.00 | 1 | `2.19B` | 3.0583 | 3.0583 | 4.4122 |
| 2-gram (`parrot`, full `2.19B` tr) | 46,656 | 216 | 1.00 | 1 | `2.19B` | 2.2842 | 2.2842 | 3.2954 |
| 3-gram smoothed counts | — | 216 | 1.00 | 2 | `2.19B` | 1.6523 | 1.6523 | 2.3838 |
| `babytalk` 1-layer `talk` (`255 KB`) | 34,112 | 65 | 1.00 | 16 | `0.23M` | 1.4970 | — | 2.1597 |
| 4-gram smoothed counts | — | 216 | 1.00 | 3 | `2.19B` | 1.2524 | 1.2524 | 1.8069 |
| **A0 · `char.sel`** (`L=128`) | 1,437,504 | 216 | 1.00 | 128 | `17.2M` | 0.9806 | **0.9629** | **1.3892** |
| **A0 · `bpe.sel`** (`L=128`) | 2,927,424 | 4,096 | 3.94 | 505 | `17.2M` | 0.8558 | **0.8326** | **1.2012** |
| **A1 · `char.sel`** (`L=128` winner) | 1,437,504 | 216 | 1.00 | 128 | `110.0M` | 0.7684 | **0.7170** | **1.0344** |
| **A1 · `bpe.sel`** (`L=128` winner) | 2,927,424 | 4,096 | 3.94 | 505 | `110.0M` | 0.5760 | **0.5542** | **0.7996** |
| **A2 · `bpe.sel` (`A2_1M4`, 1 pass)** | **2,927,424** | **4,096** | **3.94** | **505** | **`2,200.0M`** | **0.4390** | **0.4055** | **0.5850** |
| *A2 · `bpe.sel` (`5M`, `20M`, `80M`)* | *6.86M–84.3M* | *4,096* | *3.94* | *505* | *`2,200.0M`* | *running* | *running* | *running* |

### 1. Cutting the character tax (`char.sel` vs. `bpe.sel`)

Even on `babytalk`'s tiny `255 KB` corpus at identical optimizer steps and
attention FLOPs (`850` steps, $B = 24, L = 64$), packing $2.41\text{--}3.94$
characters into each subword lets [`models/bpe.sel`](models/bpe.sel) look
nearly four times farther back per attention operation while spending its
capacity on story structure rather than relearning English spelling:

<img src="figures/family_char_vs_bpe.png" width="880" alt="Head-to-head comparison of models/char.sel vs models/bpe.sel at equal steps and attention FLOPs">

### 2. Picking the context window (Rung `A1`, `110M` characters)

Rung `A1` sweeps $L \in \{128, 256, 512, 1024\}$ tokens at fixed `110M`-character
compute across both tokenizers ([`docs/PLAN.md`](docs/PLAN.md)):

<img src="figures/ladder_a_a1_context_sweep.png" width="880" alt="Ladder A Rung A1 context sweep across L = 128, 256, 512, 1024 for char.sel and bpe.sel on full 2.23 GB TinyStories">

| Model (`110M` chars) | `L = 128` | `L = 256` | `L = 512` | `L = 1024` | `judge_a1` pick |
| --- | ---: | ---: | ---: | ---: | --- |
| `models/char.sel` ($1.00\ \mathrm{ch/tok}$) | **0.7170** | 0.7600 | 0.8549 | 1.0041 | **`L = 128`** (`1.034 bpc`) |
| `models/bpe.sel` ($3.94\ \mathrm{ch/tok}$) | **0.5542** | 0.6356 | 0.7489 | 0.7968 | **`L = 128`** (`0.800 bpc`) |

Under a fixed character budget, doubling $L$ halves the number of gradient steps
($\text{tokens/step} = B \cdot L$). Both models unanimously select **`L = 128`**:
for `bpe.sel`, `128` tokens already cover **`505` characters** (more than half an
average `900`-character TinyStory) while keeping four times the optimizer updates
of `L = 512`.

### 3. Scaling across all `2.20B` characters (Rung `A2`, preliminary)

Reading the full `2.23 GB` corpus once at `L = 128` (`34,058` steps at $B = 128$)
already pushes the smallest `A2` model (`A2_1M4`, `2.93M` weights) down to
**`0.4055 nats/char` (`0.5850 bits/char`)**—below Shannon's `0.60 bpc` lower
bound for general English, with a maximum verbatim overlap of `46` characters
across all `2.19B` training characters (`parrot = False`). Larger `A2` rungs
(`6.86M`, `23.01M`, `84.29M` weights) are actively running on the M3 Ultra to
fit TinyStories' empirical entropy floor $L(N) = E_\infty + A\,N^{-\alpha}$ in a
follow-up update.

## Prototyping in `.sel` on Metal

Because `sel2metal` lowers arbitrary Selection Calculus expressions directly to
fused Metal kernels, trying published transformer ideas (`ALiBi`, `RMSNorm`,
$\mathrm{ReLU}^2$, `SwiGLU`, `QK-Norm`, tied `codec` heads, piecewise `>>` WSD
schedules) edits only the `.sel` math—zero compiler or autodiff code changes:

```sel
slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)
alibi[h, i, j]    = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])
rms(x)            = x / sqrt(mean(x * x) + 1e-5)
silu(u)           = u * sigmoid(u)

ffn(dm, dhg) ? Wg[dhg, dm], bg[dhg], Wu[dhg, dm], bu[dhg], W2[dm, dhg], b2[dm] =
  map(\x. (\nx. x + W2 (silu(Wg nx + bg) * (Wu nx + bu)) + b2) (rms(x)))
```

<img src="figures/sel_prototyping_preliminary.png" width="880" alt="Prototyping 12 published transformer variants in Selection Calculus on Apple Silicon Metal">

Across 55 deterministic M3 Ultra runs (`~3.7 s` per 850-step `tiny` run), WSD
schedule tuning accounts for `-0.193 nats/char` on subword BPE while
`ALiBi + RMSNorm + SwiGLU` (`r2_08`) cuts raw-character held-out loss by a
further **`-0.065 nats/char`** using `3,796` fewer weights. Full 3-seed tables
live in [`docs/PROTOTYPING.md`](docs/PROTOTYPING.md).

## Beyond stories: repetition vs. fresh text, and human dialogue

### 1. Why fresh stories beat 45 epochs (`2.17M` weights, 1 hour on M3 Ultra)

Training `r2_08` (`2.17M` weights) for one hour on the `22.5 MB` TinyStories
validation slice (`45.2` passes) versus a `400 MB` training slice (`2.41` passes)
shows multi-epoch saturation directly: both runs track for `14` minutes, then
the `22.5 MB` run stalls at `0.4793 nats/char` while fresh stories carry the
same model down to **`0.4235 nats/char`** (`0.611 bpc`). Scoring its generated
stories against an **unseen** `21.5M`-character split yields the exact same
`68`-character longest substring match as against its training split—at `0.61 bpc`
the model is sampling GPT-4's stock TinyStories clauses rather than replaying
memorized training stories (full greedy LZ77 provenance traces in
[`docs/PROVENANCE.md`](docs/PROVENANCE.md)).

<img src="figures/chat_r2_08_curve.png" width="860" alt="1-hour M3 Ultra training curves comparing 45.2 passes on 22.5 MB against 2.41 passes on 400 MB">

### 2. Moving to 100%-human dialogue (`oasst2` & `simplewiki`, up to `70.04M` weights)

Real human writing has more than twice the per-character entropy of synthetic
children's stories. Kept strictly separate from TinyStories, `train_and_chat.py`
activates `User:` / `Baby:` dialogue SFT, chat REPL framing, and optional
continual Predictive-Sentiment GRPO ([`models/grpo.sel`](models/grpo.sel))
**only** on native human dialogue corpora:

| Human dialogue run (`r2_08` on M3 Ultra) | Params $N$ | Corpus (`Apache-2.0` / `CC-BY-SA`) | Train chars | Best held-out `val` ($\mathrm{nats/c}$) | Untouched `test` ($\mathrm{nats/c}$ / $\mathrm{bpc}$) | Max `>= 48c` verbatim |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `--corpus oasst2 --preset large` (`11 min`, `8.1x`) | 4,201,816 | `OpenAssistant/oasst2` (`4,768` trees) | `15.4M` | **1.0049** (`1.450 bpc`) | — | **0%** (max `38c`) |
| `--corpus simplewiki --preset max` (`2 hr`, `0.40` tok/$N$) | 70,036,224 | `SimpleWiki` + `Dolly-15k` + `oasst2` | `~445M` | **0.9889** (`chat_val 0.9966`) | **1.0283** / **1.4835** | **0%** |

<img src="figures/chat_r2_08_oasst2_curve.png" width="860" alt="Training and multi-epoch overfitting curve on 100% human OpenAssistant OASST2">

## Closing the loop: down to silicon

[`models/taught.sel`](models/taught.sel) distills a multi-layer teacher back
into `babytalk`'s exact 34,112-weight 1-layer student geometry
($L = 16, d_m = 64, d_k = 32, d_h = 128$) via `0.5 xent + 0.5 soft_xent`, so
exported Q5.11 weights run byte-for-byte on `babytalk`'s synthesized Verilog FSM
(`talk_lm.v`) with zero RTL changes. See [`models/README.md`](models/README.md)
for all four `.sel` programs, [`experiments/README.md`](experiments/README.md)
for sweep and REPL harnesses, and [`docs/`](docs/) for
[`PLAN.md`](docs/PLAN.md), [`PROTOTYPING.md`](docs/PROTOTYPING.md),
[`PROVENANCE.md`](docs/PROVENANCE.md), and [`DATA_LOADERS.md`](docs/DATA_LOADERS.md).

## What is checked

- **Clean held-out text:** all `297` stories from `babytalk/corpus.txt` are hashed and dropped before sharding TinyStories.
- **Independent `float64` forward pass:** pure NumPy (`bigbabytalk/reference.py`) re-evaluates every saved checkpoint within `< 3e-7 nats/char` of Metal `f32` (`< 2e-14` against `metal-df64`).
- **No parrots:** every Ladder A verify step reports exact longest shared character runs and `16`-gram novelty across all `2.19B` training characters.
- **Zero redistributed data:** third-party text, BPE vocabularies, binary shards, and `.npz` checkpoints are gitignored and built locally in `~/.cache/sel/` and `artifacts/`.

## Run it

```sh
pip install -e ".[train,test]"
python3 -m unittest discover -s tests -v

python3 -m bigbabytalk family-receipt --steps 850 --schedule-steps 850 --batch 24 --bpe-vocab 512
python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy

python3 experiments/train_and_chat.py --corpus train --max-mb 400 --minutes 60
python3 experiments/train_and_chat.py --corpus oasst2 --preset large --minutes 12
python3 experiments/train_and_chat.py --corpus simplewiki --preset max --minutes 120

python3 -m bigbabytalk compile-metal --model bpe --rung A0 --out artifacts/metal/bpe_a0.metal
```
