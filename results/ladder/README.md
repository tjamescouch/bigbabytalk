# Scaling on `2.23 GB` TinyStories (Ladder A)

In one pass over `2.20 billion` TinyStories characters on Apple Silicon Metal,
held-out strided-tail loss drops monotonically across four sizes of unmodified
[`src/models/bpe.sel`](../../src/models/bpe.sel) (`2.93M` to `84.29M` total weights at
$L = 128$, `~505` characters) from `0.406` down to **`0.295` nats/char** (`0.425`
bits/char)—and **`0.294` nats/char** on the separate official
`TinyStoriesV2-GPT4-valid` file—beating a full-corpus `2.19B`-character 4-gram
table (`1.252` nats/char) by nearly a full nat per character. Across parameter-counting
conventions (total vs. non-embedding core weights) and holdout noise, the
implied single-pass `L = 128` asymptote sits around **`0.21–0.28` nats/char**
(`~0.30–0.40` bpc), while 4-pass Rungs `A3`/`A4` are running to separate
capacity from single-pass data starvation.

```math
\hat\theta \;=\; \arg\min_{\theta}\ \mathbb{E}_{(x,\,y) \sim D_{\mathrm{tr}}}\ \frac{1}{L}\sum_{i=0}^{L-1} \mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\; y_i\big),
\qquad
L(N) \;=\; E_\infty + A\,N^{-\alpha}
```

<img src="a2_prelim.png" width="880" alt="Ladder A Rung A2 single-pass 2.20B-character trajectories across all 4 sizes and E_inf ~ 0.21-0.28 band on 2.23 GB TinyStories">

## Scoreboard (`float64` NumPy referee, single runs)

Before sharding (`bigbabytalk.corpus.prepare_sharded_corpus`), all `297` stories
from `babytalk/corpus.txt` are hashed and dropped (`86` matches removed from the
`2.23 GB` train file), and a contiguous `524,288`-character tail (`650` whole
stories; **zero** exact SHA-256 story duplicates in the `2,716,759` training
stories) is held out.

**Why two loss columns (`strided tail` vs. `full window`):** evaluation slides a
`128`-token window by `stride = L2 = 64` (`2,081` windows for BPE, `8,190` for
`char`). **Strided tail** (`bigbabytalk.reference.char_tail_loss`) scores only
the second half (`positions 64..127`) of each window, tiling the holdout stream
once so every scored token has at least `64` tokens (`~250` chars) of causal
context—whereas **full window** (`positions 0..127`) is `0.03–0.04` nats/char
higher because early positions (`0, 1, 2, ...`) predict cold from zero context
and interior tokens are scored twice. Single-window intervals below reflect
**holdout text variation** (`2,000`-draw moving-block bootstrap), not training-seed
variance (`seed = 0` single run per neural row):

| Rung & program | Total / core $N$ | Context | Train chars (`tok/N`) | Strided tail `[95% CI]` ($\mathrm{nats/c}$) | Full window ($\mathrm{nats/c}$) | Official `valid` tail ($\mathrm{nats/c}$) | Tail ($\mathrm{bpc}$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-gram (`mumble`) | 216 | 1 c | `2.19B` | `3.058` | `3.058` | — | 4.412 |
| 2-gram (`parrot`) | 46,656 | 1 c | `2.19B` | `2.284` | `2.284` | — | 3.295 |
| 3-gram smoothed counts | — | 2 c | `2.19B` | `1.652` | `1.652` | — | 2.384 |
| `babytalk` 1-layer `talk` | 34,112 | 16 c | `0.23M` | — | `1.497` *(hist.)* | — | 2.160 |
| 4-gram smoothed counts | — | 3 c | `2.19B` | `1.252` | `1.252` | — | 1.807 |
| A0 · `char.sel` (`L=128`) | `1.44M` / `1.35M` | 128 c | `17.2M` (`12.0`) | `0.924 [0.916, 0.931]` | `0.960` | — | 1.332 |
| A0 · `bpe.sel` (`L=128`) | `2.93M` / `1.35M` | 505 c | `17.2M` (`1.5`) | `0.833 [0.825, 0.841]` | `0.842` | — | 1.202 |
| A1 · `char.sel` (`L=128`) | `1.44M` / `1.35M` | 128 c | `110.0M` (`76.5`) | `0.717 [0.710, 0.724]` | `0.768` | — | 1.034 |
| A1 · `bpe.sel` (`L=128`) | `2.93M` / `1.35M` | 505 c | `110.0M` (`9.5`) | `0.554 [0.547, 0.561]` | `0.576` | — | 0.800 |
| A2 · `A2_1M4` (`bpe.sel`, 1 pass) | `2.93M` / `1.35M` | 505 c | `2.20B` (`191`) | `0.406 [0.399, 0.412]` | `0.439` | `0.403 [0.396, 0.410]` | 0.585 |
| A2 · `A2_5M` (`bpe.sel`, 1 pass) | `6.86M` / `4.76M` | 505 c | `2.20B` (`81`) | `0.360 [0.354, 0.367]` | `0.398` | `0.359 [0.353, 0.365]` | 0.519 |
| A2 · `A2_20M` (`bpe.sel`, 1 pass) | `23.01M` / `19.34M` | 505 c | `2.20B` (`24`) | `0.323 [0.317, 0.329]` | `0.363` | `0.322 [0.316, 0.328]` | 0.466 |
| A2 · `A2_80M` (`bpe.sel`, 1 pass) | `84.29M` / `78.00M` | 505 c | `2.20B` (`6.6`) | `0.295 [0.289, 0.301]` | `0.337` | `0.294 [0.289, 0.300]` | 0.425 |
| *A2 · `A2_80M` (NVIDIA CUDA cross-check, live @ 41.7%)* | *`84.29M` / `78.00M`* | *505 c* | *`917.3M / 2.20B` (`B=64`, `cuda-tc`)* | *`0.327` (`step 28,400`, Gate `±0.006`)* | *`0.375`* | *pending* | *`0.472`* |
| **A3 · `A3_40M` (`bpe.sel`, 4 passes)** | `44.63M` / `39.92M` | 505 c | `8.80B` (`50.0`) | **`0.305 [0.299, 0.312]`** | `0.346` | — | **0.441** |

- **Paired per-window differences across `A2`:** because all four models score
  the exact same `2,081` holdout windows, their per-story difficulty cancels in
  paired differences (`bigbabytalk.reference.bootstrap_char_loss_interval` on
  $\Delta \text{nats}_w$):
  - `A2_1M4 - A2_5M` = **`+0.0456 [+0.0443, +0.0468]`** nats/char
  - `A2_5M - A2_20M` = **`+0.0367 [+0.0355, +0.0380]`** nats/char
  - `A2_20M - A2_80M` = **`+0.0285 [+0.0274, +0.0297]`** nats/char (total drop `A2_1M4 -> A2_80M`: **`+0.1108 [+0.1087, +0.1130]`** nats/char).
  Seed-to-seed training variance remains unmeasured (single seed per size; a
  3-seed replication at `A2_1M4` is ~3 hours on M3 Ultra and remains open).
- **External validation anchor (`TinyStoriesV2-GPT4-valid.txt`):** scoring the
  same four `A2` checkpoints on the first `524,288` leak-filtered characters
  (`2,075` strided windows) of the separate official validation release gives
  `0.403`, `0.359`, `0.322`, and **`0.294` nats/char**—within `0.001–0.003`
  nats/char of our internal tail holdout at every size.

```sh
python3 experiments/fetch_tinystories.py --full
python3 -m bigbabytalk prepare --input ~/.cache/sel/TinyStoriesV2-GPT4-train.txt --out artifacts/ts_bpe_full --model bpe --vocab-size 4096
python3 experiments/run_ladder_a2.py
python3 experiments/run_ladder_a3_a4.py
python3 experiments/plot_results_gallery.py
```

---

## 1. Rung `A0`: `17.2M` characters against `1..4`-gram tables

At `17.2M` characters read (`< 1%` of TinyStories), full-holdout `char.sel`
(`0.924 [0.916, 0.931]` nats/char) and `bpe.sel` (`0.833 [0.825, 0.841]`
nats/char) both drop below the full-corpus `2.19B`-character 4-gram count table
(`1.252` nats/char):

<img src="a0_progress.png" width="860" alt="Ladder A Rung A0 training progress crossing classical n-gram baselines">

## 2. Rung `A1`: fixed-character sweep selected optimizer steps, not optimal context

Rung `A1` (`bigbabytalk.rungs.judge_a1`) swept $L \in \{128, 256, 512, 1024\}$
tokens at a fixed `110M`-character budget across both tokenizers:

<img src="ladder.png" width="860" alt="Ladder A Rung A1 context-window sweep across L = 128, 256, 512, 1024 on leak-filtered 2.23 GB TinyStories">

| Model (`110M` chars, single run per cell, `[95% CI]`) | `L = 128` | `L = 256` | `L = 512` | `L = 1024` | `judge_a1` rule outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| `src/models/char.sel` ($1.00\ \mathrm{ch/tok}$) | `0.717 [0.710, 0.724]` | `0.760 [0.752, 0.768]` | `0.855 [0.847, 0.863]` | `1.004 [0.995, 1.014]` | `L = 128` (`3,357` steps) |
| `src/models/bpe.sel` ($3.94\ \mathrm{ch/tok}$) | `0.554 [0.547, 0.561]` | `0.636 [0.627, 0.644]` | `0.749 [0.740, 0.757]` | `0.797 [0.788, 0.806]` | `L = 128` (`3,406` steps) |

Our pre-run prediction expected longer windows to win; the sweep reversed it
because holding `chars_read = B * L * steps * chars_per_tok` fixed gave
`L = 256, 512, 1024` only **`1/2`, `1/4`, and `1/4` (`B = 32`) as many AdamW
updates** (`851` steps at `L = 1024` BPE, barely past the `500`-step warmup).
Thus **`A1` selected the most optimizer updates under a small data budget, not
the best context window**. We locked `L = 128` (`A1_SELECTED_CONTEXT_L`) across
`A2`–`A4` so the size and epoch sweeps hold window length constant, but because
TinyStories averages `~900` characters per story while `128` BPE tokens cover
`~505` characters, part of the `A2` residual loss is truncated story context. An
equal-step `L = 128` vs. `L = 256` control (`--context 256`) is required before
interpreting the `L = 128` plateau as a context-unbounded corpus floor.

## 3. Rung `A2`: single-pass scaling & why $E_\infty$ is `~0.21–0.28` (not a sharp `0.259`)

Rung `A2` reads the `2.23 GB` corpus once (`34,058` steps at $B = 128, L = 128$,
`558.0M` subword tokens = `2.20B` characters) on unmodified `src/models/bpe.sel`:

| Rung (`L = 128`, 1 pass) | Geometry $(d_m, d_k, N_H, d_h, N_L)$ | Total $N$ | Non-embed core $N - 2Vd_m$ | Embed share | M3 Ultra step | `@ 1.10B c` (`128`w) | `@ 2.20B c` (`2,081`w `[95% CI]`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A2_1M4` | `(192, 48, 4, 768, 3)` | `2,927,424` | `1,354,560` | `53.7%` | `102 ms` | `0.435` | `0.406 [0.399, 0.412]` (`0.585 bpc`) |
| `A2_5M` | `(256, 32, 8, 1024, 6)` | `6,856,192` | `4,759,040` | `30.6%` | `230 ms` | `0.392` | `0.360 [0.354, 0.367]` (`0.519 bpc`) |
| `A2_20M` | `(448, 56, 8, 1792, 8)` | `23,012,864` | `19,342,848` | `15.9%` | `510 ms` | `0.362` | `0.323 [0.317, 0.329]` (`0.466 bpc`) |
| `A2_80M` | `(768, 64, 12, 3072, 11)` | `84,288,768` | `77,997,312` | `7.5%` | `1,375 ms` | `0.329` | `0.295 [0.289, 0.301]` (`0.425 bpc`) |

`A2_80M` (`0.295`) landed `0.009` nats/char below the 3-point `df = 0`
interpolant's `0.304` projection and inside the earlier two-anchor band
(`0.281–0.301`). However, fitting a 3-parameter power law $E_\infty + A N^{-\alpha}$
to 4 points (`df = 1`) leaves $E_\infty$ sensitive to both **how $N$ is counted**
(untied `embed` + `out` tables $2 V d_m$ make up `53.7%` of `A2_1M4` vs. `7.5%`
of `A2_80M`) and small measurement perturbations:

| Parameter count convention $N$ | Fitted $E_\infty$ ($\mathrm{nats/c}$) | Fitted $E_\infty$ ($\mathrm{bpc}$) | Exponent $\alpha$ | 4-pt residual RMSE ($\mathrm{nats/c}$) |
| --- | ---: | ---: | ---: | ---: |
| Total weights ($N_{\text{total}}$, `judge_a2` default) | `0.259` | `0.374` | `0.41` | `0.0014` |
| Tied-table equivalent ($N_{\text{total}} - V d_m$) | `0.247` | `0.356` | `0.33` | `0.0010` |
| Non-embedding core ($N_{\text{total}} - 2 V d_m$, Kaplan convention) | `0.215` | `0.311` | `0.21` | `0.0004` |

Perturbing the four losses by $\sigma = 0.003$ nats/char (~half the holdout CI)
shifts the total-$N$ fit across **`0.206–0.282` nats/char** (95% Monte Carlo
interval). Moreover, `A2` is **not a pure capacity curve**: at one fixed pass,
`84.29M` sees only `6.6` tokens/weight (vs. `191` at `2.93M`) while peak learning
rate (`1e-3 -> 4e-4`), depth (`3 -> 11`), and width co-vary. We therefore report
the single-pass `L = 128` asymptote as **roughly `0.21–0.28` nats/char** rather
than a single three-decimal point estimate.

### Overlap & 16-gram novelty against real untouched holdout stories

On `20` untouched `240`-character slices drawn directly from the `650` held-out
stories and scanned against all `2.19B` training characters, **real held-out
TinyStories prose itself** has mean max shared substring **`79.1 ± 22.6`
characters** (range `42..123` chars) and **only `7.2 ± 8.5%` novel character
16-grams** (range `0.0%..32.9%`) because GPT-3.5/4 preschool phrasing repeats
heavily across `2.72M` stories. Against that corpus baseline, one sampled
`"Once upon a time, "` continuation (`240` chars, `seed = 0, T = 0.8`) per `A2`
checkpoint is *more* lexically varied (`18.8%–26.0%` novel 16-grams, `LCS = 40..46`
chars, `is_parrot = False`):

- **`A2_1M4` (`0.406 nats/c`, `LCS = 46c`, `18.8%` novel 16-g, `sha256 = 279d4e609efe8417...`):**
  > *"Once upon a time, Yeaa saw an elderly man who lived there, watching. He was living in a small house and very quiet place. Everywhere she went, people would look at him. One day, a little girl named Daisy wanted to help him. She decided t..."*
- **`A2_5M` (`0.360 nats/c`, `LCS = 43c`, `26.0%` novel 16-g, `sha256 = 5a11398884b8c2cf...`):**
  > *"Once upon a time, Quacky saw an elephant walking by his door. He was scared, but he was brave, so he walked over to keep nearby. Quacky asked, "Where are you going, little one?" The elephant replied, "I am going to find some animal to ea..."*
- **`A2_20M` (`0.323 nats/c`, `LCS = 41c`, `25.6%` novel 16-g, `sha256 = 81331fcfcfc8f2e9...`):**
  > *"Once upon a time, Yesterday, George decided to be naughty. He wanted to have a special gorilla. He asked George if he could serve him some lunch. George thought it was a funny idea, but he was firm. He asked the gorilla to make some nois..."*
- **`A2_80M` (`0.295 nats/c`, `LCS = 40c`, `23.3%` novel 16-g, `sha256 = 141f432aa8e3c770...`):**
  > *"Once upon a time, Yelle the monkey lived in a big jungle. One day, Yelle was very excited and asked her mom why she had to take a walk. Her mom said that if she could see the monkeys up close, it would take a few moments to appear. So, Ye..."*

## 4. Rungs `A3` & `A4`: multi-pass (`4.0` passes = `8.80B` chars at `L = 128`, in progress)

To relieve single-pass data starvation at the top of `A2`, pre-registered
[`docs/PREDICTIONS.md` §4](../../docs/PREDICTIONS.md) trains `judge_a2`'s
total-$N$ knee (`A3_40M`, `44.63M` total / `39.92M` core weights) and doubled
size (`A4_80M`, `84.29M` total / `78.00M` core weights, matching `A2_80M`) for
**four passes** (`8.80B` characters = `136,232` steps at $B = 128, L = 128$,
lifting `44.63M` to `50.0` tokens/weight and `84.29M` to `26.5` tokens/weight):

<img src="a3_prelim.png" width="880" alt="Ladder A Rung A3_40M completed 4-pass trajectory (Chunk 32 of 32, 8.80B chars -> 0.2991 in-loop / 0.3053 full holdout) and live NVIDIA CUDA A2_80M cross-check vs. completed 1-pass A2 curves">

| Rung (`L = 128`, `4.0` passes = `8.80B` c) | Total / core $N$ | Progress (`steps`) | Chars read (`passes`) | Final / current LR | Certified `2,081`w tail `[95% CI]` (`128`w in-loop) | Pre-registered `8.80B` c target (`PREDICTIONS.md` §4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`A3_40M` (complete, 32/32 chunks)** | `44.63M` / `39.92M` | `136,232 / 136,232` (`100.0%`) | `8.80B / 8.80B` (`4.00x`) | `5.00e-5` (`10.0%` floor) | **`0.305 [0.299, 0.312]`** (`0.2991` in-loop, `0.441 bpc`) | `0.278–0.292` (point `0.285`, `2,081`w `float64`) |
| *`A4_80M` (deferred to CUDA)* | `84.29M` / `78.00M` | `0 / 136,232` (`0.0%`) | `0.00B / 8.80B` (`0.00x`) | `4.00e-4` *(peak)* | *queued on CUDA after `A2_80M` cross-check* | `0.270–0.285` (point `0.278`; `< 0.010` gain gate) |

Completing all four passes (`8.80B` characters = `136,232` steps in `32.4` hours
on M3 Ultra Metal, `50.0` tokens/weight, `sha256 = 69cec7502b94f637...`),
`A3_40M` cooled cleanly to **`0.2991` nats/char** on the 128-window in-loop
tracker and certified at **`0.3053 [0.2992, 0.3116]` nats/char** (`0.4405` bpc,
full-window `0.3461 [0.3399, 0.3525]`) across all `2,081` `float64` holdout
windows, with zero multi-epoch memorization (`held - train = +0.0016` nats/char,
`LCS = 43` chars vs. `79.1` holdout prose reference, `43.0%` novel 16-grams,
`is_parrot = False`). Against the single-pass `A2` power-law interpolation at
`44.63M` (`0.3065` nats/char), four passes bought `-0.0012` nats/char on the
full `2,081`-window holdout (`-0.018` below single-pass `A2_20M`'s `0.3232`),
landing above the optimistic pre-registered `0.278–0.292` multi-epoch band and
pointing toward the `L = 128` (`~505`-character) story-truncation boundary
before running 4-pass `A4_80M`.

## 5. Hardware & compiler cross-check: Apple M3 Ultra Metal vs. NVIDIA CUDA (in progress)

Following `sel2metal`'s closed C++20 NVRTC/Driver CUDA runtime and block-scaled
inline-PTX Tensor Core `wmma` additions (`sel2metal` PRs #46 & #48; `bigbabytalk`
PR #39), we pre-registered a two-part cross-check on `A2_80M` (`84,288,768`
weights, unmodified [`src/models/bpe.sel`](../../src/models/bpe.sel);
[`docs/PREDICTIONS.md` §5](../../docs/PREDICTIONS.md)):

1. **Check 1 — Same-checkpoint 9-backend parity (verified, `< 1e-10` `fp64` gate passed at `5.55e-17`):**
   Evaluating the completed Mac Studio `A2_80M_bpe` checkpoint
   (`sha256 = 141f432aa8e3c770...`) across `16` deterministic strided holdout
   windows (`L = 128, L2 = 64`) on both Apple M3 Ultra (macOS) and NVIDIA Tesla
   T4 (Linux, CUDA 13.0):

   | Host & `sel2metal` backend | Precision / kernel path | Full window ($\mathrm{nats/c}$) | Strided tail ($\mathrm{nats/c}$) | `|Δ tail|` vs. `float64` NumPy |
   | --- | --- | ---: | ---: | ---: |
   | Pure Python / NumPy referee | IEEE `float64` (`reference.py`) | `0.361147446739612` | `0.317923631182796` | `0.000e+00` *(ref)* |
   | Apple M3 Ultra · `--backend cpu` | `cpu-accelerate-f64` | `0.361147446739612` | `0.317923631182796` | `< 1.0e-16` |
   | Linux x86_64 · `--backend cpu` | `cpu-openblas-f64` | `0.361147446739613` | `0.317923631182796` | `5.551e-17` |
   | **NVIDIA Tesla T4 · `--backend cuda-f64`** | **Native CUDA `double` (`32x32` tiled)** | **`0.361147446739612`** | **`0.317923631182796`** | **`5.551e-17`** |
   | Apple M3 Ultra · `--backend metal-df64` | Metal `df64` (`two_sum` + `fma`) | `0.361147446739611` | `0.317923631182794` | `1.332e-15` |
   | **NVIDIA Tesla T4 · `--backend cuda-df64`** | **CUDA `df64` (`two_sum` + `fmaf`)** | **`0.361147446739611`** | **`0.317923631182794`** | **`1.332e-15`** |
   | Apple M3 Ultra · `--backend metal-f32` | Metal `float` (`simdgroup_float8x8`) | `0.361147344112396` | `0.317923516035080` | `1.151e-07` |
   | **NVIDIA Tesla T4 · `--backend cuda-f32`** | **CUDA `float` (`64x64` reg-tiled)** | **`0.361147344112396`** | **`0.317923516035080`** | **`1.151e-07`** |
   | **NVIDIA Tesla T4 · `--backend cuda-tc`** | **Block-scaled Tensor Core `wmma` (`FP16->FP32`)** | **`0.361148506402969`** | **`0.317935079336166`** | **`1.145e-05`** |

   Across all `84,288,768` weights and `11` transformer blocks, `metal-f32` and
   `cuda-f32` agree to all `15` printed decimal digits, `metal-df64` and
   `cuda-df64` agree to all `15` printed decimal digits, and `cuda-f64` matches
   the `float64` NumPy referee within `5.55e-17` nats/char.
2. **Check 2 — Independent 1-pass (`2.20B`-character) CUDA training run from scratch (started, in progress):**
   An independent `A2_80M` (`84.29M` weights) run from `seed = 0` on the same
   SHA-256-verified `ts_bpe_full` shards is underway on Google Colab CUDA
   (`--backend cuda-tc`, `batch = 64`, token-matched `warmup = 4,000`, `68,116`
   steps = `2.20B` chars across `T4` / `L4` with lossless `float32` weights +
   AdamW `m`/`v` checkpoint mirroring across VM hops, live through `step 28,400`
   / `917.3M` chars = `41.7%` at **`0.327` nats/char** and plotted on the shared
   character axis in `a3_prelim.png` above). Final training equivalence
   is withheld until the run completes and is scored against the pre-registered
   `±0.006` nats/char `2,081`-window holdout gate.

## Checks & remaining open controls

- **Verified today:** `297` `babytalk` leak hashes excluded (`86` removed); **zero**
  exact story-hash duplicates between the `650` holdout stories and `2,716,759`
  training stories; `< 3e-7` nats/char parity between Metal/CUDA `f32` and `float64`
  NumPy across `2,081` internal and `2,075` official `valid` windows (plus
  `5.55e-17` `cuda-f64`, `1.33e-15` `metal-df64`/`cuda-df64`, and `1.15e-5`
  block-scaled `cuda-tc` parity on the `84.29M` `A2_80M` checkpoint); `20`-story
  holdout baseline for `2.19B`-char `LCS` (`79.1 ± 22.6c`) and 16-gram novelty
  (`7.2 ± 8.5%`).
- **Still open before claiming an unbounded TinyStories floor:** (1) completing
  4-pass `A3_40M` and `A4_80M`, (2) an equal-step `L = 128` vs. `L = 256`
  context-window control (`--context 256`, isolating story-truncation loss from
  `A1`'s step-count confound), (3) a 3-seed training-variance check at `A2_1M4`,
  and (4) scoring a public Hugging Face `roneneldan/TinyStories-*` checkpoint in
  exact character-normalized nats/char on the same `valid` split.
