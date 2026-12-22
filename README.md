# bigbabytalk

Code-complete Ladder A model family and verification harness for scaling
[babytalk](https://github.com/tjamescouch/babytalk) to the character-entropy
ceiling of [TinyStories](https://arxiv.org/abs/2305.07759) (implementing
[`docs/PLAN.md`](docs/PLAN.md) on top of
[sel](https://github.com/tjamescouch/sel)).

Every model in the [`models/`](models/) family fits on one readable page of
Selection Calculus—from the 111k-weight `tiny` smoke rung to the 160M-weight
`A4` ceiling check:

| Baby | Program | Shard stream | Default $V$ (`tiny` / Ladder A) | Role in the family |
| --- | --- | --- | ---: | --- |
| **`char`** | [`models/char.sel`](models/char.sel) | `uint8` (`train.u8.bin`) | `65` / `96` | Pure character-level baseline: zero segmentation assumptions, learns spelling from raw letters |
| **`bpe`** | [`models/bpe.sel`](models/bpe.sel) | `uint16` (`train.u16.bin`) | `512` / `4,096` | Byte-level BPE subword baby: cuts `PLAN.md`'s character tax ($\sim 3.8\times$ fewer steps & H100 cost per pass) and widens effective context at fixed window length $L$ |
| **`taught`** | [`models/taught.sel`](models/taught.sel) | soft targets `(Xtr, Ytr, Ptr)` | `65` | Teacher-to-silicon soft distillation student matching `babytalk`'s 34,112-weight Q5.11 Verilog chip (`talk_lm.v`) |

## The Selection Calculus backbone (`models/char.sel` & `models/bpe.sel`)

Both `char.sel` and `bpe.sel` minimize mean next-symbol cross-entropy over an
identical $N_L$-layer pre-norm multi-head causal transformer `net`:

```math
\hat\theta \;=\; \arg\min_{\theta}\ \mathbb{E}_{(x,\,y) \sim D_{\mathrm{tr}}}\ \frac{1}{L}\sum_{i=0}^{L-1} \mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\; y_i\big)
```

```sel
fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.001, 1000) batch 64 warmup 100 decay cosine measure 1024
```

where `(block(DM, DK, NH, DH) ** NL)` composes $N_L$ causal blocks without
mentioning GPUs, mixed precision, or sharding:

```math
\begin{aligned}
q_{h,i} &= W_q^{(h)}\,\mathrm{LN}(x_i), \qquad k_{h,j} = W_k^{(h)}\,\mathrm{LN}(x_j), \qquad v_{h,j} = W_v^{(h)}\,\mathrm{LN}(x_j) \\[4pt]
a_i &= x_i + \sum_{h=0}^{N_H - 1} W_o^{(h)} \sum_{j \le i} \frac{e^{(q_{h,i}\cdot k_{h,j})/\sqrt{d_k}}}{\sum_{j' \le i} e^{(q_{h,i}\cdot k_{h,j'})/\sqrt{d_k}}}\; v_{h,j} \\[4pt]
\mathrm{block}(x)_i &= a_i + W_2\,\mathrm{ReLU}\!\big(W_1\,\mathrm{LN}(a_i) + b_1\big) + b_2, \qquad \mathrm{net} \;=\; \mathrm{out}\circ \mathrm{block}^{\circ N_L} \circ \mathrm{posenc} \circ \mathrm{embed}
\end{aligned}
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
```

Causality is not a special primitive: a soft selection `%[j; t] s[j]` weights
position $j$ by $\exp(-s_j / t)$, so $M_{i,j} = 10^9\,\mathbf{1}[j \gt i]$ removes
future positions via one declarative array `M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)`.

## Universal character yardstick, scaling floor, and silicon distillation

### 1. Apples-to-apples character cross-entropy across `char` and `bpe`

To compare a subword BPE model fairly against a raw character model and
character $n$-gram baselines, both must be scored in **nats per character**
($\mathrm{bpc} = \ell / \ln 2$). Because canonical BPE encoding
$\tau(s) = (t_1, \dots, t_M)$ maps string $s$ injectively into one sequence of
lengths $\lvert s \rvert = \sum_{m=1}^{M}\mathrm{Clen}[t_m]$ among all token sequences whose
concatenation equals $s$,

```math
P_\theta(s) \;=\; \sum_{u:\,\mathrm{concat}(u)=s} P_\theta(u) \;\ge\; P_\theta\big(\tau(s)\big)
\quad\Longrightarrow\quad
-\frac{1}{\lvert s \rvert}\log P_\theta(s) \;\le\; -\frac{1}{\lvert s \rvert}\sum_{m=1}^{M}\log p_\theta(t_m \mid t_{\lt m})
```

so dividing subword cross-entropy by exact target character count is a
rigorous upper bound on character negative log-likelihood. Alongside $L/2$-strided
evaluation ($L_2 = \lfloor L/2 \rfloor$), [`models/bpe.sel`](models/bpe.sel)
expresses that exact conversion in Selection Calculus via `Clen[y[i]]`
(which reduces identically to [`models/char.sel`](models/char.sel) when
$\mathrm{Clen}[c] \equiv 1$):

```math
\ell_{\mathrm{tail}}(\theta) \;=\;
\frac{\mathbb{E}_{(x,\,y) \sim D_{\mathrm{te}}}\sum_{i=L_2}^{L-1} \mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\; y_i\big)}
     {\mathbb{E}_{(x,\,y) \sim D_{\mathrm{te}}}\sum_{i=L_2}^{L-1} \mathrm{Clen}[y_i]},
\qquad \mathrm{bpc} \;=\; \frac{\ell_{\mathrm{tail}}(\theta)}{\ln 2}
```

```sel
tail_chars = E[(x, y) ~ Dte] +[i: L2..L-1] Clen[y[i]]
tail_loss  = (E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i])) / tail_chars
```

### 2. Parametric + data entropy-floor law (`scaling.py`)

Across Rungs `A0`–`A4` ($N \in [1.4\times 10^6,\, 1.63\times 10^8]$ parameters,
$D$ trained characters), held-out strided-tail character loss is fit to:

```math
\ell_{\mathrm{tail}}(N, D) \;=\; E + A\,N^{-\alpha} + B\,D^{-\beta}
```

where $E \gt 0$ estimates the irreducible character entropy floor of TinyStories.

### 3. Teacher-to-silicon soft distillation (`models/taught.sel`)

To carry Ladder A gains back into `babytalk`'s 34,112-weight Q5.11 Verilog chip
(`talk_lm.v`) with **zero RTL changes**, [`models/taught.sel`](models/taught.sel)
trains the 1-layer post-norm `talk` student ($L = 16, d_m = 64, d_k = 32, d_h = 128$)
on an equal blend of true next characters $y_i$ and teacher probabilities $p_i$:

```math
\hat\phi \;=\; \arg\min_{\phi}\ \mathbb{E}_{(x,\,y,\,p) \sim D_{\mathrm{tr}}}\ \frac{1}{L}\sum_{i=0}^{L-1} \left[\frac{1}{2}\,\mathrm{xent}\big(z_i,\; y_i\big) + \frac{1}{2}\left(\log\sum_{c=0}^{V-1} e^{z_{i,c}} - p_i^\top z_i\right)\right], \qquad z_i = \mathrm{net}_\phi(x)_i
```

```sel
soft_xent(logits, p) = lse[c] logits[c] - p . logits
taught = @ E[(x, y, p) ~ Dtr] +[i] (0.5 xent(net(x)[i], y[i]) + 0.5 soft_xent(net(x)[i], p[i])) / L
```

## Quickstart

```sh
pip install -e ".[train,test]"

# 1. Inspect the model family in models/ and pre-registered Ladder A plans (char & bpe)
python -m bigbabytalk models
python -m bigbabytalk plan --model all

# 2. Run the offline unit + differential test suite (char, bpe, taught)
pytest -q                              # or: python -m unittest discover -s tests -v

# 3. Run the end-to-end miniature Ladder A simulation across both char and bpe babies
python -m bigbabytalk simulate-ladder --model both --out artifacts/sim

# 4. Prepare full TinyStories shards (drops babytalk's 297 stories automatically)
python -m bigbabytalk prepare --model char --input /path/to/TinyStoriesV2-GPT4-train.txt --out artifacts/ts_char
python -m bigbabytalk prepare --model bpe --vocab-size 4096 --input /path/to/TinyStoriesV2-GPT4-train.txt --out artifacts/ts_bpe

# 5. Train or auto-resume either baby on Rung A0 -> A4 (jax, sel2metal, sel, or numpy) and verify
python -m bigbabytalk train --model bpe --rung A0 --shards artifacts/ts_bpe --ckpt checkpoints/A0_bpe
python -m bigbabytalk verify --ckpt checkpoints/A0_bpe --shards artifacts/ts_bpe --sel2metal

# 6. Compile any baby (`char`, `bpe`, or `taught`) to standalone Apple Silicon Metal (.metal + SSA IR)
python -m bigbabytalk compile-metal --model bpe --rung tiny --shards artifacts/local_ts297_bpe --ckpt checkpoints/tiny_local_bpe --out artifacts/metal/bpe_tiny.metal
python -m bigbabytalk compile-metal --model taught --precision df64 --out artifacts/metal/taught_df64.metal

# 7. Reproduce the head-to-head TinyStories-297 empirical receipt (char vs. bpe)
python -m bigbabytalk family-receipt --steps 850 --schedule-steps 850 --batch 24 --bpe-vocab 512

# 8. Sweep unchunked sel2metal convergence variations on Apple Silicon GPU (Round 2 default; --round 1 for Round 1)
python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy
python3 experiments/sweep_sel2metal.py --suite all --verify-numpy

# 9. Train r2_08 (ALiBi + RMSNorm + SwiGLU) for 1 wall-clock hour + drop into interactive streaming chat
python3 experiments/train_and_chat.py --minutes 60
python3 experiments/fetch_tinystories.py --max-mb 400
python3 experiments/train_and_chat.py --corpus train --max-mb 400 --minutes 60
python3 experiments/train_and_chat.py --corpus full --minutes 60
python3 experiments/train_and_chat.py --chat-only --ckpt checkpoints/chat_r2_08
```

## Native Apple Silicon Metal compilation target (`sel2metal`)

Without modifying a single line of `models/char.sel`, `models/bpe.sel`, or
`models/taught.sel` (`docs/PLAN.md` Rule #1), `bigbabytalk` compiles every
model and rung directly through the closed C++20/Objective-C++ `sel2metal`
compiler (`$SEL2METAL` or sibling `../sel2metal/build/sel2metal`):

- **`python -m bigbabytalk compile-metal`**: emits standalone Metal Shading Language compute shaders (`.metal`, in native `f32` or emulated double-float `df64`), pruned Ranked Tensor SSA IR (`.ir.txt`), companion `.data.npz` weight/input bundles, and a `.manifest.json` compilation receipt with kernel inventory and reproducible `sel2metal` commands.
- **`--backend sel2metal`** (plus `sel2metal-f32`, `sel2metal-df64`, `sel2metal-cpu`): trains, resumes, benchmarks (`bench`), and cross-verifies (`verify --sel2metal`) checkpoints directly on `sel2metal`, preserving exact `Clen[y]` `nats/char` scoring and `< 10^{-10}` loss parity with `bigbabytalk/reference.py`.
- **`python3 experiments/sweep_sel2metal.py`**: runs unchunked `sel2metal` Metal GPU (`metal-f32` / `metal-df64`) convergence sweeps (`--round 2` default, `--round 1` for Round 1, plus `--seeds 0,1,2` multi-seed aggregation) across multi-stage `>>` warmup-stable-cooldown schedules, cosine LR floors (`opt::min_lr_ratio`), and 1-page `.sel` variants (shift-invariant ALiBi attention, RMSNorm, $\mathrm{ReLU}^2$, iso-parameter SwiGLU, tied embeddings, and label-smoothed/Z-loss training objectives), cross-checking every architecture against float64 NumPy (`--verify-numpy`) on both strided `eval_windows` and 100% of the held-out split.

## Verified head-to-head empirical receipt (`models/char.sel` vs. `models/bpe.sel`)

On the exact 90/10 contiguous character split of `babytalk/corpus.txt`
($229{,}854$ training characters, $25{,}555$ held-out characters, zero target
overlap, $297/297$ SHA-256 leak filter verified), `python -m bigbabytalk family-receipt`
trains both `models/char.sel` ($V = 65$) and `models/bpe.sel` ($V = 512$: all
$256$ raw bytes plus $256$ merges learned **strictly on the training split**,
compressing to $2.41$ chars/token) for the **exact same $850$ optimizer steps,
minibatch size $B = 24$, and window width $L = 64$ tokens** (equal attention FLOPs):

![Head-to-head family comparison: models/char.sel vs models/bpe.sel](figures/family_char_vs_bpe.png)

| Model / yardstick | Params $N$ | Vocab $V$ | Chars / tok | Effective context (chars) | Held-out full ($\mathrm{nats/char}$) | Held-out strided tail ($\mathrm{nats/char}$) | Bits/char ($\mathrm{tail}$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-gram smoothed counts (`mumble`) | 65 | 65 | 1.00 | 1 | 3.0435 | 3.0435 | 4.3908 |
| 2-gram smoothed counts (`parrot`) | 4,225 | 65 | 1.00 | 1 | 2.2824 | 2.2824 | 3.2928 |
| 3-gram smoothed counts | — | 65 | 1.00 | 2 | 1.6645 | 1.6645 | 2.4014 |
| `babytalk` 1-layer post-norm `talk` | 34,112 | 65 | 1.00 | 16 | 1.4970 | — | — |
| 4-gram smoothed counts | — | 65 | 1.00 | 3 | 1.3529 | 1.3529 | 1.9518 |
| **`models/char.sel` (`tiny`, 850 steps)** | **111,360** | **65** | **1.00** | **64** | **1.3738** | **1.3369** | **1.9288** |
| **`models/bpe.sel` (`tiny`, 850 steps)** | **168,576** | **512** | **2.41** | **154.3** | **1.1413** | **1.1288** | **1.6284** |

- **Equal-step BPE gain over character baby:** **$+0.2082\ \mathrm{nats/char}$** (**$+0.3003\ \mathrm{bpc}$**), with raw BPE token loss $= 2.7615\ \mathrm{nats/token}$ normalized over exact target character lengths $\mathrm{Clen}[y_i]$.
- **Checkpoint SHA-256 receipts (`step 850`):**
  - `char` (`checkpoints/tiny_local`): `c009bd7a7a4f5cdba5db3f1783d201e6a0c937f8c9cd32fedf387faa52b19361`
  - `bpe` (`checkpoints/tiny_local_bpe`): `39746295b76245bf93efc0631eceb6483a37c74811640b93edca1c59653c7539`
- **Character-level anti-parrot longest-common-substring audit ($4\times 200$ generated chars vs. $229{,}854$-char training split):**
  - `models/char.sel`: max verbatim run $= 41$ chars ($\lt 48$), novel char 16-grams $= 94.9\%$, `any_parrot = false`.
  - `models/bpe.sel`: max verbatim run $= 37$ chars ($\lt 48$), novel char 16-grams $= 89.3\%$, `any_parrot = false`.

![bigbabytalk character baby progressive receipt](figures/smoke_progress.png)

## Preliminary: Prototyping published variants in Selection Calculus ([`docs/PROTOTYPING.md`](docs/PROTOTYPING.md))

`bigbabytalk` + `sel2metal` also serves as a rapid ablation loop for testing
published transformer variations (piecewise `>>` WSD schedules, ALiBi,
`RMSNorm`, $\mathrm{ReLU}^2$, `SwiGLU`, `QK-Norm`, tied `codec` embeddings, and
label-smoothed/Z-loss `reg_xent`) as 1-to-3-line edits to a one-page `.sel`
program—compiled directly to Apple Silicon Metal shaders with **zero compiler,
autodiff, or codegen changes**:

- **Loop & referee invariants (`55/55` GPU runs):** `3.3–4.1 s` per warm 850-step `tiny` run on Apple M3 Ultra `metal-f32`, bit-exact deterministic GPU reruns, and $\lt 5.8\times 10^{-7}\ \mathrm{nats/char}$ agreement with an independent `float64` NumPy forward pass across all 12 architectures.
- **Raw character transfer (`models/char.sel`, `V = 65`, `797` holdout windows, `seeds = 0..2`):** Under matched 3-stage WSD schedules (`1.3166 ± 0.0138`), `ALiBi + ReLU^2` (`1.2667 ± 0.0016`, $-4{,}096$ weights) and `ALiBi + RMSNorm + SwiGLU` (`1.2516 ± 0.0050`, $-3{,}796$ weights) lower loss by **`0.050` to `0.065` $\mathrm{nats/char}$** (`0.070` to `0.085` below the `1.3369` `char.sel` receipt above).
- **Subword BPE (`models/bpe.sel`, `V = 512`, `325` holdout windows, `seeds = 0..2`):** Most of the drop from Round-1's `1.2811` `lr = 3e-3` cosine starting point comes from schedule tuning to WSD (`1.0881 ± 0.0117`); matched-schedule `.sel` edits reach **`1.0658` to `1.0712` $\mathrm{nats/char}$** (`-0.017` to `-0.022` vs. WSD-3, with top variants statistically tied within `n = 3` seed spread and `~0.007` peak-LR sensitivity):

![Preliminary: Prototyping published transformer variants in Selection Calculus](figures/sel_prototyping_preliminary.png)

See [`docs/PROTOTYPING.md`](docs/PROTOTYPING.md) for paired per-seed deltas,
interactive `.sel` vs. batch-harness referee cost, and the methodological gates
required on single-pass Rung `A0` (disjoint `val`/`test` splits and per-variant
LR sweeps).

## Pre-registered Ladder A scaling plan (full 2.2 GB TinyStories)

On full TinyStories ($D = 2.2\times 10^9$ chars), `models/bpe.sel` ($V = 4{,}096$,
$\approx 3.8$ chars/token) cuts 4-pass Rung `A4` training from $134{,}277$ steps
($5.70$ H100-hours, $\approx \$17.11$) down to $35{,}336$ steps ($1.58$ H100-hours,
$\approx \$4.73$) while expanding an $L = 512$ window to $\approx 1{,}946$
characters ($\approx 2$ complete stories):

![Ladder A scaling curve](figures/ladder_a_plan.png)
