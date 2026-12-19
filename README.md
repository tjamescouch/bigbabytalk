# bigbabytalk

Code-complete Ladder A architecture and verification harness for scaling
[babytalk](https://github.com/tjamescouch/babytalk) to the character-entropy
ceiling of [TinyStories](https://arxiv.org/abs/2305.07759) (implementing
[`docs/PLAN.md`](docs/PLAN.md) on top of
[sel](https://github.com/tjamescouch/sel)).

Every rung from the 111k-weight `tiny` smoke model to the 156M-weight `A4`
ceiling check is the same one-page Selection Calculus program
([`src/big.sel`](src/big.sel)):

```math
\hat\theta \;=\; \arg\min_{\theta}\ \mathbb{E}_{(x,\,y) \sim D_{\mathrm{tr}}}\ \frac{1}{L}\sum_{i=0}^{L-1} \mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\; y_i\big)
```

```sel
fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.001, 1000) batch 64 warmup 100 decay cosine measure 1024
```

where `net` composes an $N_L$-layer pre-norm multi-head causal transformer
via `(block(DM, DK, NH, DH) ** NL)` without mentioning a GPU, precision mode,
or shard layout:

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

As in `babytalk`, causality is not a special primitive: a soft selection
`%[j; t] s[j]` weights index $j$ by $\exp(-s_j / t)$, so setting
$M_{i,j} = 10^9\,\mathbf{1}[j > i]$ drives future weights to zero while keeping
the mask a single declarative array `M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)`.

## Strided-tail evaluation, scaling floor, and silicon distillation

### 1. Context-fair strided-tail loss (`tail_loss`)

Full-window average cross-entropy penalizes long-context models with short-prefix
positions ($i < L/2$) where long range cannot help. Alongside full-window `loss`
(kept for Rung `A0` parity with `sel`'s `stories.sel`), [`src/big.sel`](src/big.sel)
scores only the second half of $L/2$-strided evaluation windows ($L_2 = \lfloor L/2 \rfloor$),
so every evaluated character carries at least $L/2$ characters of conditioning
context across Rung `A1`'s $L \in \{128, 256, 512, 1024\}$ sweep:

```math
\ell_{\mathrm{tail}}(\theta) \;=\; \mathbb{E}_{(x,\,y) \sim D_{\mathrm{te}}}\ \frac{1}{L - L_2}\sum_{i=L_2}^{L-1} \mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\; y_i\big), \qquad \mathrm{bpc} \;=\; \frac{\ell_{\mathrm{tail}}(\theta)}{\ln 2}
```

```sel
tail_loss = E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i]) / (L - L2)
```

### 2. Parametric + data entropy-floor law (`scaling.py`)

Across Rungs `A0`–`A4` ($N \in [1.4\times 10^6,\, 1.56\times 10^8]$ parameters,
$D$ trained characters), held-out strided-tail loss is fit to the decomposing
power law:

```math
\ell_{\mathrm{tail}}(N, D) \;=\; E + A\,N^{-\alpha} + B\,D^{-\beta}
```

where $E > 0$ estimates the irreducible character entropy of TinyStories
($\approx 0.62\text{--}0.68\ \mathrm{nats/char}$, or $0.89\text{--}0.98\ \mathrm{bpc}$).

### 3. Teacher-to-silicon soft distillation (`src/taught.sel`)

To feed Ladder A gains straight back into `babytalk`'s 34,112-weight Q5.11
Verilog chip (`talk_lm.v`) with **zero RTL changes**,
[`src/taught.sel`](src/taught.sel) trains the exact 1-layer post-norm `talk`
student ($L = 16, d_m = 64, d_k = 32, d_h = 128$) against an equal blend of
true next characters $y_i$ and long-context teacher probabilities $p_i$:

```math
\hat\phi \;=\; \arg\min_{\phi}\ \mathbb{E}_{(x,\,y,\,p) \sim D_{\mathrm{tr}}}\ \frac{1}{L}\sum_{i=0}^{L-1} \left[\frac{1}{2}\,\mathrm{xent}\big(z_i,\; y_i\big) + \frac{1}{2}\left(\log\sum_{c=0}^{V-1} e^{z_{i,c}} - p_i^\top z_i\right)\right], \qquad z_i = \mathrm{net}_\phi(x)_i
```

```sel
soft_xent(logits, p) = lse[c] logits[c] - p . logits

taught = @ E[(x, y, p) ~ Dtr] +[i] (0.5 xent(net(x)[i], y[i]) + 0.5 soft_xent(net(x)[i], p[i])) / L
```

## Runtime guarantees (zero hidden tax on `src/big.sel`)

- **Atomic save & crash-resume (`checkpoint.py`):** `.tmp` → `os.replace`
  checkpoints store weights, AdamW moments $(m, v)$, global `step`, decoupled
  `schedule_steps` (so cosine decay $\eta_t$ and 64-bit minibatch RNG keys
  continue deterministically across restarts), and SHA-256 weight digests.
- **Corpora past $2^{31}$ characters (`corpus.py`):** Tokenized streams live on
  disk as memory-mapped `uint8` shards (`train.u8.bin`, $\approx 2.2\ \mathrm{GB}$
  for TinyStories rather than $\approx 9\ \mathrm{GB}$ in `int32`) with 64-bit
  window indexing (`sample_batch_64`), matching `sel`'s paged `WindowSet`.
- **Mixed precision, AdamW, grad clipping & multi-GPU (`engine.py`):**
  `--backend jax` executes `src/big.sel`'s exact parameter dictionary under
  `jax.jit` / `jax.pmap` (`bfloat16` matmuls, `float32` master weights +
  LayerNorm/softmax reductions, decoupled weight decay on 2D+ tensors only,
  and global $\ell_2$ norm clipping); `--backend sel` runs `src/big.sel`
  directly in `sel.Program`, gated by `bigbabytalk bench`.
- **Zero validation leakage (`data/babytalk_297_sha256.txt`):** Frozen SHA-256
  digests of `babytalk`'s 297 validation stories strip every validation story
  before sharding TinyStories.
- **Full referee suite:** Independent `float64` analytical forward/backward
  referee (`reference.py`, central finite-difference error $< 10^{-7}$),
  smoothed $1..4$-gram baselines, exact suffix-array longest-common-substring
  anti-parrot auditor (`memorization.py`), and frozen 50 blind prompts
  (`prompts/blind_50.txt`).

## Quickstart

```sh
pip install -e ".[train,test]"

# 1. Inspect the pre-registered Ladder A table (params, FLOPs, H100 cost, predicted bpc)
python -m bigbabytalk plan

# 2. Run the offline unit + differential test suite
python -m unittest discover -s tests -v

# 3. Run the end-to-end miniature Ladder A simulation (leak filter, crash-resume,
#    NumPy parity, n-grams, anti-parrot LCS, scaling fit, and figures)
python -m bigbabytalk simulate-ladder --out artifacts/sim

# 4. Prepare full TinyStories shards (drops babytalk's 297 stories automatically)
python -m bigbabytalk prepare --input /path/to/TinyStoriesV2-GPT4-train.txt --out artifacts/tinystories

# 5. Train or auto-resume Rung A0 -> A4
python -m bigbabytalk train --rung A0 --shards artifacts/tinystories --ckpt checkpoints/A0
python -m bigbabytalk verify --ckpt checkpoints/A0 --shards artifacts/tinystories

# 6. Reproduce the local TinyStories-297 empirical smoke receipt & figures
python -m bigbabytalk local-receipt --steps 850 --schedule-steps 850 --batch 24 --lr 0.008
```

## Verified local empirical receipt (`tiny` rung on TinyStories-297 90/10 split)

Before burning GPU hours on Rungs `A0`–`A4`, `python -m bigbabytalk local-receipt`
verifies the stack end-to-end on the contiguous 90/10 character split of
`babytalk/corpus.txt` ($229{,}854$ training characters, $25{,}555$ held-out
characters, $V = 65$, zero train/test target overlap, plus $297/297$ SHA-256
leak-filter verification) using the `float64` analytical engine with mid-run
checkpoint crash/resume (`step 425 -> 850`):

![bigbabytalk tiny empirical receipt](figures/smoke_progress.png)

| Model / yardstick | Parameters $N$ | Context $L$ | Held-out full ($\mathrm{nats/char}$) | Held-out strided tail ($\mathrm{nats/char}$) | Bits/char ($\mathrm{tail}$) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1-gram smoothed counts (`mumble`) | 65 | 1 | 3.0435 | 3.0435 | 4.3908 |
| 2-gram smoothed counts (`parrot`) | 4,225 | 1 | 2.2824 | 2.2824 | 3.2928 |
| 3-gram smoothed counts | — | 2 | 1.6645 | 1.6645 | 2.4014 |
| `babytalk` 1-layer post-norm `talk` | 34,112 | 16 | 1.4970 | — | — |
| 4-gram smoothed counts | — | 3 | 1.3529 | 1.3529 | 1.9518 |
| **`bigbabytalk` 2-layer pre-norm `tiny` (`src/big.sel`)** | **111,360** | **64** | **1.3738** | **1.3369** | **1.9288** |

- **Checkpoint SHA-256 receipt (`step 850`, $1{,}305{,}600$ chars read):**
  `c009bd7a7a4f5cdba5db3f1783d201e6a0c937f8c9cd32fedf387faa52b19361`
- **Anti-parrot longest-common-substring audit ($4\times 200$ generated chars vs. training shard):**
  longest verbatim run $= 41$ chars ($< 48$ parrot threshold), novel 16-grams $= 94.9\%$, `any_parrot = false`.

## Pre-registered Ladder A scaling plan ($V = 96$, full 2.2 GB TinyStories)

![Ladder A scaling curve](figures/ladder_a_plan.png)
