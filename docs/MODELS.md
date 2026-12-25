# `src/models/` — One-Page Selection Calculus Programs

Every model in `bigbabytalk` is a single page of
[Selection Calculus (`sel`)](https://github.com/tjamescouch/sel), scored on the
same held-out **nats per character** yardstick ($\mathrm{bpc} = \ell / \ln 2$)
and compiled without source edits across `sel`, `jax`, `numpy` (`float64`
referee), and native Apple Silicon Metal (`sel2metal` in `f32` or `df64`).

| File | Stream | Default $V$ (`tiny` / full TinyStories) | Parameters (`tiny` / `A0`) | Role |
| --- | --- | ---: | ---: | --- |
| [`char.sel`](../src/models/char.sel) | `uint8` (`train.bin`) | `65` / `216` | `111,360` / `1,437,504` | Raw character causal transformer (`Clen[c] == 1`) |
| [`bpe.sel`](../src/models/bpe.sel) | `uint16` (`train.u16.bin`) | `512` / `4,096` | `168,576` / `2,927,424` | Byte-level BPE causal transformer (`3.94` chars/tok on `2.23 GB` TinyStories) |
| [`taught.sel`](../src/models/taught.sel) | `(Xtr, Ytr, Ptr)` | `65` | `34,112` | Soft-distillation student matching `babytalk`'s Q5.11 Verilog chip (`talk_lm.v`) |
| [`grpo.sel`](../src/models/grpo.sel) | `(Xtr, Ytr, OldNLL, RefNLL, Adv, RlMask, SftMask)` | `512` / `4,096` | `164,780` | Continual Predictive-Sentiment GRPO + Schulman KL + SFT anchor replay on `r2_08` |
| [`dream.sel`](../src/models/dream.sel) | `(Xtr, Ytr, Ptr, RefNLL, DMask, SftMask)` | `512` / `4,096` | `164,780` | Offline Dream-phase context distillation (`soft_xent` against wake teacher `Ptr`) + SFT anchor on `r2_08` |

## 1. `char.sel` to `bpe.sel`: two added lines for character cross-entropy

`char.sel` and `bpe.sel` run the exact same `net` definition:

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

Because canonical BPE encoding $\tau(s) = (t_1, \dots, t_M)$ injects each string
$s$ into one sequence of length $\lvert s \rvert = \sum_{m=1}^{M} \mathrm{Clen}[t_m]$,

```math
-\frac{1}{\lvert s \rvert}\log P_\theta(s) \;\le\; -\frac{1}{\lvert s \rvert}\sum_{m=1}^{M}\log p_\theta(t_m \mid t_{\lt m})
```

so `bpe.sel` converts subword cross-entropy to an upper bound on character
negative log-likelihood directly inside `.sel`:

```sel
full_chars = E[(x, y) ~ Dte] +[i] Clen[y[i]]
tail_chars = E[(x, y) ~ Dte] +[i: L2..L-1] Clen[y[i]]
loss       = (E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i])) / full_chars
tail_loss  = (E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i])) / tail_chars
```

## 2. `bpe.sel` to `r2_08` (`ALiBi + RMSNorm + SwiGLU`)

The variant used in `experiments/train_and_chat.py` (`render_r2_08_sel` in
`bigbabytalk/chat.py`, also saved into every chat checkpoint directory as
`bpe_alibi_rmsnorm_swiglu.sel`) drops `posenc(L, DM)`, folds linear distance
slopes into the soft-selection score table `alibi[h, i, j]`, replaces `norm`
with `rms`, and swaps the 2-matrix `relu` FFN (`DH`) for an iso-parameter
3-matrix gated `silu` FFN (`DHG = round(2 * DH / 3)`):

```sel
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)
slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)
alibi[h, i, j] = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])

rms(x)  = x / sqrt(mean(x * x) + 1e-5)
silu(u) = u * sigmoid(u)

embed(v, d) ? Em[v, d] = \x. Em[x]

attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \xs. y
  where q[h, i] = Wq[h] rms(xs[i]),
        k[h, j] = Wk[h] rms(xs[j]),
        v[h, j] = Wv[h] rms(xs[j]),
        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (alibi[h, i, j] - q[h, i] . k[h, j])] v[h, j]

ffn(dm, dhg) ? Wg[dhg, dm], bg[dhg], Wu[dhg, dm], bu[dhg], W2[dm, dhg], b2[dm] =
  map(\x. (\nx. x + W2 (silu(Wg nx + bg) * (Wu nx + bu)) + b2) (rms(x)))
out(dm, v)  ? Wo[v, dm] = map(\x. Wo rms(x))

block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)
net = embed(V, DM) >> (block(DM, DK, NH, DHG) ** NL) >> out(DM, V)
```

At `tiny` scale ($L = 64, d_m = 64, N_L = 2, V = 512$), dropping `posenc`
removes $64 \times 64 = 4{,}096$ weights (`168,576 -> 164,780` on BPE;
`111,360 -> 107,564` on `char`).

## 3. `taught.sel`: distilling back into `babytalk`'s Verilog chip

[`taught.sel`](../src/models/taught.sel) keeps the exact 1-layer post-norm geometry of
`babytalk`'s `talk_lm.v` ($L = 16, d_m = 64, d_k = 32, d_h = 128, V = 65$,
$34{,}112$ weights) and minimizes an equal blend of hard character labels $y_i$
and teacher distributions $p_i$:

```sel
soft_xent(logits, p) = lse[c] logits[c] - p . logits
taught = @ E[(x, y, p) ~ Dtr] +[i] (0.5 xent(net(x)[i], y[i]) + 0.5 soft_xent(net(x)[i], p[i])) / L
```

## 4. `grpo.sel`: continual Predictive-Sentiment GRPO on `r2_08`

[`grpo.sel`](../src/models/grpo.sel) pairs the `r2_08` (`ALiBi + RMSNorm + SwiGLU`) dialogue
backbone with a critic-free clipped Group Relative Policy Optimization
surrogate, a non-negative Schulman reverse-KL penalty against a frozen
reference checkpoint (`RefNLL`), and `ALPHA_SFT`-weighted human-dialogue anchor
replay (`SftMask`):

```math
\ell_{\mathrm{GRPO}}(n_i, o_i, r^{\mathrm{ref}}_i, A_i) \;=\; \max\!\big(-\rho_i A_i,\; -\mathrm{clip}(\rho_i,\, 1-\epsilon,\, 1+\epsilon)\,A_i\big) \;+\; \beta\big(\exp(n_i - r^{\mathrm{ref}}_i) - (n_i - r^{\mathrm{ref}}_i) - 1\big)
```

where $n_i = \mathrm{xent}(\mathrm{net}_\theta(x)_i, y_i)$ is the live token
negative log-likelihood and $\rho_i = \exp(o_i - n_i)$ is the importance ratio
against the rollout policy:

```sel
clip(u, lo, hi) = lo + relu(u - lo) - relu(u - hi)
max2(u, v)      = u + relu(v - u)

kl_tok(nll, rnll) = exp(clip(nll - rnll, 0 - 10, 10)) - (nll - rnll) - 1
grpo_tok(nll, onll, rnll, a) =
  (\r. max2(0 - r * a, 0 - clip(r, 1 - EPS, 1 + EPS) * a) + BETA * kl_tok(nll, rnll))
  (exp(clip(onll - nll, 0 - 10, 10)))

fit = @ E[(x, y, onll, rnll, adv, m_rl, m_sft) ~ Dtr]
  +[i] (m_rl[i] * grpo_tok(nll[i], onll[i], rnll[i], adv[i]) + ALPHA_SFT * m_sft[i] * nll[i]) / L
  where logits = net(x),
        nll[i] = xent(logits[i], y[i])
```

## 5. `dream.sel`: offline Dream-phase context distillation on `r2_08`

[`dream.sel`](../src/models/dream.sel) ([`docs/DREAM.md`](../docs/DREAM.md)) keeps the same
`r2_08` backbone, `RefNLL` tether, and `SftMask` human-dialogue replay as
`grpo.sel`, replacing scalar-reward clipped ratios (`OldNLL`, `Adv`, `EPS`) with
per-token `soft_xent` against the frozen wake teacher's next-token distribution
`Ptr`:

```sel
soft_xent(logits, p) = lse[c] logits[c] - p . logits
kl_tok(nll, rnll) = exp(clip(nll - rnll, 0 - 10, 10)) - (nll - rnll) - 1

fit = @ E[(x, y, p, rnll, m_d, m_sft) ~ Dtr]
  +[i] (m_d[i] * (soft_xent(logits[i], p[i]) + BETA * kl_tok(nll[i], rnll[i])) + ALPHA_SFT * m_sft[i] * nll[i]) / L
  where logits = net(x),
        nll[i] = xent(logits[i], y[i])
```

## Standalone Metal shader emission

Any `.sel` program in `src/models/` compiles to standalone Metal Shading Language
(`.metal`, in `f32` or Knuth double-float `df64`) plus pruned Ranked Tensor SSA
IR (`.ir.txt`):

```sh
python3 -m bigbabytalk models
python3 -m bigbabytalk compile-metal --model char --rung tiny --out artifacts/metal/char_tiny.metal
python3 -m bigbabytalk compile-metal --model bpe --rung tiny --out artifacts/metal/bpe_tiny.metal
python3 -m bigbabytalk compile-metal --model taught --precision df64 --out artifacts/metal/taught_df64.metal
python3 -m bigbabytalk compile-metal --model grpo --rung tiny --out artifacts/metal/grpo_tiny.metal
```
