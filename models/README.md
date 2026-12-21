# The `models/` family of big babies

Every model in `bigbabytalk` lives here as a single readable page of
[Selection Calculus](https://github.com/tjamescouch/sel), and every member of
the family is judged on the **same held-out character cross-entropy yardstick**
($\mathrm{nats/char}$ and $\mathrm{bits/char}$):

| Model | File | Token stream & shard | Default $V$ (`tiny` / Ladder A) | Role in the family |
| --- | --- | --- | --- | --- |
| **`char`** | [`char.sel`](char.sel) | Normalized characters (`train.u8.bin`, `uint8`) | `65` / `96` | Pure character-level Ladder A baseline: zero segmentation assumptions, learns spelling from raw letters |
| **`bpe`** | [`bpe.sel`](bpe.sel) | Byte-level BPE subwords (`train.u16.bin`, `uint16`) | `512` / `4096` | Eliminates `PLAN.md`'s ~3.5–4.2× character tax and widens effective story context by $c \approx 3.5\text{--}4.2\times$ at fixed window length $L$ |
| **`taught`** | [`taught.sel`](taught.sel) | Character soft targets (`Xtr, Ytr, Ptr`) | `65` | Teacher-to-silicon distillation student matching `babytalk`'s 34,112-weight Q5.11 Verilog chip (`talk_lm.v`) |

## One universal yardstick across `char.sel` and `bpe.sel`

A subword model optimizes next-token cross-entropy (`nats/token`), which scales
with average token length $c = \mathbb{E}[\mathrm{clen}(y)]$. Because canonical
BPE segmentation $\tau(s) = (t_1, \dots, t_M)$ is an injective map into all
token sequences whose concatenation equals $s$ ($\lvert s \rvert = \sum_{m=1}^{M} \mathrm{clen}[t_m]$),
summing token cross-entropies and dividing by exact character length gives a
rigorous upper bound on per-character negative log-likelihood:

```math
-\frac{1}{\lvert s \rvert}\log P_\theta(s) \;\le\; -\frac{1}{\lvert s \rvert}\sum_{m=1}^{M}\log p_\theta(t_m \mid t_{\lt m})
\quad\Longrightarrow\quad
\ell_{\mathrm{tail}}^{\mathrm{char}}(\theta) \;=\;
\frac{\mathbb{E}_{(x,\,y)\sim D_{\mathrm{te}}}\sum_{i=L_2}^{L-1}\mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\; y_i\big)}
     {\mathbb{E}_{(x,\,y)\sim D_{\mathrm{te}}}\sum_{i=L_2}^{L-1}\mathrm{Clen}[y_i]}
```

[`bpe.sel`](bpe.sel) writes that normalization directly in Selection Calculus
via `Clen[y[i]]`, so `loss` and `tail_loss` always report $\mathrm{nats/char}$
across the whole family.
