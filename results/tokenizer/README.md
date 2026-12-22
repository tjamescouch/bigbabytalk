# Cutting the character tax: `char.sel` vs. `bpe.sel`

Raw character models ([`models/char.sel`](../../models/char.sel)) and byte-level
BPE subword models ([`models/bpe.sel`](../../models/bpe.sel)) run the exact same
`net` definition in Selection Calculus, compared on one shared unit: **held-out
nats per character** ($\mathrm{bpc} = \ell / \ln 2$).

```math
-\frac{1}{\lvert s \rvert}\log P_\theta(s) \;\le\; -\frac{1}{\sum_{i=L_2}^{L-1}\mathrm{Clen}[y_i]}\sum_{i=L_2}^{L-1}\mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\; y_i\big)
```

```sh
python3 -m bigbabytalk family-receipt --steps 850 --schedule-steps 850 --batch 24 --bpe-vocab 512 --figures results/tokenizer
```

<img src="tokenizer.png" width="880" alt="Head-to-head comparison of models/char.sel vs models/bpe.sel at equal optimizer steps and attention FLOPs">

## Two added `.sel` lines put subwords and characters on the same scale

Canonical greedy BPE encoding $\tau(s) = (t_1, \dots, t_M)$ is injective: at
most one token sequence decodes to any character string $s$ of length
$\lvert s \rvert = \sum_{m=1}^{M}\mathrm{Clen}[t_m]$. Dividing token
cross-entropy over the strided evaluation half-window `L2..L-1` by the exact
decoded character count `tail_chars` inside [`models/bpe.sel`](../../models/bpe.sel)
yields a strict upper bound on character negative log-likelihood:

```sel
full_chars = E[(x, y) ~ Dte] +[i] Clen[y[i]]
tail_chars = E[(x, y) ~ Dte] +[i: L2..L-1] Clen[y[i]]
loss       = (E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i])) / full_chars
tail_loss  = (E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i])) / tail_chars
```

For `char.sel`, every byte/character has $\mathrm{Clen}[c] = 1$, so `tail_loss`
reduces identically to per-character cross-entropy.

## Head-to-head across three data regimes

At identical sequence length $L$, batch size $B$, and optimizer step count,
every attention head performs the exact same number of $L \times L$ dot products,
while packing $2.41\text{--}3.94$ characters per token lets `bpe.sel` see nearly
four times farther back in story time and spend its parameters on syntax and plot
rather than English spelling:

| Regime & compute | `char.sel` vocab / ctx | `bpe.sel` vocab / ctx | `char.sel` tail ($\mathrm{nats/c}$) | `bpe.sel` tail ($\mathrm{nats/c}$) | Gain ($\Delta\,\mathrm{nats/c}$) |
| --- | --- | --- | ---: | ---: | ---: |
| **TinyStories-297** (`255 KB`, `850` steps, $B=24, L=64$) | `V = 65` (`64` chars) | `V = 512` (`154` chars, `2.41` c/tok) | `1.3369` (`1.929 bpc`) | **`1.1288`** (`1.629 bpc`) | **`-0.2081`** |
| **Ladder A · `A0`** (`2.23 GB` stream, `17.2M` chars read, $L=128$) | `V = 216` (`128` chars) | `V = 4,096` (`505` chars, `3.94` c/tok) | `0.9629` (`1.389 bpc`) | **`0.8326`** (`1.201 bpc`) | **`-0.1303`** |
| **Ladder A · `A1`** (`2.23 GB` stream, `110.0M` chars read, $L=128$) | `V = 216` (`128` chars) | `V = 4,096` (`505` chars, `3.94` c/tok) | `0.7170` (`1.034 bpc`) | **`0.5542`** (`0.800 bpc`) | **`-0.1628`** |

## The checks

- **Contiguous held-out tail:** evaluation windows come strictly from an
  untouched contiguous holdout slice (`stride = L / 2`, scoring only the second
  half `L2..L-1` so every target character has at least `L / 2` tokens of left
  context without double-counting).
- **Independent `float64` referee:** [`bigbabytalk/reference.py`](../../bigbabytalk/reference.py)
  re-computes `char_tail_loss` directly from the solved `.npz` weights in
  double precision, matching Metal `f32` to `< 3e-7 nats/char`.
- **Anti-parrot check:** both `char.sel` and `bpe.sel` samples pass the
  48-character verbatim-run gate (`any_parrot = False`).
