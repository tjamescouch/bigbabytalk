# Character vs. subword tokenization at equal steps: `char.sel` vs. `bpe.sel`

Raw character models ([`src/models/char.sel`](../../src/models/char.sel)) and byte-level
BPE subword models ([`src/models/bpe.sel`](../../src/models/bpe.sel)) run the same `net`
definition in Selection Calculus and are scored in **held-out nats per
character** ($\mathrm{bpc} = \ell / \ln 2$; implemented in
`bigbabytalk.reference.char_tail_loss`).

```math
-\frac{1}{\lvert s \rvert}\log P_\theta(s) \;\le\; -\frac{1}{\sum_{i=L_2}^{L-1}\mathrm{Clen}[y_i]}\sum_{i=L_2}^{L-1}\mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\; y_i\big)
```

```sh
python3 -m bigbabytalk family-receipt --steps 850 --schedule-steps 850 --batch 24 --bpe-vocab 512 --figures results/tokenizer
```

<img src="tokenizer.png" width="880" alt="Comparison of models/char.sel vs models/bpe.sel at equal optimizer steps and sequence length L">

## Two added `.sel` lines convert subword cross-entropy to nats per character

Canonical greedy BPE encoding $\tau(s) = (t_1, \dots, t_M)$ (`bigbabytalk.bpe.BPETokenizer.encode`)
is injective: at most one token sequence decodes to any character string $s$ of
length $\lvert s \rvert = \sum_{m=1}^{M}\mathrm{Clen}[t_m]$. Dividing token
cross-entropy over the strided evaluation half-window `L2..L-1` by the decoded
character count `tail_chars` inside [`src/models/bpe.sel`](../../src/models/bpe.sel)
yields an upper bound on character negative log-likelihood:

```sel
full_chars = E[(x, y) ~ Dte] +[i] Clen[y[i]]
tail_chars = E[(x, y) ~ Dte] +[i: L2..L-1] Clen[y[i]]
loss       = (E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i])) / full_chars
tail_loss  = (E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i])) / tail_chars
```

For `char.sel`, every byte/character has $\mathrm{Clen}[c] = 1$, so `tail_loss`
equals per-character cross-entropy.

## Equal-step comparisons across three budgets (single runs)

In the comparisons below, sequence length $L$ (in symbols) and batch size $B$
are matched, so each step performs the same number of $L \times L$ attention dot
products. **What is not held equal here:** `bpe.sel` has more embedding/output
parameters (`168.6K` vs. `111.4K` on `tiny`; `2.93M` vs. `1.44M` on `A0`/`A1`),
covers `2.41–3.94x` wider character context (`154` vs. `64` chars on `tiny`;
`505` vs. `128` chars on `A0`/`A1`), and on `tiny` (`850` fixed steps) reads
`2.41x` more characters (`A0` and `A1` match total characters read, giving
`bpe.sel` `3.94x` fewer optimizer steps):

| Regime & budget (single run per cell, full-holdout `float64`) | `char.sel` params / ctx | `bpe.sel` params / ctx | What differs besides tokenizer | `char.sel` tail `[95% CI]` ($\mathrm{nats/c}$) | `bpe.sel` tail `[95% CI]` ($\mathrm{nats/c}$) | $\Delta$ ($\mathrm{nats/c}$) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| TinyStories-297 (`255 KB`, `850` steps, $B=24, L=64$) | `111,360` (`64` chars) | `168,576` (`154` chars, `2.41` c/tok) | `+51%` weights, `2.41x` context & chars read | `1.337 [1.304, 1.370]` (`797`w) | `1.129 [1.088, 1.170]` (`325`w) | `-0.208` |
| Ladder A · `A0` (`17.2M` chars read, $L=128$) | `1,437,504` (`128` chars) | `2,927,424` (`505` chars, `3.94` c/tok) | `+104%` weights, `3.94x` context, `0.25x` steps | `0.924 [0.916, 0.931]` (`8,190`w) | `0.833 [0.825, 0.841]` (`2,081`w) | `-0.090` |
| Ladder A · `A1` (`110.0M` chars read, $L=128$) | `1,437,504` (`128` chars) | `2,927,424` (`505` chars, `3.94` c/tok) | `+104%` weights, `3.94x` context, `0.25x` steps | `0.717 [0.710, 0.724]` (`8,190`w) | `0.554 [0.547, 0.561]` (`2,081`w) | `-0.163` |

*(Measurement note: `A0` `char.sel` was previously quoted at `0.963` from its `128`-window in-loop subset; scoring all `8,190` strided holdout windows in `float64` via `bigbabytalk.reference.char_tail_loss_with_ci` gives `0.924 [0.916, 0.931]`. Open controls: comparing `char.sel` against `bpe.sel` at matched total weights and matched character context length `L_char = 505` with equal characters read is scheduled for Phase 2.)*

## The checks

- **Contiguous held-out tail (`bigbabytalk.corpus.make_eval_windows`):**
  evaluation windows come from an untouched contiguous holdout slice
  (`stride = L / 2`, scoring positions `L2..L-1`).
- **Independent `float64` referee (`bigbabytalk.reference.char_tail_loss`):**
  re-computes `tail_loss` directly from saved `.npz` weights in double precision,
  matching Metal `f32` within `< 3e-7 nats/char`.
- **Verbatim overlap check (`bigbabytalk.memorization.audit_memorization`):**
  sampled completions stay below the 48-character verbatim-run threshold
  (`any_parrot = False`).
