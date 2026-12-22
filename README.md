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
theatrical and assistant dialogue—without adding a single device, autograd, or
kernel line to the model.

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

## The results

Every empirical run is self-contained in **[`results/`](results/README.md)**,
carrying its `.sel` diff, reproduction command, co-located figure, independent
`float64` NumPy forward-pass check (`|Metal - NumPy| < 3e-7 nats/char`), and
exact greedy LZ77 verbatim provenance audit. Synthetic TinyStories prose and
100%-human dialogue are kept strictly separate:

| Track & rung | Program | Params $N$ | Corpus & chars read | Held-out tail ($\mathrm{nats/c}$) | Tail ($\mathrm{bpc}$) | Study |
| --- | --- | ---: | --- | ---: | ---: | --- |
| TinyStories `1..4`-gram ceiling | count table | — | `2.19B` (`2.23 GB`) | `1.2524` | `1.8069` | [`results/ladder/`](results/ladder/README.md) |
| `babytalk` 1-layer `talk` | `talk.sel` | `34,112` | `0.23M` (`255 KB`) | `1.4970` (`1.430` distilled) | `2.1597` | [`results/silicon/`](results/silicon/README.md) |
| Ladder A · `A1` (`L=128` winner) | `char.sel` $\to$ `bpe.sel` | `1.44M` $\to$ `2.93M` | `110.0M` TinyStories | `0.7170` $\to$ **`0.5542`** | `0.7996` | [`results/tokenizer/`](results/tokenizer/README.md) |
| Ladder A · `A2_1M4` (1 full pass) | `bpe.sel` | `2,927,424` | `2,200.0M` TinyStories | **`0.4055`** | **`0.5850`** | [`results/ladder/`](results/ladder/README.md) |
| **Ladder A · `A2_5M` (1 full pass)** | **`bpe.sel`** | **`6,856,192`** | **`2,200.0M` TinyStories** | **`0.3599`** | **`0.5193`** | [`results/ladder/`](results/ladder/README.md) |
| *Ladder A · `A2_20M` / `A2_80M` (prelim)* | *`bpe.sel`* | *`23.0M` / `84.3M`* | *`2,200.0M` TinyStories (live)* | *`0.3947` @ `25%` pass* | *`pred 0.41–0.47`* | [`results/ladder/`](results/ladder/README.md) |
| Human drama (`113` CC0 plays) | `r2_08` `large` | `4,201,816` | `43.0M` (`2.71x`, `CC0-1.0`) | **`1.1647`** (`0% >= 48c`) | **`1.6804`** | [`results/plays/`](results/plays/README.md) |
| Human trees (`OpenAssistant/oasst2`) | `r2_08` `large` | `4,201,816` | `124.5M` (`8.10x`, `Apache-2.0`) | **`1.0049`** (`0% >= 48c`) | **`1.4498`** | [`results/oasst2/`](results/oasst2/README.md) |
| Human encyclopedic + chat (`max`) | `r2_08` `max` | `70,036,224` | `87.4M` (`SimpleWiki` + `oasst2`) | **`0.9889`** (`test 1.0283`) | **`1.4267`** | [`results/oasst2/`](results/oasst2/README.md) |

<table align="center">
  <tr>
    <td align="center"><a href="results/ladder/README.md"><img src="results/ladder/a2_prelim.png" width="420" alt="Preliminary Ladder A Rung A2 single-pass 2.20B-character descent and scaling envelope on 2.23 GB TinyStories"></a></td>
    <td align="center"><a href="results/prototyping/README.md"><img src="results/prototyping/prototyping.png" width="420" alt="55-run Selection Calculus prototyping ablation on Apple Silicon Metal"></a></td>
  </tr>
  <tr>
    <td align="center"><a href="results/plays/README.md"><img src="results/plays/plays.png" width="420" alt="20-minute Apple M3 Ultra training curve and 2.71x-pass generalization elbow on 113 CC0 Standard Ebooks plays"></a></td>
    <td align="center"><a href="results/plays/README.md"><img src="results/plays/plays_provenance.png" width="420" alt="Exact greedy LZ77 verbatim span &amp; splice decomposition on unedited CC0 plays dialogue"></a></td>
  </tr>
</table>

| | What it shows |
| --- | --- |
| [`results/tokenizer/`](results/tokenizer/README.md) | Cutting the spelling tax: [`models/char.sel`](models/char.sel) vs. [`models/bpe.sel`](models/bpe.sel) at identical steps and attention FLOPs (`2.41–3.94` chars/token) |
| [`results/ladder/`](results/ladder/README.md) | Scaling across leak-filtered `2.23 GB` TinyStories: `A0` vs. `1..4`-gram tables, `A1` context-window sweep (`L=128`), and `A2` reaching **`0.3599 nats/char` (`0.519 bpc`)** |
| [`results/prototyping/`](results/prototyping/README.md) | 12 published transformer variants (`ALiBi`, `RMSNorm`, `ReLU^2`, `SwiGLU`, tied `codec`, `>>` WSD) across 55 M3 Ultra Metal runs with zero C++ compiler edits |
| [`results/epochs/`](results/epochs/README.md) | Why `2.41` passes on `400 MB` beat `45.2` passes on `22.5 MB`, plus unseen-split greedy LZ77 proof that `0.61 bpc` samples stock GPT-4 clauses rather than memorized stories |
| [`results/plays/`](results/plays/README.md) | Public-domain theatre as dialogue pretraining: `113` `CC0-1.0`-verified Standard Ebooks plays, the `2.71x`-pass elbow (`1.1647 nats/c`), zero RLHF disclaimers, and `100%` novel 32-grams |
| [`results/oasst2/`](results/oasst2/README.md) | 100%-human `OpenAssistant/oasst2` conversation trees (`1.0049 nats/c` @ `8.1x` passes) and single-pass `70.04M`-parameter `simplewiki` scaling (`1.0283` untouched `test`) |
| [`results/grpo/`](results/grpo/README.md) | Continual Predictive-Sentiment GRPO ([`models/grpo.sel`](models/grpo.sel)): clipped ratio + Schulman KL + SFT replay driven by user-prediction F1 and contextual `(u_t, a_t, u_{t+1})` reactions |
| [`results/silicon/`](results/silicon/README.md) | Closing the loop down to silicon: [`models/taught.sel`](models/taught.sel) soft-distills a multi-layer teacher back into `babytalk`'s 34,112-weight `Q5.11` `talk_lm.v` chip (`1.483 -> 1.430 nats/c`) |

See [`models/README.md`](models/README.md) for all four one-page `.sel` programs,
[`experiments/README.md`](experiments/README.md) for Metal sweep and interactive
REPL harnesses, and [`docs/`](docs/) for [`PLAN.md`](docs/PLAN.md),
[`DATA_LOADERS.md`](docs/DATA_LOADERS.md), and [`WORKPLAN.md`](docs/WORKPLAN.md).

## What is checked

- **Clean held-out text:** all `297` stories from `babytalk/corpus.txt` are hashed and dropped before sharding TinyStories; plays and conversation trees split strictly at whole-play / whole-tree boundaries.
- **Independent `float64` forward pass:** pure NumPy (`bigbabytalk/reference.py`) re-evaluates every saved checkpoint within `< 3e-7 nats/char` of Metal `f32` (`< 2e-14` against `metal-df64`).
- **No parrots:** Ladder A reports exact longest shared character runs across all `2.19B` training characters, and dialogue studies report exact greedy LZ77 splice factorizations (`bigbabytalk/provenance.py`).
- **Zero redistributed data:** third-party text, BPE vocabularies, binary shards, and `.npz` checkpoints are gitignored and built locally in `~/.cache/sel/` and `artifacts/`.

## Run it

```sh
pip install -e ".[train,test]"
python3 -m unittest discover -s tests -v

python3 -m bigbabytalk family-receipt --steps 850 --schedule-steps 850 --batch 24 --bpe-vocab 512
python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy

python3 experiments/train_and_chat.py --corpus plays --preset large --minutes 20
python3 experiments/train_and_chat.py --corpus oasst2 --preset large --minutes 12 --continual-rl
python3 experiments/train_and_chat.py --corpus simplewiki --preset max --minutes 120

python3 -m bigbabytalk compile-metal --model bpe --rung A0 --out artifacts/metal/bpe_a0.metal
```
