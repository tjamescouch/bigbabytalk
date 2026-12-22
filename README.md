# bigbabytalk

Scaling [babytalk](https://github.com/tjamescouch/babytalk) from a 34,112-weight
character transformer (`1.497 nats/char`) up to multi-layer character and byte-BPE
transformers on [TinyStories](https://arxiv.org/abs/2305.07759)—keeping every
model on one readable page of
[Selection Calculus (`sel`)](https://github.com/tjamescouch/sel) and compiling it
directly to Apple Silicon Metal shaders via
[`sel2metal`](https://github.com/tjamescouch/sel2metal).

| Program | Stream | Default $V$ (`tiny` / Ladder A) | Role |
| --- | --- | ---: | --- |
| [`models/char.sel`](models/char.sel) | `uint8` (`train.u8.bin`) | `65` / `96` | Character baseline: learns spelling and punctuation directly from raw bytes |
| [`models/bpe.sel`](models/bpe.sel) | `uint16` (`train.u16.bin`) | `512` / `4,096` | Byte-level BPE subword model: $\sim 2.4\text{--}3.8\times$ characters per token at identical window length $L$ |
| [`models/taught.sel`](models/taught.sel) | `(Xtr, Ytr, Ptr)` | `65` | Soft-distillation student targeting `babytalk`'s 34,112-weight Q5.11 Verilog FSM (`talk_lm.v`) |

See [`models/README.md`](models/README.md) for program-by-program diffs,
[`experiments/README.md`](experiments/README.md) for the Metal sweep and chat
harnesses, [`docs/PROTOTYPING.md`](docs/PROTOTYPING.md) for the 55-run ablation
notes, and [`docs/PLAN.md`](docs/PLAN.md) for the pre-registered Ladder A spec.

## One page of Selection Calculus

Both [`models/char.sel`](models/char.sel) and [`models/bpe.sel`](models/bpe.sel)
write training as `@` (argmin) over an $N_L$-layer pre-norm causal transformer,
with no device, autograd, or kernel annotations:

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

Soft selection `%[j; t] s[j]` weights index $j$ by $\exp(-s_j / t)$, so adding
`M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)` removes future tokens without a built-in
causal mask primitive.

To compare character models, subword models, and $n$-gram tables on one scale,
every model is scored in **nats per character** ($\mathrm{bpc} = \ell / \ln 2$).
Because canonical BPE encoding $\tau(s) = (t_1, \dots, t_M)$ maps string $s$
injectively into one token sequence among all sequences concatenating to $s$,
dividing token cross-entropy by target character count $\mathrm{Clen}[y_i]$ gives
an exact upper bound on character negative log-likelihood:

```math
-\frac{1}{\lvert s \rvert}\log P_\theta(s) \;\le\; -\frac{1}{\lvert s \rvert}\sum_{m=1}^{M}\log p_\theta(t_m \mid t_{\lt m})
```

```sel
tail_chars = E[(x, y) ~ Dte] +[i: L2..L-1] Clen[y[i]]
tail_loss  = (E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i])) / tail_chars
```

## Receipt 1: `char.sel` vs. `bpe.sel` at equal steps and attention FLOPs

On the 90/10 contiguous split of `babytalk/corpus.txt` ($229{,}854$ training
characters, $25{,}555$ held-out characters, BPE merges learned strictly on the
training split), `python -m bigbabytalk family-receipt` trains `char.sel`
($V = 65$) and `bpe.sel` ($V = 512$, $2.41$ chars/token) for $850$ steps at
batch size $B = 24$ and window width $L = 64$ tokens:

![Head-to-head family comparison: models/char.sel vs models/bpe.sel](figures/family_char_vs_bpe.png)

| Model | Params $N$ | Vocab $V$ | Chars / tok | Context (chars) | Held-out full ($\mathrm{nats/char}$) | Strided tail ($\mathrm{nats/char}$) | Tail ($\mathrm{bpc}$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-gram (`mumble`) | 65 | 65 | 1.00 | 1 | 3.0435 | 3.0435 | 4.3908 |
| 2-gram (`parrot`) | 4,225 | 65 | 1.00 | 1 | 2.2824 | 2.2824 | 3.2928 |
| 3-gram smoothed counts | — | 65 | 1.00 | 2 | 1.6645 | 1.6645 | 2.4014 |
| `babytalk` 1-layer `talk` | 34,112 | 65 | 1.00 | 16 | 1.4970 | — | — |
| 4-gram smoothed counts | — | 65 | 1.00 | 3 | 1.3529 | 1.3529 | 1.9518 |
| **`models/char.sel` (`tiny`, 850 steps)** | **111,360** | **65** | **1.00** | **64** | **1.3738** | **1.3369** | **1.9288** |
| **`models/bpe.sel` (`tiny`, 850 steps)** | **168,576** | **512** | **2.41** | **154.3** | **1.1413** | **1.1288** | **1.6284** |

- **Checkpoint SHA-256 (`step 850`):** `char` `c009bd7a7a4f...`, `bpe` `39746295b762...`
- **Longest verbatim training run ($4\times 200$ sampled chars vs. $229{,}854$-char train split):** `41` chars (`char.sel`, $94.9\%$ novel 16-grams) and `37` chars (`bpe.sel`, $89.3\%$ novel 16-grams), both below `docs/PLAN.md`'s 48-character threshold.

## Receipt 2: Trying 12 published variants in `.sel` on Apple Silicon Metal

`experiments/sweep_sel2metal.py` compiles 12 published schedule and architecture
edits (piecewise `>>` WSD schedules, ALiBi, `RMSNorm`, $\mathrm{ReLU}^2$,
iso-parameter `SwiGLU`, `QK-Norm`, tied `codec` embeddings, and label-smoothed /
Z-loss cross-entropy) straight through the C++20 `sel2metal` compiler with zero
compiler or autodiff modifications. For example, replacing learned positional
embeddings, `LayerNorm`, and `ReLU` with ALiBi, `RMSNorm`, and `SwiGLU`
(`r2_08`) changes only the `.sel` definitions:

```sel
slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)
alibi[h, i, j]    = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])
rms(x)            = x / sqrt(mean(x * x) + 1e-5)
silu(u)           = u * sigmoid(u)

ffn(dm, dhg) ? Wg[dhg, dm], bg[dhg], Wu[dhg, dm], bu[dhg], W2[dm, dhg], b2[dm] =
  map(\x. (\nx. x + W2 (silu(Wg nx + bg) * (Wu nx + bu)) + b2) (rms(x)))
```

![Preliminary: Prototyping published transformer variants in Selection Calculus](figures/sel_prototyping_preliminary.png)

What those 55 deterministic Apple M3 Ultra `metal-f32` runs do and do not show
([`docs/PROTOTYPING.md`](docs/PROTOTYPING.md)):

- **The compiler loop:** `3.3–4.1 s` per warm 850-step `tiny` run, bit-exact GPU reruns, and `< 5.8e-7 nats/char` agreement against an independent `float64` NumPy forward pass across all 12 architectures.
- **Schedule vs. architecture on `tiny` BPE (`V = 512`, `325` windows, `seeds = 0..2`):** Almost all of the drop from Round 1's `1.2811` cosine (`lr = 3e-3`) baseline comes from schedule tuning to 3-stage `>>` WSD (`1.0881 ± 0.0117`, `-0.193 nats/char`). Matched-schedule architecture edits add another `-0.017` to `-0.022 nats/char` (`1.0658 ± 0.0091` for `r2_08`, within `n = 3` seed spread and `~0.007` peak-LR sensitivity).
- **Transfer to raw characters (`models/char.sel`, `V = 65`, `797` windows, `seeds = 0..2`):** Under matched WSD-3 (`1.3166 ± 0.0138`), `ALiBi + ReLU^2` (`1.2667 ± 0.0016`) and `ALiBi + RMSNorm + SwiGLU` (`1.2516 ± 0.0050`) lower held-out loss by `0.050` and `0.065 nats/char` while using `3,796–4,096` fewer parameters.

## Receipt 3: One hour on an M3 Ultra, then a conversation

`experiments/train_and_chat.py` scales `r2_08` (`ALiBi + RMSNorm + SwiGLU`) up
to `2,167,552` weights ($N_L = 4, d_m = 192, d_{hg} = 512, L = 192, V = 1{,}024$,
$3.16$ chars/token) on `TinyStoriesV2-GPT4-valid.txt` (`26,900` train / `400`
val / `400` untouched test stories after dropping `babytalk` overlaps) for one
wall-clock hour on Apple M3 Ultra `metal-f32`:

- **`00:00–48:00` (Phase 1, raw TinyStories):** WSD warmup + `3e-3` plateau (`00:00–38:24`), followed by a `0.33x` LR cooldown (`38:24–48:00`) where held-out story loss reaches **`0.4793 nats/char` (`0.691 bpc`)**. Because the model has seen zero `User:` / `Baby:` turns up to minute 48, `chat_val` sits at `0.8095` and zero-shot chat prompts complete as mid-story dialogue (*`"I'm a generous castorn. I'm here to help you heal something."`*).
- **`48:00–60:00` (Phase 2, synthetic Story-Chat SFT cooldown):** Switching to training stories wrapped as `User:` / `Baby:` turns drops `chat_val` from **`0.8095` to `0.4784 nats/char`**, while raw story loss shifts to `0.5549` (**`0.5538 nats/char` / `0.7990 bpc`** on the untouched 400-story test split in `float64` NumPy; weights SHA-256 `d01487275333...` at step `50,049`).

![1-hour M3 Ultra training curve for r2_08](figures/chat_r2_08_curve.png)

At `60:00`, the script drops into a KV-cached terminal REPL. Below is the
**unedited first 6-turn session**, with every character shaded by the longest
verbatim training-set substring covering it (`21,485,036` training characters,
seen `45.2` times over the hour) and every vertical tick marking a greedy LZ77
splice boundary where zero training stories continue:

![Unedited first REPL session shaded by verbatim training-data span length](figures/chat_r2_08_provenance.png)

Two excerpts in inline Markdown (`<ins>...</ins>` marks verbatim spans $\ge 20$
chars, `**<ins>...</ins>**` marks $\ge 48$ chars, `len·N×` gives exact length and
training-set occurrence count, and **`∣`** marks each splice where no training
story continues):

> **`You > My name is James`**  
> Caterpillar<sub>11c·11×</sub> **∣** s," Mommy said, <sub>16c·2×</sub> **∣** pointing to the en<sub>18c·1×</sub> **∣** trance. <sub>8c·6×</sub> **∣** "What's inside?" <sub>17c·2×</sub> **∣** James a<sub>7c·10×</sub> **∣** sked, looking at <sub>17c·6×</sub> **∣** each other. "That<sub>17c·4×</sub> **∣** 's a pe<sub>7c·2×</sub> **∣** rfect toy!<sub>10c·1×</sub> **∣** " he shouted. "<sub>15c·10×</sub> **∣** I'm a r<sub>7c·1×</sub> **∣** egular toy<sub>10c·1×</sub> **∣** ," said Lily. "<sub>15c·21×</sub> **∣** <ins>Let's go home and play with </ins><sub>28c·2×</sub> **∣** it." The two <sub>13c·2×</sub> **∣** of them l<sub>9c·12×</sub> **∣** eft their <sub>10c·16×</sub> **∣** owners and <sub>11c·1×</sub> **∣** <ins>went home with a big smile on their faces.</ins><sub>42c·3×</sub>

> **`You > This has been real`** *(opening & closing splices)*  
> <ins>Every day he would go on </ins><sub>25c·1×</sub> **∣** his secret world<sub>16c·1×</sub> **∣** . One morning he w<sub>18c·3×</sub> **∣** <ins>ent to the park with his mom and his </ins><sub>37c·5×</sub> **∣** <ins>mom. She was very proud of him for </ins><sub>35c·1×</sub> **∣** being a good boy.<sub>18c·4×</sub> … Instead, s<sub>10c·26×</sub> **∣** <ins>omething unexpected happened! A big dog </ins><sub>40c·1×</sub> **∣** jumped out of the s<sub>19c·4×</sub> **∣** lide and took t<sub>15c·2×</sub> **∣** he slide b<sub>10c·9×</sub> **∣** ack to Tom. The b<sub>17c·1×</sub> **∣** oy caught the<sub>13c·3×</sub>

What the transcript and provenance map show directly:

- **What 2.17M weights learn well:** Clean sentence syntax, quote pairing, pronoun/character tracking (`James`, `Tim`, `Tom`), and mid-word subword splicing (`jumped out of the s` **∣** `lide`, borrowing `slide` from earlier in the context window).
- **Where 2.17M weights + 45 passes fall short:** Open-ended conversational questions (`"Who are you?"` without the exact `"Hello! Who are you?"` SFT greeting, or `"Can you tell me what's going on here?"` $\to$ `"That was the best part of him! The end."`) collapse back into story mode; local seams occasionally produce `"with his mom and his ∣ mom"`; and Turn 1 opens with an `81`-character stock TinyStories sentence (`2×` in train) before Turns 2–6 stay at `0%` $\ge 48$-char overlap (`90.3%–100.0%` novel 32-grams).
- **Eliminating multi-epoch cycling:** Passing `--corpus train --max-mb 400` (~490k stories, ~2.5–3 passes/hour) or `--corpus full` (`TinyStoriesV2-GPT4-train.txt`, `2.23 GB`, ~2.7M stories, `< 0.5` passes/hour) streams rotating `8M`-token windows without cycling; typing `/trace` in the REPL prints the live verbatim factor breakdown of any reply.

## Closing the loop: down to silicon, up Ladder A

- **Down to Q5.11 Verilog (`models/taught.sel`):** Soft distillation (`0.5 xent + 0.5 soft_xent`) transfers a multi-layer teacher back into the exact 34,112-weight `talk` student geometry ($L = 16, d_m = 64, d_k = 32, d_h = 128$) so exported weights run on `babytalk`'s `talk_lm.v` FSM with zero RTL edits.
- **Up the pre-registered scaling ladder (`docs/PLAN.md`):** Rungs `A0`–`A4` ($1.4\mathrm{M} \to 163\mathrm{M}$ parameters on the full $2.23\ \mathrm{GB}$ TinyStories train split) are pre-registered in `bigbabytalk/scaling.py` to fit the character-entropy floor $\ell_{\mathrm{tail}}(N, D) = E + A\,N^{-\alpha} + B\,D^{-\beta}$ (with single-pass `A0` + per-variant LR sweeps as the next empirical gate):

![Ladder A scaling curve](figures/ladder_a_plan.png)

## Run it

Install and run the offline unit + differential parity suite (`char`, `bpe`, `taught`, `r2_08`, and provenance factoring):

```sh
pip install -e ".[train,test]"
python3 -m unittest discover -s tests -v
```

Reproduce the `char.sel` vs. `bpe.sel` receipt or the 4-second/run Apple Silicon `sel2metal` ablation sweep:

```sh
python3 -m bigbabytalk family-receipt --steps 850 --schedule-steps 850 --batch 24 --bpe-vocab 512
python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy
```

Train `r2_08` (`2.17M` weights) for an hour and open the REPL (on the fast `22.5 MB` `valid` tier, a `400 MB` slice, or the full single-pass `2.23 GB` `train` corpus):

```sh
python3 experiments/train_and_chat.py --minutes 60
python3 experiments/fetch_tinystories.py --max-mb 400
python3 experiments/train_and_chat.py --corpus train --max-mb 400 --minutes 60
python3 experiments/train_and_chat.py --corpus full --minutes 60
```

Emit standalone `.metal` shaders (`f32` or double-float `df64`) or trace verbatim training spans on any checkpoint reply:

```sh
python3 -m bigbabytalk compile-metal --model bpe --rung tiny --shards artifacts/local_ts297_bpe --ckpt checkpoints/tiny_local_bpe --out artifacts/metal/bpe_tiny.metal
python3 experiments/trace_provenance.py
```
