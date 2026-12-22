# bigbabytalk

Scaling [babytalk](https://github.com/tjamescouch/babytalk) from a 34,112-weight
character transformer (`1.497 nats/char`) up to multi-layer character and byte-BPE
transformers on [TinyStories](https://arxiv.org/abs/2305.07759) and license-clean
human dialogue corpora—keeping every model on one readable page of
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
notes, [`docs/DATA_LOADERS.md`](docs/DATA_LOADERS.md) for the offline key-based
loader note, and [`docs/PLAN.md`](docs/PLAN.md) for the pre-registered Ladder A
spec.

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

## Receipt 3: One hour on TinyStories (`45.2x` vs. `2.41x` passes, `2.17M` weights)

`experiments/train_and_chat.py` scales `r2_08` (`ALiBi + RMSNorm + SwiGLU`) up
to `2,167,552` weights ($N_L = 4, d_m = 192, d_{hg} = 512, L = 192, V = 1{,}024$,
$\approx 3.15$ chars/token) for one wall-clock hour on Apple M3 Ultra
`metal-f32`. In these two initial TinyStories runs (`48` min raw TinyStories
pretraining with a `0.33x` WSD step-down at `38:24`, followed by a `12` min
synthetic Story-Chat SFT cooldown—since retired on non-dialogue corpora so
story-only checkpoints now stay in raw `Prompt >` completion mode), comparing
`22.5 MB` (`valid`, `45.2` passes) against a `400 MB` slice of `train`
(`487,320` stories, `2.41` passes) isolates the effect of multi-epoch repetition:

| 1-hour M3 Ultra run (`2,167,552` weights) | Train stories | Train chars | Steps (`60` min) | Passes | Pre-SFT story `val` min ($\mathrm{nats/c}$) | Post-SFT `chat_val` ($\mathrm{nats/c}$) | Post-SFT untouched `test` ($\mathrm{nats/c}$ / $\mathrm{bpc}$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `--corpus valid` (`22.5 MB`, `d0148727...`) | `26,900` | `21.5M` | `50,049` | `45.2x` | `0.4793` (`0.691 bpc`) | `0.4784` | `0.5538` / `0.7990` |
| **`--corpus train --max-mb 400` (`7d91cba0...`)** | **`487,320`** | **`392.6M`** | **`48,899`** | **`2.41x`** | **`0.4235` (`0.611 bpc`)** | **`0.3494`** | **`0.5153` / `0.7435`** |

![1-hour M3 Ultra training curves: 22.5 MB (45.2x) vs 400 MB (2.41x)](figures/chat_r2_08_curve.png)

Up to minute `14`, both curves track each other; once the `22.5 MB` run passes
~`14` epochs, it flattens near `0.493` (`0.4793` after cooldown), whereas the
`400 MB` stream keeps descending to **`0.4235 nats/char`** (`-0.0558 nats/char`
at identical parameter count and wall-clock time) and **`0.3494`** on
`chat_val` (`-0.1290 nats/char`).

Below are the **unedited REPL sessions** from both TinyStories checkpoints, with
every character shaded by the longest verbatim training-set substring covering it
and every vertical tick marking a greedy LZ77 splice boundary where zero training
stories continue:

![22.5 MB valid split (45.2 passes) unedited REPL session shaded by verbatim training-data span length](figures/chat_r2_08_provenance.png)

![400 MB train slice (2.41 passes) unedited REPL session shaded by verbatim training-data span length](figures/chat_r2_08_400mb_provenance.png)

Two excerpts in inline Markdown (`<ins>...</ins>` marks verbatim spans $\ge 20$
chars, `**<ins>...</ins>**` marks $\ge 48$ chars, `len·N×` gives exact length and
training-set occurrence count, and **`∣`** marks each splice where no training
story continues):

> **`You > My name is James`** *(`22.5 MB` run, Turn 3)*  
> Caterpillar<sub>11c·11×</sub> **∣** s," Mommy said, <sub>16c·2×</sub> **∣** pointing to the en<sub>18c·1×</sub> **∣** trance. <sub>8c·6×</sub> **∣** "What's inside?" <sub>17c·2×</sub> **∣** James a<sub>7c·10×</sub> **∣** sked, looking at <sub>17c·6×</sub> **∣** each other. "That<sub>17c·4×</sub> **∣** 's a pe<sub>7c·2×</sub> **∣** rfect toy!<sub>10c·1×</sub> **∣** " he shouted. "<sub>15c·10×</sub> **∣** I'm a r<sub>7c·1×</sub> **∣** egular toy<sub>10c·1×</sub> **∣** ," said Lily. "<sub>15c·21×</sub> **∣** <ins>Let's go home and play with </ins><sub>28c·2×</sub> **∣** it." The two <sub>13c·2×</sub> **∣** of them l<sub>9c·12×</sub> **∣** eft their <sub>10c·16×</sub> **∣** owners and <sub>11c·1×</sub> **∣** <ins>went home with a big smile on their faces.</ins><sub>42c·3×</sub>

> **`You > Hi I'm James.`** *(`400 MB` run, Turn 1 — ball $\to$ broken window arc)*  
> **<ins>Once upon a time, there was an adorable little boy named Tim. </ins>**<sub>62c·2×</sub> **∣** **<ins>He loved to play with his toy cars and trucks in the </ins>**<sub>53c·1×</sub> **∣** <ins>park. One day, he found a big red ball </ins><sub>39c·1×</sub> **∣** <ins>in his yard. Tim thought it would be fun to </ins><sub>44c·7×</sub> … <ins>hit a tall tree </ins><sub>16c·1×</sub> **∣** <ins>and broke a window. The window </ins><sub>31c·1×</sub> **∣** <ins>fell down and it broke</ins><sub>22c·1×</sub> **∣** <ins> into many pieces. Tim was very sad. He </ins><sub>40c·6×</sub> **∣** <ins>tried to fix the broken </ins><sub>24c·46×</sub> **∣** <ins>window, but it did not </ins><sub>23c·2×</sub> **∣** work. His mom sa<sub>16c·7×</sub> **∣** <ins>w him and came over. She saw the </ins><sub>33c·2×</sub> **∣** <ins>broken window and said, "</ins><sub>25c·3×</sub> **∣** Tim, you need to fi<sub>19c·5×</sub> **∣** x your hand.<sub>12c·1×</sub> **∣** <ins> You must be more careful next time</ins><sub>35c·2×</sub> **∣** <ins>." Tim nodded and promised to be more careful</ins><sub>45c·3×</sub> **∣**  with his toys.<sub>15c·3272×</sub>

What the two TinyStories runs and an unseen-split control check show directly:

- **Memorization vs. low-entropy TinyStories templates:** At first glance, the `400 MB` (`2.41`-pass) replies contain `68`- and `70`-character matches against their `392M`-character training shard. Scoring those exact two replies against the **disjoint, unseen `21.5M`-character `valid` split** (never seen by the `400 MB` model) yields the **same `68`- and `63`-character matches** (`" little boy named Tim. He loved to play with his toy cars and trucks"` and `". But then, something unexpected happened! A big wind came and "`). At `0.42 nats/char` (`0.61 bpc`), the model is not replaying a memorized story from `1.8` pretraining passes over `487k` stories—GPT-4's TinyStories generator itself repeats 60-character stock clauses across independent splits, and a lower-loss model samples closer to that modal ridge while holding multi-sentence plot state (`ball -> broke a window -> tried to fix the broken window -> mom saw the broken window`).
- **Why synthetic chat wrapping on story corpora was retired:** Even at `2.41` passes and `0.4235 nats/char`, open-ended conversational prompts (`"Hi I'm James."`, `"Are you alright little one?"`) still trigger third-person stories rather than free-form dialogue. `train_and_chat.py` now enables `User:` / `Baby:` chat SFT and chat REPL framing **only** when trained on datasets that natively contain dialogue turns.

## Receipt 4: Moving off TinyStories — 100% human multi-turn dialogue (`OpenAssistant/oasst2`, `4.20M` weights)

To test native multi-turn dialogue without LLM-distilled datasets (excluding
`allenai/soda` under OpenAI ToS and `smol-smoltalk` under Llama 3.1 naming /
GPT-4 `OpenHermes-2.5` provenance, with zero third-party data redistributed in
git), `python3 experiments/train_and_chat.py --corpus oasst2 --preset large --minutes 60`
trains `r2_08` `large` (`4,201,816` weights: $N_L = 4, d_m = 256, d_{hg} = 683, L = 256, V = 2{,}048$,
$3.05$ chars/token) on `OpenAssistant/oasst2` (`Apache-2.0`, `4,768` 100%
human-authored English conversation trees split at tree roots, `15.37M` training
characters):

| Milestone (`r2_08` `large`, `4,201,816` weights on `oasst2`) | Wall time | Step | Chars seen | Passes (`15.37M` tr) | `train` ($\mathrm{nats/c}$) | Held-out `val` ($\mathrm{nats/c}$ / $\mathrm{bpc}$) | Primary-path `chat_val` ($\mathrm{nats/c}$) | Untouched `float64` `test` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Generalization minimum** | **`10:45`** | **`4,984`** | **`124.5M`** | **`8.10x`** | **`0.8605`** | **`1.0049` / `1.450`** | **`0.9913`** | — |
| End of 60-min budget (`f176cba3...`) | `60:05` | `27,826` | `695.4M` | `45.24x` | `0.5748` | `1.2484` / `1.801` | `1.2290` | `1.3836` (`1.9961 bpc`) |

![1-hour M3 Ultra training & overfitting curve on 100% human OpenAssistant OASST2 (4.20M weights)](figures/chat_r2_08_oasst2_curve.png)

![Unedited 5-turn REPL session on OpenAssistant OASST2 shaded by verbatim training-data span length](figures/chat_r2_08_oasst2_provenance.png)

What the `oasst2` curve and its unedited 5-turn REPL session show side by side:

- **Clear `~8`-pass overfitting threshold at `3.66` chars/weight:** English `oasst2` is `15.37 MB`—roughly one character per weight-byte for a `4.20M`-parameter model. Held-out loss bottoms out at **`1.0049 nats/char` (`1.450 bpc`, `chat_val = 0.9913`)** after **`10m 45s` (`8.10` passes)**, then climbs steadily to `1.2484` (`untouched test = 1.3836 nats/char`) as `train` drops to `0.5748` across `45.24` passes. Keeping a `4.20M`-weight model in its generalizing regime takes either stopping near `--minutes 12` on `oasst2` alone or pairing it with `--corpus simplewiki` (`~20x` larger human Simple English Wikipedia + `Dolly-15k` + `oasst2`).
- **Overfitting high-entropy human Q&A (`~1.0–1.4 nats/char`) looks nothing like TinyStories (`~0.42 nats/char`):** Even after `45.24` passes, **`0%` of all `1,118` generated reply characters fall in `>= 48`-character verbatim training spans** (`max verbatim = 38` chars, `"s important to consider the following "`, vs. `28` chars in unseen `val+test`), and **`97.0%–100.0%` of 32-grams are novel**. Rather than replaying memorized paragraphs under nucleus sampling (`T = 0.72, top_p = 0.90`), an overfit `4.20M`-weight model on open-domain encyclopedia/coding/Q&A text splices every `4–15` characters across Markdown formatting (`- **Use ...** - **Elect**`), URL fragments (`googleapis.com/`), and invented citations (`"The Lottery" by Richard David Guard Muslin Trazma (1916)`).
- **Native conversational register (and human crowdworker artifacts):** Unlike TinyStories checkpoints, native dialogue training answers greetings and farewells in first/second-person dialogue (`"Hey there..."`, `"Okay, let me try to write a poem!"`, `"You are welcome, thank you"`, `"No problem!"`). At the same time, it inherits OASST2's human crowdworker quirks: volunteers roleplaying *Open Assistant* wrote `"I am Open Assistant, an open source large language model..."` by hand, and multi-turn trees occasionally leak prompter-style requests (`"Can you please provide me with a list of numbers..."` in Turn 5) into assistant turns.

## Closing the loop: down to silicon, up Ladder A

- **Down to Q5.11 Verilog (`models/taught.sel`):** Soft distillation (`0.5 xent + 0.5 soft_xent`) transfers a multi-layer teacher back into the exact 34,112-weight `talk` student geometry ($L = 16, d_m = 64, d_k = 32, d_h = 128$) so exported weights run on `babytalk`'s `talk_lm.v` FSM with zero RTL edits.
- **Up the pre-registered scaling ladder (`docs/PLAN.md`):** Rungs `A0`–`A4` ($1.4\mathrm{M} \to 163\mathrm{M}$ parameters on the full $2.23\ \mathrm{GB}$ TinyStories train split) are pre-registered in `bigbabytalk/scaling.py` to fit the character-entropy floor $\ell_{\mathrm{tail}}(N, D) = E + A\,N^{-\alpha} + B\,D^{-\beta}$ (with single-pass `A0` + per-variant LR sweeps as the next empirical gate):

![Ladder A scaling curve](figures/ladder_a_plan.png)

## Run it

Install and run the offline unit + differential parity suite (`char`, `bpe`, `taught`, `r2_08`, license-clean human loaders, and provenance factoring):

```sh
pip install -e ".[train,test]"
python3 -m unittest discover -s tests -v
```

Reproduce the `char.sel` vs. `bpe.sel` receipt or the 4-second/run Apple Silicon `sel2metal` ablation sweep:

```sh
python3 -m bigbabytalk family-receipt --steps 850 --schedule-steps 850 --batch 24 --bpe-vocab 512
python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy
```

Train `r2_08` on raw TinyStories prose (opens `Prompt >` completion REPL) or 100%-human multi-turn dialogue/Q&A (opens `You >` / `Baby >` chat REPL):

```sh
python3 experiments/train_and_chat.py --corpus train --max-mb 400 --minutes 60
python3 experiments/train_and_chat.py --corpus oasst2 --preset large --minutes 12
python3 experiments/train_and_chat.py --corpus simplewiki --preset large --minutes 60
```

Emit standalone `.metal` shaders (`f32` or double-float `df64`) or trace verbatim training spans and regenerate all receipt figures:

```sh
python3 -m bigbabytalk compile-metal --model bpe --rung tiny --shards artifacts/local_ts297_bpe --ckpt checkpoints/tiny_local_bpe --out artifacts/metal/bpe_tiny.metal
python3 experiments/trace_provenance.py
```
