# Signalling Games, Persistent Self-Identity, and Wake–Sleep Context Distillation (`emergent-inference`)

What happens when from-scratch [`src/models/bpe.sel`](../../src/models/bpe.sel) checkpoints trained purely on next-token prediction over TinyStories ([`results/ladder/`](../ladder/README.md)) are dropped into asymmetric two-player signalling games where neither agent holds enough information to solve the task alone?

This folder maintains the `bigbabytalk` side of our living cross-repository study with [`tjamescouch/emergent-inference`](https://github.com/tjamescouch/emergent-inference) (full chronological lab notebook in `emergent-inference`'s [`docs/RUNNING_LOG.md`](https://github.com/tjamescouch/emergent-inference/blob/main/docs/RUNNING_LOG.md)). Every objective function—cooperative game policy gradients (`emergent_game_bpe.sel`), discrete rate-distortion channel bounds (`menagerie_encoder.sel`), Crawford–Sobel cheap-talk equilibria (`menagerie_cheap_talk.sel`), and Wake–Sleep context distillation (`dream_bpe.sel`)—lives in pure Selection Calculus under `src/models/*.sel`, compiled to Apple Silicon Metal compute shaders by `sel2metal` and audited via AST-level knockouts in [`sel_mutator.py`](../../sel_mutator.py).

```math
\text{gap closed} \;=\; \frac{\text{payoff} - \text{floor}}{\text{ceiling} - \text{floor}},
\qquad
\mathcal{L}_{\text{dream}}(\theta) \;=\; \mathbb{E}\!\left[\frac{1}{L}\sum_{i=0}^{L-1} \Big(m^{(d)}_i\big(c_i\,\ell_i(\theta) + \beta\,D_{\mathrm{KL}}(\pi_{\mathrm{ref}}\,\|\,\pi_\theta)_i\big) + \alpha_{\mathrm{sft}}\,m^{(\mathrm{sft})}_i\,\ell_i(\theta)\Big)\right]
```

<img src="emergent.png" width="880" alt="Unified Persistent Twin Kids (Lily & Sam, 23.01M bpe.sel): 100% weight-baked self-name, de se pronouns, and 5x5 Latin-holdout split-basket arithmetic">

---

## 1. Public-Language Emergence Across the Ladder A Scaling Curve (`2.93M` $\rightarrow$ `84.29M`)

In `Animal 2` (*Grid with a Map*), the Speaker sees a global four-way hazard and goal map ($H > 11$ bits) while the Listener stands at a local crossroad with a private safe/trap shade polarity and receives at most $k = 3$ plain-English words from a 32-word shared pool (`SHARED_VOCAB_32`). Without training, even our `84.29M` `A2_80M` checkpoint sits at `31.0%` (`25.0%` four-way floor) because combining two hidden goal corridors and road shade with a private trap rule requires an explicit three-word convention.

Training each Ladder A checkpoint on Apple Silicon Metal (`sel2metal --backend metal-f32`, native $L = 128$) uncovered a sharp transition between **private dialect efficiency** at `2.93M` and **zero-drop public English** at `23.01M`:

| Ladder A base checkpoint | Total / core $N$ | Pretraining `tok/core-N` | `A1` silence floor | Live 2-agent accuracy | `A6` fresh partner (stranger!) | `A3` message shuffle | `A12` listener lobotomy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A2_1M4` (`0.406 nats/c`) | `2.93M` / `1.35M` | `412` *(overtrained)* | `32.5%` | **`96.9%`** *(vs. `49.4%` 1-agent `A2`)* | `55.6%` (`-41.2` pt drop) | `25.6%` | `47.5%` |
| **`A2_20M` (`0.323 nats/c`)** | **`23.01M` / `19.34M`** | **`28.8` *(Chinchilla-balanced)*** | `26.9%` | **`100.0%`** | **`100.0%` (`0.0` pt drop)** | `26.2%` | `50.6%` |
| `A3_40M` (`0.305 nats/c`, `4x`) | `44.63M` / `39.92M` | `88.2` | `30.0%` | `60.0%` *(fixed-LR overshoot)* | `55.0%` (`-5.0` pt drop) | `25.6%` | `48.8%` |
| `A2_80M` (`0.295 nats/c`) | `84.29M` / `78.00M` | `7.2` *(1-pass starved)* | `27.5%` | `60.6%` *(fixed-LR overshoot)* | `76.9%` | `29.4%` | `45.0%` |

Two structural lessons stand out from this sweep:

- **The channel bottleneck beats single-agent full information at `2.93M`:** At equal optimizer steps, two cooperating `2.93M` models (`96.9%`) outperformed a single `2.93M` model given *all* map and crossroad sentences in one window (`49.4%`) by **`+47.5` points**, because compressing the map into three words (`"up right light"`) strips away surface prose distractors and delivers the exact three causal bits to the listener.
- **Chinchilla-balanced pretraining aligns the optimal code with public English:** While `2.93M` partially drifted into partner-specific phrasing (`55.6%` with a stranger) and un-scaled `lr = 2.5e-4` partially overshot on wider `44.6M` / `84.3M`, the `23.01M` **`A2_20M`** checkpoint (`~28.8` tokens per core weight) converged to **`100.0%` live accuracy and `100.0%` zero-drop intelligibility with a stranger**, collapsing cleanly to `26.2%` when whispers were shuffled (`A3`) and `50.6%` when the listener's local trap polarity was hidden (`A12`, exact theoretical single-agent cap `50.0%`).

Separately, expressing Crawford and Sobel's (1982) biased-adviser game in pure Selection Calculus (`menagerie_cheap_talk.sel`) reproduced the exact analytical equilibrium vocabulary staircase across all seven conflict-of-interest biases (`12 -> 5 -> 4 -> 3 -> 2 -> 1 -> 1` surviving words, matching `[0.130, 0.630]` at `b = 0.120`), while coupled neural RL on 4-pass `A3_40M` coarsened its active English vocabulary from `4` words (`1.97` bits, `100.0%`) at `b = 0` down to `2` words (`0.75` bits, `52.5%`) at `b = 1.0`.

---

## 2. Unified Persistent Twin Kids (`Lily` & `Sam`): Weight-Baked Self-Identity, Pronouns, and Split-Basket Math

Taking `A2_20M` (`23,012,864` weights) as our base individual, we asked whether speaking, listening, conversational chat, first/second/third-person pronouns, and two-step mental arithmetic could live inside **one single `.npz` weight matrix per child**—creating two distinct persistent individuals, **`Lily`** (`lily_unified.npz`) and **`Sam`** (`sam_unified.npz`), with **zero system-prompt persona headers**:

1. **Weight-baked self-name (`100.0%` on identical input tokens):** Given the exact same input tokens `"What is your name?" asked James.\n`, `lily_unified.npz` answers `"My name is Lily."` and `sam_unified.npz` answers `"My name is Sam."` (`100.0%` across all five unprompted identity checks, including `"Are you Lily?"` $\rightarrow$ `"No, I am Sam! Lily is my friend."`), while retaining `100.0%` (`Sam -> Lily`) / `76.7%` (`Lily -> Sam`) three-word map play in the same weights.
2. **Perspective-shifting pronouns (`I / you / my / your / he / she`):** When `Lily` whispers `"my four your two"` (never naming `"Lily"` or `"Sam"`) and `Sam` reads `"Sam found one more star. Question: How many stars do I have now?"` (with no prompt stating that `"I"` is `Sam`), `sam_unified.npz` resolves `"your"` and `"I"` to `"Sam"` inside its own weights (`48.3%` pure *de se* count accuracy; **`51.7%`** overall live pronoun resolution vs. `21.7%` `A1` silence and `17.5%` `A3` shuffle, transferring zero-shot to **`45.8%`** on unseen bystander names `Jack, Lucy, Max, Nora`).
3. **Mental arithmetic vs. single-token sum lookup (`5x5` Latin-transversal holdout):** When the speaker mentally reduces a two-step basket story (`"started with five and gave away two"` $\rightarrow$ `"my three"`, **`83.3%–85.0%`** Step-1 accuracy) and the listener combines `"my three"` with its private basket $y \in \{1..5\}$, relational comparison (`more / less / same`) generalizes seamlessly from **`80.0%` seen to `78.3%` on `A15` withheld pairs**. By contrast, on our exact `5x5` permutation holdout `{(1,4), (2,2), (3,5), (4,1), (5,3)}`, single-token addition hit **`69.2%` on the 20 seen pairs** (`+42.5` pts over the `26.7%` floor) and **`0.0%` exact (`±1` nearest neighbor, e.g. `3 + 5 -> seven`) on all 5 withheld sums**, proving that single-token answers force a `23M` transformer to memorize a `20`-cell addition table rather than execute multi-step counting.

---

## 3. Wake–Sleep Context Distillation (`dream_bpe.sel`), Open-World Vocabulary Growth, and Operational Theory of Mind

Extending [`src/models/dream.sel`](../../src/models/dream.sel) ([`docs/DREAM.md`](../../docs/DREAM.md)) to BPE multi-agent play (`dream_bpe.sel` in `emergent-inference`), we paired confidence-weighted Student cross-entropy on unlabelled daytime Wake deductions with a clipped Schulman reverse-KL tether and multi-task identity replay (`SelMutator` knockouts `dream_anchor_off` and `dream_no_replay`), uncovering three concrete mechanisms and a sharp **circuit-depth dichotomy** under context distillation:

<img src="wake_sleep_village.png" width="880" alt="Wake-Sleep breakthroughs on 23.01M bpe.sel: 83% 1-token Dream-distilled OOD addition, 100%-precision A5 village vocabulary ratchet, and 100% unseen-name Operational Theory of Mind">

- **Cracking `0.0%` `A15` withheld addition (`0.0% -> 75.0%` Wake scratchpad $\rightarrow$ `83.0%` 1-token Dream intuition with zero unseen oracle labels):** Where implicit stopping over-counted by `+1` step (`0.0%` OOD) and goal-coupled `{k}=={x}:{y+k}` lacked joint `(x, x+y)` support on the `5x5` Latin transversal, decoupling the scratchpad into two independent Markov registers (`count y left x -> count y+1 left x-1 -> ... -> left zero . Answer:`) jumped `Sam`'s zero-shot accuracy on the `5` withheld pairs from **`0.0%` to `75.0%`** (while direct 1-token accuracy before sleep remained **`4.0%`**). Running `80` steps of `dream_bpe.sel` on unlabelled daytime play (**never reading `optimal_action`**) compiled `Sam`'s `50`-token finger counting into **fast 1-token zero-scratchpad intuition at `83.0%` on the 5 withheld pairs** (`11.0%` under `A3` shuffle, `27.0%` under `A12` basket lobotomy).
- **Zipf prior collapse, variance inflation, and `100%`-precision `A5` vocabulary pruning in a 4-room Village:** Mixing `8` needed craft nouns (`key, door, apple, water, fire, wood, rope, bell`) with `8` high-prior TinyStories fluff words (`pillow, ribbon, shiny, cloud, smile, song, magic, soft`), uncalibrated forward `log P(w | scene)` collapsed onto `"ribbon ribbon"` and z-scored `÷ col_sd` amplified `1e-3`-nat noise on fluff words. Switching to **unscaled forward Pointwise Mutual Information (`log P(w | scene) - \mu_w`) + `A5` leave-one-out deletion cost** rejected **all `8` fluff distractors (`100.0%` precision)**—recovering `7 / 8` craft nouns (`99.0%` quest accuracy) against ground-truth rooms while promoting `'water'` (`25.8% -> 31.7%`) under a `60`-step self-supervised full-context Wake Teacher.
- **Operational Theory of Mind (`22.5% -> 100.0%` on seen AND `100.0%` on `A15` unseen speaker names) vs. 1-token circuit depth:** Replacing proper-noun `Think:` traces (`38.3%` seen / `29.2%` unseen) with structural speaker-slot indexing (`Think: light is <shade>; trust first|second; map is ...`) jumped *Honest Brain, Traitor Brain* from **`22.5%` cold-start to `100.0%` (`120/120`) on seen speakers and `100.0%` (`120/120`) zero-shot on `8` unseen speaker names**—dropping to **`50.8%`** when the room's lantern was hidden (`A12`, matching the `50.0%` theoretical blind-trust cap) and **`25.0%`** under `A3` whisper shuffle. Yet distilling that `100.0%` ToM teacher into 1 token via `dream_bpe.sel` left 1-token accuracy at **`20.8%`**, contrasting sharply with `Exp 1` (`4.0% -> 83.0%`) and isolating irreducibly multi-hop indirection that an 8-layer forward pass cannot collapse without test-time chain-of-thought tokens.

---

## 4. Lossless `4.53x` Tensor Upscaling (`23.01M` `L = 128` $\rightarrow$ `104.18M` `Big-Lily` `L = 512`)

Using `bpe.sel`'s `norm([x, x]) == [norm(x), norm(x)]` invariance, antisymmetric Twin-Head/Twin-FFN HyperCloning (`0.5 * [W + δ, W - δ]`), identity-residual depth interleaving (`NL = 8 -> 10`), and prefix-exact `P[0:128]` context expansion (`L = 128 -> 512`), we embedded `23.01M` `Lily` into **`104,181,504`-weight `Big-Lily`** with **`4.44e-14` `float64` Step-0 logit parity**—retaining **`100.0%` weight-baked self-name** and **`100.0%` 3-word Trap-Map play** at both Step 0 and Step 120. In a 6-minute (`120`-step, `2.95 s/step` on M3 Ultra Metal) `L = 512` pilot, held-out TinyStories token NLL across the newly opened `positions 256..511` dropped **`7.811 -> 3.012` nats/tok (`121x` perplexity reduction)** and 4-round Fog-Liar jumped `12.5% -> 56.2%` (`25.0%` when truncated to `128` tokens), while our `A3` history-flip control (`53.1%`) honestly verified that `120` steps (`0.007` tok/weight) wired Round-4 position `~275` candidate filtering (`50%` cap) rather than `300`-token induction heads (`~3,000–6,000` steps needed to finish cooling `positions 256..511` from `3.01` to `~1.27` nats/tok).

---

## 5. Transformer Surprise Blindness (`+5.46` Nats Latent vs. `50.0%` Verbal), the Interoceptive Nerve, and Reversible Grammar & Tense (`Animals 10–13`)

Testing `104.18M` `Big-Lily` (`L = 512`) on exact bag-of-BPE-subword-deranged Jabberwocky non-words (`0.0%` subword unigram baseline) revealed **Transformer Surprise Blindness**: Step-0 `Big-Lily` already separates unseen `A15` real vs. Jabberwocky words internally at **`95.5%` 2AFC accuracy (`+5.46` nats real > fake)**, yet verbal `Answer: yes / no` sat at **`50.0%` chance** because untied causal prefill never feeds output surprise back into `h_{t+1}`. Routing her own self-computed internal subword cohesion (`smooth` vs. `jarred`, zero external oracle labels) back into the prompt as an **interoceptive surprise nerve** lifted verbal `A15` unseen word accuracy from **`47.7%` to `72.7%`** as `positions 256..511` TinyStories NLL cooled further from `3.012` to `1.932` nats/tok. In parallel, `85` Metal steps (`~1.25 s/step` after capping `measure` rows to `16`, cutting peak `L = 512` evaluation VRAM `74x`) lifted unseen `A15` reversible grammar (`50.0%` exact word-multiset floor) from **`47.5%` to `69.2%`**—led by **`100%`-word-identical Subject vs. Object Relative Clauses (`46.7% -> 93.3%`)** and Active vs. Passive (`40.0% -> 66.7%`)—while pairing tense-slot `Think:` traces with direct answers lifted unseen `A15` adverb-free irregular & regular verb tense world-state (`33.3%` floor) from **`24.4%` zero-shot to `83.3%`**.

---

## 6. `201.94M` `Bigger-Lily` (`NL = 20, L = 2048`), Operational Theory-of-Mind Jump (`38.6%` $\rightarrow$ `81.8%`), Menagerie `Animals 15–22`, and the Summary-Free `Kindera` Harness

Scaling `104.64M` `Big-Lily` (`L = 1024`) to **`201,940,480`-weight `Bigger-Lily` (`NL = 20, L = 2048`, `0.36856` strided tail / `0.36263` full-window nats/char after 24 damped Mac Studio DiLoCo rounds; [`results/diloco/`](../diloco/README.md))** and blending `43` strictly modern CC0 prose plays with our 12-subject zero-distillation `TemplateGrammar` schoolhouse drove four major empirical findings across [`tjamescouch/emergent-inference`](https://github.com/tjamescouch/emergent-inference) (`results/bigger_lily_202m_l2048/`) and [`tjamescouch/kindera`](https://github.com/tjamescouch/kindera):

1. **11-Rung Deictic & Non-Spatial Theory of Mind (`Animal 15`, `44` unseen `A15` probes, `25.0%` floor):** Overall unseen accuracy jumped **`+43.2` percentage points from `38.6%` (`Round 10`) to `81.8%` (`36/44` at `Round 24`)**, reaching **`100.0%` (`4/4`)** across six distinct mental-state rungs: `who_am_i` (unintroduced-visitor epistemic humility + introduced partner recall), `what_are_you_thinking`, `what_am_i_thinking` (1st-order false belief), `i_notice_you` (pragmatic cues & hidden surprises), 2nd-order non-spatial `recursive_belief`, and `metacognitive_confidence` (recognizing underdetermined clues).
2. **2-Player Taboo Charades & Signed-Point World Navigation (`Animal 21`, `+10` / `-10` pts):** Formalized as a `64`-world asymmetric 2-player game (`6.00`-bit world $>$ `3.00`-bit taboo functional clue channel; `100.0%` / `+10.0` pts 2-player Oracle vs. `25.0%` / `-5.0` pts Blind Navigator and `0.0%` / `-10.0` pts keyword-salience trap). Evaluated zero-shot before any `charades_nav` training, Round-24 `Bigger-Lily` scored **`43.8%` (`+60` points above random expectation)** and **`75.0%` (`+20` net points) on `negation_hazard_instruction`** (rejecting `"do NOT"` hazard echoes).
3. **Contrastive `.sel` Width Type-Checking (`100.0%` zero-shot on unseen dimensions) & Iterative Hole-Patching (`Animals 20 & 22`):** While single-snippet `.sel` compile checks tied at `50.0%` due to Yes/No response-polarity bias, `Animal 22` (`contrastive_sel_width_pair`) paired valid and mismatched `.sel` pipelines side-by-side on unseen widths `{80, 112, 144, 176}` and scored **`100.0%` (`4/4`, `0.0%` trap)**—proving `Bigger-Lily`'s weights track `>>` stage-width compatibility. Simultaneously, `Animal 20` (`1,650`-token verbatim held-out corpus reading comp: **`50.0%` TinyStories vs. `12.5%` modern CC0 plays**), the `1x vs. 2x` Multi-Turn Memory Curve (**`50.0%` at `2x, lag=12` vs. `0.0%` at `1x, lag=12`**), and `Animal 22` isolated her active `~400`-token multi-speaker horizon and pre-Faker interlocutor-name (`"Maya"`) holes, directly feeding our unchunked `40`-turn play windows, BPE-Dropout, and name-retraction curriculum rungs.
4. **`Kindera` (`4,000`-Character Cloud-Free, Summary-Free Harness):** Forked into [`tjamescouch/kindera`](https://github.com/tjamescouch/kindera) with `-7,020` lines of external cloud APIs and stream summarizers removed (`0` external API references, `241`-char boot prompt capped at `<= 20%` of budget, atomic FIFO `SlidingMemory` with verbatim `~/.kindera/pages/` archival, native-BPE loopback server on `127.0.0.1:8421`, and `< 0.1 ms` zero-token prosodic 3D VRM avatar lip-sync).

## Reproduce & chat interactively

```sh
# In sibling clone https://github.com/tjamescouch/emergent-inference:
pytest -q
python3 scripts/ablate_sel.py --model dream_bpe --named dream_no_replay --diff --validate
python3 scripts/chat_twins.py
```
