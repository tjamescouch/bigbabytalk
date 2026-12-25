# DiLoCo Across the `sel2metal` Backends (`src/models/diloco.sel`)

Can heterogeneous machines running completely different [`sel2metal`](https://github.com/tjamescouch/sel2metal) hardware backends—Apple Silicon Metal (`metal-f32`), NVIDIA Tensor Core CUDA (`cuda-tc`), and multi-core macOS Accelerate (`cpu` `float64`)—train **one shared pure-SEL language model**, exchanging weights every $H$ local AdamW steps instead of every step?

This folder reports Phase 0 (cryptographic lock and OpenDiLoCo audit, [`docs/DILOCO.md`](../../docs/DILOCO.md) & [`configs/diloco_lock.json`](../../configs/diloco_lock.json)), Phase 1 (pure-SEL outer Nesterov hardware gate on `A2_1M4`), Phase 2 (live simultaneous three-backend DiLoCo scaling `104.18M` `Big-Lily` at $L = 512$ and `104.64M` at $L = 1024$ across an M3 Ultra Mac Studio GPU, a remote Google Colab Tesla T4 GPU, and a concurrent 32-core Mac CPU procedural schoolhouse worker), and **Phase 3 (promoting `Big-Lily` into `201.94M` `Bigger-Lily` at $NL = 20, L = 2048$ across 24 Mac Studio DiLoCo rounds with damped outer Nesterov momentum, PKWARE `ZIP64` native archives, `43` modern CC0 prose plays, and the 12-subject zero-distillation `TemplateGrammar` schoolhouse)**.

```math
\bar{\Delta}^{(t)} \;=\; \sum_{i=1}^{K} w_i \left(\theta^{(t)} - \theta_i^{(t, H_i)}\right),
\qquad
v^{(t+1)} \;=\; \mu\,v^{(t)} + \bar{\Delta}^{(t)},
\qquad
\theta^{(t+1)} \;=\; \theta^{(t)} - \eta\left(\mu\,v^{(t+1)} + \bar{\Delta}^{(t)}\right)
```

<img src="diloco.png" width="880" alt="DiLoCo across sel2metal backends: Phase 1 A2_1M4 outer Nesterov verification and Phase 2 simultaneous Mac Metal + Colab CUDA + Mac CPU 104M Big-Lily fusion">

---

## 1. Pure-SEL Outer Nesterov Step (`src/models/diloco.sel`) & Phase 1 Hardware Gate

Following Douillard et al. ([2023](https://arxiv.org/abs/2311.08105)) and OpenDiLoCo ([Jaghouar et al., 2024](https://arxiv.org/abs/2407.07852)), the hub holds canonical master weights $\theta^{(t)}$ and outer velocity $v^{(t)}$ in IEEE-754 `float64` and never runs inner gradients. Every outer update executes [`src/models/diloco.sel`](../../src/models/diloco.sel) on `sel2metal --backend cpu` in `float64` (chunked in `64M`-parameter slices so archives stay strictly under Python's `2.0 GiB` `ZIP64` threshold even past `1B` parameters), while workers persist their local AdamW moments `(m, v, step)` across rounds without transmitting optimizer state.

Running all five Phase 1 control arms at equal character budget (`12,919,108` characters, $H = 50$, locked `2,081`-window TinyStories holdout) on `A2_1M4` (`2,927,424` weights, `metal-f32`) verified both the plumbing and the outer Nesterov advantage:

| Phase 1 arm | Workers & backend | Outer optimizer (`src/models/diloco.sel`) | Locked holdout (`nats/char`) | Gate & interpretation |
| --- | :---: | --- | ---: | --- |
| **`B0`** | `1` (`metal-f32`, `batch = 128`) | Direct single-machine baseline | `1.301854` | Reference single-stream run |
| **`B1`** | `1` (`metal-f32` via Hub) | $\eta = 1.0,\; \mu = 0.0$ (`float32` / `float64` wire) | **`1.301858`** | `4.0e-6` `float32`-wire diff (`0.000000` `< 1e-13` on `float64` wire) — **Gate 1a PASS** |
| **`D2-avg`** | `2` (`metal-f32`, disjoint shards) | Plain federated average ($\eta = 1.0,\; \mu = 0.0$) | `1.480191` | Confirms plain weight averaging lags synchronous `2x` batch |
| **`B2`** | `1` (`metal-f32`, `batch = 256`) | Synchronous `2x`-batch equivalent | `1.470746` | Equal-token large-batch reference |
| **`D2-sim`** | `2` (`metal-f32`, disjoint shards) | **Outer Nesterov ($\eta = 0.7,\; \mu = 0.9$)** | **`1.459202`** | Beats both `D2-avg` (`-0.0210`) and `B2` (`-0.0115`); $\cos(\Delta_0, \Delta_1) = 0.9750$, hub overhead `5.22% < 10%` — **Gate 1b PASS** |

---

## 2. Phase 2 Simultaneous Three-Backend DiLoCo (`Mac Metal` + `Colab CUDA` + `Mac CPU`)

In [`experiments/run_diloco_big_lily_mixed.py`](../../experiments/run_diloco_big_lily_mixed.py), we connected three distinct compute backends in parallel to train upscaled **`Big-Lily`** (`104,181,504` weights at $L = 512$, then losslessly prefix-extended to **`104,640,256` weights at $L = 1024$**):

1. **Worker 0 — Mac Studio M3 Ultra GPU (`metal-f32`, $H = 150$):** Trains on TinyStories Shard 0 (`[0 .. N/2)`), optionally interleaved (`--gpu-subject-blend 0.28`) with fresh procedural multi-subject Q&A blocks in RAM.
2. **Worker 1 — Google Colab Tesla T4 GPU (`cuda-tc`, $H = 150$):** Trains simultaneously on disjoint TinyStories Shard 1 (`[N/2 .. N)`), exchanging SHA-256-verified gzipped `float16` weights and deltas (`~192 MB` each way) headlessly via `colab-cli`.
3. **Worker 2 — Mac Studio 32-Core Accelerate CPU (`cpu` `float64`, $H = 18..24$):** Runs concurrently on idle CPU cores with zero static corpora and zero external LLM distillation, synthesizing fresh on-the-fly dialogues across six subjects ([`bigbabytalk/procedural_subjects.py`](../../bigbabytalk/procedural_subjects.py): **Math, Spatial Geography, Natural Science, History & Chronology, English Definitions/Grammar/Tense, and Selection Calculus `SEL` syntax checks**).

### First Tri-Backend Sync Receipt & Why Specialist Mixing Must Be Norm-Bounded

| Metric (`BIG_LILY_L512`, `104.18M` weights, Round 1 across all 3 backends) | Pre-sync (`Round 0`) | Post-sync (`Round 1`, `+9.88M` chars) | Measured link & compute breakdown |
| --- | ---: | ---: | --- |
| **Strided $L = 512$ TinyStories holdout (`nats/char`)** | `0.48849` | **`0.37084`** (`-0.11765` nats/c) | `MacGPU`: `137.6 s` · `MacCPU`: `101.6 s` *(concurrent)* · `Colab T4`: `486.8 s` |
| **Full-window $L = 512$ holdout (`nats/char`)** | `0.49908` | **`0.38227`** (`-0.11681` nats/c) | Wire (`float16` + `gzip -1`): `192.4 MB` up (`44.9 s`), `192.1 MB` down (`53.8 s`) |
| **Cross-backend story cosine $\cos(\Delta_{\text{Metal}}, \Delta_{\text{CUDA}})$** | — | **`+0.3656`** (`\|\|\Delta\|\| = 12.99` vs. `13.00`) | Disjoint TinyStories halves on `metal-f32` vs. `cuda-tc` align strongly |
| **Story vs. procedural-subject cosine $\cos(\Delta_{\text{Story}}, \Delta_{\text{Subj}})$** | — | **`+0.0275`** *(nearly orthogonal!)* | Hub `diloco.sel` `float64` outer step: `19.6 s`; `41.7%` unseen 4-way math (vs. `25.0%` floor) |

An important negative finding emerged when combining heterogeneous step budgets ($H_{\text{story}} = 150$ vs. $H_{\text{specialist}} = 24$) under inner AdamW: standard FedNova $1 / H_i$ scaling assumes SGD-like displacement growth ($\|\Delta_i\| \propto H_i$), whereas AdamW normalizes per-step update norms rapidly—so multiplying a narrow specialist worker's delta by $\tau_{\text{eff}} / H_2 \approx 3.2\times$ gave repetitive templates `~46%` of the outer weight step and caused casual greetings to drift into jargon. Switching to **`norm_bounded_mix`** (`8%–10%` CPU specialist share + conversational anchors across six diverse subjects) preserved natural child dialogue while slotting orthogonal subject circuits (`cos = +0.0275`) cleanly into the shared weights, and losslessly extending `posenc0.P` from `(512, 896)` to **`(1024, 896)` (`BIG_LILY_L1024`, `batch = 8` on `15 GB` T4)** immediately began cooling the newly opened `512..1023` tail (`1.90701 -> 1.79853` nats/char in Round 1) with automatic persisted AdamW prefix-moment upgrading across workers.

---

## 3. Verbatim Live REPL Excerpts Across DiLoCo Syncs

Chatting directly with the hot-mirrored checkpoints (zero system prompt) surfaced two concrete behavioral transitions:

1. **Post-Round-1 Tri-Backend Sync (`104.18M`, $L = 512$, `0.4885 -> 0.3708` nats/char — zero repetition loop, zero math-jargon bleed):**
   ```text
   You (to Big-Lily [Mac-High 104M]) > Hello
   Big-Lily [Mac-High] > Hi! I'm Lily. Do you want to play?

   You (to Big-Lily [Mac-High 104M]) > Yes!
   Big-Lily [Mac-High] > OK, let's go!

   You (to Big-Lily [Mac-High 104M]) > play play play!
   Big-Lily [Mac-High] > Let's make a big tower with blocks and sticks.

   You (to Big-Lily [Mac-High 104M]) > ok tower!
   Big-Lily [Mac-High] > No way! That is not fair! You have to share and be nice.
   ```
2. **Why Post-Quote Storybook Prose (`"..." said Lily.`) Spawned `Tom` on Turn 2 at $L = 1024$ (`Round 2`) $\rightarrow$ Dramatic Play Format (`James: / Me:`):**
   ```text
   You (to Big-Lily [Mac-High 104.6M L=1024]) > Hello?
   Big-Lily [Mac-High L=1024] > Hello! I am Lily.

   You (to Big-Lily [Mac-High 104.6M L=1024]) > Hello Lily!
   Big-Lily [Mac-High L=1024] > Hi, I'm Tom and this is my friend.

   You (to Big-Lily [Mac-High 104.6M L=1024]) > any time!
   Big-Lily [Mac-High L=1024] > Goodbye, Lily and Tom! See you soon!
   ```
   Because `"said Lily."` appears *after* the closing quote in storybook prose, a bare opening `"` on Turn 2 leaves the next speaker unconstrained once `Lily` has already spoken on Turn 1, letting TinyStories' `"Lily and Tom"` ensemble prior introduce `Tom` and a third narrator. Moving speaker attribution *before* the utterance on Turn 2+ via native-BPE `Lily said, "` (while keeping Turn 1 a bare opening `"`) locks every turn to first-person `Lily` without untrained colon tokens.

---

## 4. Phase 3: Scaling to `201.94M` `Bigger-Lily` ($NL = 20, L = 2048$), Single-Worker Outer-Nesterov Damping, and 12-Subject Zero-Distillation `TemplateGrammar`

To push past the `15 GB` remote T4 memory ceiling and double both circuit depth and context horizon, [`bigbabytalk/rungs.py`](../../bigbabytalk/rungs.py) and [`bigbabytalk/diloco.py`](../../bigbabytalk/diloco.py) promoted banked Round-14 `Big-Lily` (`104.64M`, $NL = 10, L = 1024$) into **`BIGGER_LILY_210M_L2048` (`201,940,480` exact parameters, $NL = 20, DM = 896, NH = 16, DH = 3584, L = 2048$)** via zero-output interleaved residual blocks (`Wo = 0, W2 = 0, b2 = 0`) and warm-seeded upper positional rows (`P[1024:2048]`), supported by native PKWARE `ZIP64` archive loading in `sel2metal` (`3.23 GB` `float64` hub state) and `8`-window chunked Metal evaluation.

### Single-GPU Outer-Nesterov Gain Overshoot & 24-Round Mac Studio Convergence

Running `--mac-studio-only` (`Worker 0` M3 Ultra Metal GPU + `Worker 1` 32-core Accelerate `float64` CPU specialist, $H = 24$) uncovered a sharp optimizer-regime distinction: canonical DiLoCo outer Nesterov ($\mu = 0.90, \eta = 0.70$) carries a $1/(1 - \mu) = 10\times$ velocity accumulation ($7\times$ steady-state step gain) designed to offset $1/\sqrt{K}$ variance averaging across $K = 8..64$ GPUs, which on a single GPU drove `outer_vel_norm` from `0.713 -> 6.470` by Round 5. Pulling back the `4x` weight overshoot via WiSE-FT interpolation and damping `--mac-studio-only` outer momentum to **$\mu = 0.25, \eta = 0.80$** (`~1.07x` steady-state gain) yielded monotonic loss reduction down to **`0.36856` strided tail nats/char (`0.36263` full-window nats/char)** at Round 24:

| `BIGGER_LILY_210M_L2048` round | New chars seen | Full $L = 2048$ (`nats/c`) | Strided tail $L = 2048$ (`nats/c`) | Outer `\|\|v\|\|` | Held-out OOD subjects (`25.0%` floor) | Per-subject OOD highlights (`float64` length-normalized) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Start (`Round 0`)** | `0` | `0.70240` | `1.00809` | `0.000` | `55.6%` | `100%` English, Spatial, ToM *(Step-0 parity preserved)* |
| **Round 1** ($\mu=0.90$) | `0.82M` | `0.56885` | `0.72874` | `0.713` | `50.0%` | Upper `1024..2047` tail cools `-0.279` nats/c in 1 round |
| **Round 5** *(pre-damp)* | `4.08M` | `0.40755` | `0.42363` | `6.470` | `50.0%` | `7x` single-GPU Nesterov gain buildup detected |
| **Round 9** ($\mu=0.25, \eta=0.80$) | `7.34M` | `0.39918` | `0.41500` | `1.012` | `53.8%` | WiSE-FT pullback + damped outer velocity |
| **Round 14** | `11.42M` | `0.37412` | `0.38126` | `0.918` | `57.7%` | Modern CC0 plays (`43` non-archaic prose dramas) blended |
| **Round 19** | `15.49M` | `0.36592` | `0.37202` | `0.860` | `53.8%` | Smooth decay across all 20 layers |
| **Round 23** | `18.76M` | `0.36302` | `0.36879` | `0.555` | `57.7%` | `morphosyntax` climbs `0% -> 25% -> 50%` |
| **Round 24 (`FINAL`)** | **`19.57M`** | **`0.36263`** | **`0.36856`** | **`0.477`** | **`61.5%`** | **`100%` English, Spatial, ToM (`4/4`), Mental Stack (`2/2`); `75%` Morphosyntax (`3/4`); `50%` Clue, Science, SEL** |

### Twelve-Subject Zero-Distillation `TemplateGrammar`, Modern CC0 Plays, & Lossless BPE-Dropout

To guarantee zero synthetic/LLM distillation while preventing template memorization and extending `Bigger-Lily`'s effective context horizon:
1. **[`bigbabytalk/template_grammar.py`](../../bigbabytalk/template_grammar.py) (`audit_zero_distillation_grammar`)**: Enforces in CI that every utterance non-terminal across all **12 procedural subjects** (`math, spatial, science, history, english, sel_code, tom, morphosyntax, clue, mental_stack, courtroom, charades_nav`) has `>= 4` slot-parameterized syntactic variants (`<= 68`-char max static span, `> 10^{19}` combinations), backed strictly by symbolic Python/`.sel` solvers, `Faker` gender-agreed proper nouns ([`bigbabytalk/faker_entities.py`](../../bigbabytalk/faker_entities.py)), and `4,000+` pre-LLM Princeton WordNet 3.1 synsets.
2. **Modern-only CC0 play scenes (`10`-turn + unchunked `40`-turn long-horizon windows)**: `is_modern_conversational_play` filters `train`-split Standard Ebooks CC0 drama strictly to `43` modern prose plays (`0` Shakespeare/Restoration/verse/archaic diction), eliminating pre-quote schoolhouse prefix bias (`"No, that SEL..."`) and spanning `~1,100–1,700` contiguous tokens for full-window $L = 2048$ coreference.
3. **Lossless Provilkov et al. BPE-Dropout (`--bpe-dropout 0.06` in [`bigbabytalk/bpe.py`](../../bigbabytalk/bpe.py))**: Randomly skips BPE merge steps during input encoding while guaranteeing `decode(encode(text, dropout_p=p)) == text` bit-for-bit (zero target misspellings), regularizing subword compositionality.

## Reproduce

```sh
# Run all 7 CPU/Metal DiLoCo + 6-subject schoolhouse + crash-recovery tests
pytest -q tests/test_diloco.py

# Run Phase 1 control arms (B0, B1, B2, D2-sim, D2-avg) on A2_1M4
python3 experiments/run_diloco.py --rung A2_1M4 --arms B0,B1,B2,D2-sim,D2-avg --H 50 --total-steps 200

# Launch simultaneous 3-backend L=1024 DiLoCo (Mac Metal + Colab CUDA + Mac CPU 6-subject schoolhouse)
python3 experiments/run_diloco_big_lily_mixed.py --session big-lily-uni --rung BIG_LILY_L1024 --subjects all --gpu-subject-blend 0.28
```
