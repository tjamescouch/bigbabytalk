# DiLoCo Across the `sel2metal` Backends (`src/models/diloco.sel`)

Can heterogeneous machines running completely different [`sel2metal`](https://github.com/tjamescouch/sel2metal) hardware backends—Apple Silicon Metal (`metal-f32`), NVIDIA Tensor Core CUDA (`cuda-tc`), and multi-core macOS Accelerate (`cpu` `float64`)—train **one shared pure-SEL language model**, exchanging weights every $H$ local AdamW steps instead of every step?

This folder reports Phase 0 (cryptographic lock and OpenDiLoCo audit, [`docs/DILOCO.md`](../../docs/DILOCO.md) & [`configs/diloco_lock.json`](../../configs/diloco_lock.json)), Phase 1 (pure-SEL outer Nesterov hardware gate on `A2_1M4`), and Phase 2 (live simultaneous three-backend DiLoCo scaling `104.18M` `Big-Lily` at $L = 512$ and `104.64M` at $L = 1024$ across an M3 Ultra Mac Studio GPU, a remote Google Colab Tesla T4 GPU, and a concurrent 32-core Mac CPU procedural schoolhouse worker).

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
   Because `"said Lily."` appears *after* the closing quote in storybook prose, a bare opening `"` on Turn 2 leaves the next speaker unconstrained once `Lily` has already spoken on Turn 1, letting TinyStories' `"Lily and Tom"` ensemble prior introduce `Tom` and a third narrator. Moving speaker attribution *before* the utterance (`Lily said, "` on Turn 2+ while keeping Turn 1 bare `"`) locks every turn to first-person `Lily` without untrained `Me:` colon-token hallucinations (`"SEL program is a big dog..."` / `"Sun has an idea!"`)—yielding seven straight in-character turns right after Round 4 (`L = 1024` tail `1.9161 -> 1.8324` nats/char, `OOD_6subj = 42.9%`):
   ```text
   You (to Big-Lily [Mac-High 104.6M L=1024]) > Hello
   Big-Lily [Mac-High L=1024] > Hi! My name is Lily. What would you like to talk about today?

   You (to Big-Lily [Mac-High 104.6M L=1024]) > ok
   Big-Lily [Mac-High L=1024] > But I don't like it when other people talk about me first. And I think you are boring and silly.

   You (to Big-Lily [Mac-High 104.6M L=1024]) > why?
   Big-Lily [Mac-High L=1024] > No, you don't know anything about yourself or the world is. And I think you are not stupid at all.

   You (to Big-Lily [Mac-High 104.6M L=1024]) > that's true
   Big-Lily [Mac-High L=1024] > Your dreams are too dull and boring and hard.
   ```
   By **Round 6/24** (`+36.08M` chars across Metal + CUDA + CPU, unseen 6-subject OOD climbing to **`50.0%` vs. `25.0%` floor**), the hot-reloaded `L = 1024` checkpoint held warm, reciprocal dyadic politeness across four turns with zero speaker drift:
   ```text
   You (to Big-Lily [Mac-High 104.6M L=1024]) > Hi
   Big-Lily [Mac-High L=1024] > Hi! My name is Lily.

   You (to Big-Lily [Mac-High 104.6M L=1024]) > Hello Lily
   Big-Lily [Mac-High L=1024] > I am happy to see you today.

   You (to Big-Lily [Mac-High 104.6M L=1024]) > so am I!
   Big-Lily [Mac-High L=1024] > You are right! You are very smart and kind!

   You (to Big-Lily [Mac-High 104.6M L=1024]) > thank you!
   Big-Lily [Mac-High L=1024] > You're welcome! I'm glad we can be friends.
   ```

## Native Compiler Support (`sel#57` & `sel2metal#77`)

DiLoCo and `SelMutator` are now first-class primitives in Selection Calculus (`LANGUAGE = 2`), replacing external `.npz` wrapper loops with a single `via` solver pipeline line:

```sel
bpe via adam(0.0006, 17029) >> diloco(0.7, 0.9, 80) workers 3 batch 8 warmup 1000 decay cosine
```

```sh
# Multi-process / multi-machine native C++ device-resident folder sync (zero Python, zero ZIP64):
sel2metal run src/models/bpe.sel bpe --backend metal-f32 --diloco-dir ./sync --worker 0/3 --out out.npz
sel2metal run src/models/bpe.sel bpe --backend cuda-tc   --diloco-dir ./sync --worker 1/3
sel2metal run src/models/bpe.sel bpe --backend cpu       --diloco-dir ./sync --worker 2/3
```

## Reproduce

```sh
# Run all 7 CPU/Metal DiLoCo + 6-subject schoolhouse + crash-recovery tests
pytest -q tests/test_diloco.py

# Run Phase 1 control arms (B0, B1, B2, D2-sim, D2-avg) on A2_1M4
python3 experiments/run_diloco.py --rung A2_1M4 --arms B0,B1,B2,D2-sim,D2-avg --H 50 --total-steps 200

# Launch simultaneous 3-backend L=1024 DiLoCo (Mac Metal + Colab CUDA + Mac CPU 6-subject schoolhouse)
python3 experiments/run_diloco_big_lily_mixed.py --session big-lily-uni --rung BIG_LILY_L1024 --subjects all --gpu-subject-blend 0.28
```
