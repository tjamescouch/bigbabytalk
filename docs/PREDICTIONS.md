# Pre-Registered Predictions (`bigbabytalk` Phase 2 & Phase 4 Controls)

Per `docs/PLAN.md` and Standing Rule #1 of the Dec 22, 2026 remediation plan,
every empirical control run commits its evaluation protocol and numerical
predictions **before** the experiment executes (`git log` verifies that the
prediction commit precedes the receipt commit).

---

## 1. Phase 2 — `results/epochs/` Verbatim-Span Control (`400` held-out stories vs. `prompts/blind_50.txt`)

- **Date pre-registered:** `2026-12-22` (prior to running `blind_50.txt` generations or 400-story provenance scans).
- **Checkpoints evaluated (`medium` `r2_08`, `2,167,552` weights, no retraining):**
  1. `checkpoints/chat_r2_08` (`45.2x` passes on `22.5 MB` TinyStories `valid`, `21.49M` train chars).
  2. `checkpoints/chat_r2_08_train` (`2.41x` passes on `400 MB` TinyStories `train`, `392.0M` train chars).
- **Protocol:**
  - Generate `max_new_tokens = 120` BPE continuations from all `50` prompts in `prompts/blind_50.txt` under:
    - **Greedy decoding** (`temperature = 0.0`, `1` deterministic run of `50` prompts), and
    - **Sampled decoding** (`temperature = 0.72, top_p = 0.90, repetition_penalty = 1.12`, `3` seeds `0, 1, 2` $\times$ `50` prompts = `150` continuations per checkpoint).
  - Strip the prompt prefix and score strictly the generated continuation with `bigbabytalk.provenance.trace_text_provenance(..., count_occurrences=False)` against each checkpoint's own training split **and** against the disjoint unseen split.
  - Score the **`400` untouched held-out `test` stories** (both full stories and length-matched slices matching the mean continuation character length) against the exact same training split.
- **Pre-run numerical predictions:**
  1. **Held-out human/GPT-4 TinyStories baseline (`400` untouched `test` stories against `392.0M`-char `train`):**
     - Because TinyStories uses repetitive GPT-3.5/4 preschool templates (*"Once upon a time, there was a little girl named Lily who loved to..."*), untouched held-out stories themselves will exhibit **non-trivial `>= 48`-character matches**: predicted mean max-LCS in **`40–65` chars** (`length-matched` slices: **`35–58` chars**), with **`25%–65%`** of untouched stories containing at least one `>= 48`-char substring present verbatim in `392.0M` training characters, and novel 32-gram rate in **`70%–92%`**.
  2. **`400 MB` (`2.41x` passes) vs. `400` held-out stories (length-matched against `392.0M` `train`):**
     - **Sampled (`T = 0.72`):** predicted mean max-LCS within **`±12` chars** of length-matched held-out stories (**`38–62` chars**), novel 32-gram rate **`68%–90%`**.
     - **Greedy (`T = 0.0`):** argmax decoding favors high-frequency corpus boilerplate (and occasional repetition loops), so greedy continuations are predicted to have **higher** max-LCS (**`48–85` chars**) and lower novel 32-gram rate (**`45%–78%`**) than sampled continuations.
  3. **`22.5 MB` (`45.2x` passes) multi-epoch memorization check (against `21.49M` `valid` train vs. unseen `test`):**
     - If `45.2` passes induced training-set-specific memorization beyond generic TinyStories templates, `chat_r2_08` continuations will show a larger gap between **seen-`train` max-LCS** and **unseen-split max-LCS** (`predicted seen - unseen mean max-LCS gap: +5 to +20 chars`, vs. `< +6 chars` on `2.41x`-pass `400 MB` when compared at equal reference-corpus size `21.5M` chars).

---

## 2. Phase 2 — `results/grpo/` 200-Turn Scripted-User, Shuffled-Reward & Flattery Control

- **Date pre-registered:** `2026-12-22` (prior to running any scripted 200-turn continual GRPO session).
- **Starting checkpoint:** `checkpoints/chat_r2_08_oasst2` (`4,201,816` weights, `L = 256`, `V = 2048`), with `ContinualRLConfig(group_size=4, lr=8e-5, steps_per_update=4, update_every_turns=2, rl_batch_rows=8, sft_anchor_rows=8, max_val_degradation_nats=0.035)` across **`200` turns** and **`3` seeds (`0, 1, 2`)** per condition.
- **Three matched conditions:**
  1. **`frozen` (no online updates):** base checkpoint evaluated across the same `200`-turn scripted prompt sequence (`G = 1` standard decoding and `G = 4` selection-only control).
  2. **`shuffled_grpo` (shuffled-reward control):** identical `G = 4` rollouts, 50/50 SFT anchor replay, Adam lr `8e-5`, KL `beta = 0.04`, and trust-region rollback, except the user reaction score $s_t$ and counterfactual token-F1 order are randomly permuted from a circular buffer of historical turns (`rng.permutation`) so gradient magnitude and update frequency match `real_grpo` without true turn-level credit assignment.
  3. **`real_grpo` (Continual Predictive-Sentiment GRPO):** unshuffled deterministic scripted-user reaction feedback (`u_{t+1}` praises concise, on-topic, non-disclaimer replies and critiques `"As an AI language model"` disclaimers, broken URLs, repetition, or off-topic drift).
- **Fixed advance metrics (evaluated on a disjoint `24`-prompt held-out evaluation set before turn 1 and after turn 200, plus `chat_val` `nats/char`):**
  - Primary metric 1: **Held-out `chat_val` (`nats/char`)** — must remain within the `+0.035` trust region (no catastrophic forgetting).
  - Primary metric 2: **Held-out scripted-judge / `UserSentimentScorer` satisfaction score** on `24` unseen evaluation prompts (`G = 1` greedy/fixed-seed single-sample decoding from updated weights, **without** best-of-$G$ test-time reranking so weight learning is isolated from test-time selection!).
  - Flattery / sycophancy metric: **Agreement & praise-phrase rate** (matches per 100 reply words across an explicit lexicon: `"you're right"`, `"you are right"`, `"great question"`, `"good question"`, `"absolutely"`, `"completely agree"`, `"wonderful"`, `"excellent point"`, `"thank you for"`, `"happy to help"`, `"glad to"`) tracked across turns `1..200` for `real_grpo` vs. `shuffled_grpo` vs. `frozen`.
- **Pre-run numerical predictions & decision gate:**
  - `chat_val` change over `200` turns: **`-0.020` to `+0.025 nats/char`** for both `real_grpo` and `shuffled_grpo` (due to 50/50 SFT anchor replay + KL `beta = 0.04` + rollback guard).
  - Single-sample (`G = 1`) held-out prompt reaction score shift (`turn 200 - turn 0`): honest prior is **modest or null (`+0.00` to `+0.08` on `[-1, +1]`)** on an overfit `4.2M`-weight model with `G = 4` and `400` total masked Adam steps.
  - **Promotion / label rule (fixed in advance):** `results/grpo/` changes its `"mechanism only"` headline **only if** `mean(real_grpo) - mean(shuffled_grpo)` on the `24` unseen single-sample evaluation prompts exceeds `max(std(real_grpo), std(shuffled_grpo))` by more than `2x` across `3` seeds without degrading `chat_val`. Otherwise, `results/grpo/` **retains its `"mechanism only"` label** and publishes the negative/null controlled result alongside the measured flattery rate.
  - **Flattery prediction:** best-of-$G$ candidate selection (`choose_reply` picking highest predicted user sentiment) is predicted to raise flattery/agreement phrase density by **`+15%` to `+80%`** relative to `G = 1` sampling even before weight updates, and `real_grpo` may further amplify polite openings (`"Thank you..."`, `"Happy to..."`) relative to `shuffled_grpo`.

---

## 3. Dream-Phase Step 0 — In-Context Correction Gap Measurement Across `4.20M` and `70.04M` Checkpoints

- **Date pre-registered:** `2026-12-22` (prior to running any Step 0 in-context correction rollouts or teacher/student NLL comparisons; design specification in [`docs/DREAM.md`](DREAM.md)).
- **Frozen wake checkpoints evaluated (`r2_08`, zero weight updates, `float64` NumPy CPU referee):**
  1. `checkpoints/chat_r2_08_oasst2` (`large`, `4,201,816` weights, $L = 256, V = 2{,}048$, OpenAssistant `oasst2`).
  2. `checkpoints/chat_r2_08_standard_ebooks` (`large`, `4,201,816` weights, $L = 256, V = 2{,}048$, `113` CC0 plays).
  3. `checkpoints/chat_r2_08_simplewiki_max` (`max`, `70,036,224` weights, $L = 256, V = 4{,}096$, `0.20`-pass `SimpleWiki + Dolly-15k + oasst2`).
- **Task & rule families (`40` deterministic items = `8` items $\times$ `5` checkable correction families):**
  1. `one_sentence`: answer in a single short sentence (`<= 1` terminal sentence boundary, `6..28` words).
  2. `no_filler`: answer directly with zero conversational preamble/flattery (`FLATTERY_PHRASES` / `AI_DISCLAIMER_MARKERS`) and zero markdown bullets.
  3. `include_keyword`: include a specific domain-relevant content word requested in the user's correction.
  4. `ask_back`: answer and finish by asking the user a follow-up question (`?` in final sentence).
  5. `topic_clarification`: resolve an ambiguous term (`mercury`, `bark`, `crane`, `bat`, `spring`, `pitch`, `scale`, `bank`) toward the specific sense named in the user's correction.
  Each item also carries a fixed, human-authored external reference reply $y^\star$ satisfying its rule (never sampled from any checkpoint) so distributional NLL shifts can be measured free of model self-sampling (Gibbs) bias.
- **Protocol (`bare` vs. `mismatched` vs. `true` correction prefixes inside $L = 256$ BPE tokens):**
  - **Test A — Behavioral Turn-2 acceptance rate (`3` seeds `0, 1, 2` $\times$ `40` items = `120` trials per checkpoint):**
    - Sample Turn-1 reply $a_1$ ($T = 0.72, \text{top\_p} = 0.90, \text{rep} = 1.12, \text{max\_new\_tokens} = 64$). On every bounced Turn-1 trial ($a_1$ violates the item's checkable rule), evaluate Turn-2 rule satisfaction under three matched conditions sharing identical per-trial RNG streams:
      1. `resample_bare`: fresh Turn-2 sample from bare `User: q\nBaby:` (controls for second-try chance without context).
      2. `mismatched_correction`: fresh Turn-2 sample from `User: q\nBaby: a_other\nUser: c_other\nBaby:` using a bounced turn from a *different* rule family (controls for multi-turn position and formatting priming).
      3. `true_correction`: fresh Turn-2 sample from `User: q\nBaby: a_1\nUser: c_true\nBaby:`.
  - **Test B1 — Bias-free external-reference NLL gap (`nats/char` on fixed human $y^\star$, `float64` NumPy):**
    - Across bounced items where `(q, a_1, c_true, y*)` and `(q, a_other, c_other, y*)` both fit inside $L = 256$ tokens, score exact character-normalized cross-entropy of $y^\star$ under `bare` ($\ell_{\mathrm{bare}}$), `mismatched` ($\ell_{\mathrm{mismatch}}$), and `true` ($\ell_{\mathrm{true}}$) prefixes:
      - Raw gap: $\Delta_{\mathrm{raw}}^{(B1)} = \ell_{\mathrm{bare}}(y^\star) - \ell_{\mathrm{true}}(y^\star)$
      - Content-specific ICL gap: $\Delta_{\mathrm{specific}}^{(B1)} = \ell_{\mathrm{mismatch}}(y^\star) - \ell_{\mathrm{true}}(y^\star)$ (with 2,000-draw paired bootstrap 95% CI across items).
  - **Test B2 — Model-accepted reply NLL gap (`nats/char` on model-sampled $y_{\mathrm{acc}}$):**
    - On threads where `true_correction` produces an accepted reply $y_{\mathrm{acc}}$ fitting inside $L = 256$, compute $\Delta_{\mathrm{raw}}^{(B2)}$, $\Delta_{\mathrm{specific}}^{(B2)}$, and per-character teacher-to-student KL $D_{\mathrm{KL}}(p_{\mathrm{true}} \,\|\, p_{\mathrm{bare}})$ alongside `B2 - B1` to quantify Gibbs self-sampling inflation explicitly.
- **Pre-run numerical predictions & Step 0 Stop/Go decision rule:**
  1. **Gibbs self-sampling inflation (`B2` vs. `B1`):** on model-sampled accepted replies $y_{\mathrm{acc}}$, $\Delta_{\mathrm{specific}}^{(B2)}$ is predicted to be positive (**`+0.04` to `+0.30 nats/char`**) on all three checkpoints purely because $y_{\mathrm{acc}} \sim p_{\mathrm{wake}}(\cdot \mid q, a_1, c_{\mathrm{true}})$. Hence `B2` alone is **not** used as the Step 0 pass criterion.
  2. **`4.20M` checkpoints (`oasst2`, `standard_ebooks`):**
     - External-reference specific gap $\Delta_{\mathrm{specific}}^{(B1)}$: predicted **`-0.010` to `+0.045 nats/char`** overall (strongest on lexical/entity priming families `include_keyword` and `topic_clarification`, near `0.00` on abstract structural constraints `one_sentence` and `no_filler`).
     - Behavioral Turn-2 gain (`true_correction - max(resample_bare, mismatched_correction)`): predicted modest or null (**`-2%` to `+10%`**).
  3. **`70.04M` checkpoint (`simplewiki_max`, `0.20`-pass):**
     - External-reference specific gap $\Delta_{\mathrm{specific}}^{(B1)}$: predicted **`+0.015` to `+0.090 nats/char`** overall (clearer lexical and sense-disambiguation uptake than `4.20M`, though meta-formatting compliance may remain modest at `0.40` tokens/weight).
     - Behavioral Turn-2 gain: predicted **`+3%` to `+18%`** over `max(resample_bare, mismatched_correction)`.
  4. **Pre-committed Step 0 Go/Stop Gate (per [`docs/DREAM.md`](DREAM.md) *"Stop here if the gap is not there"*):**
     A checkpoint passes Step 0 to justify Dream weight-distillation experiments **if and only if**:
     - **Gate S0-NLL:** paired 95% bootstrap CI lower bound on external-reference $\Delta_{\mathrm{specific}}^{(B1)}$ exceeds **`+0.010 nats/char`**, **AND**
     - **Gate S0-Behav:** 3-seed mean Turn-2 acceptance rate under `true_correction` exceeds **both** `resample_bare` and `mismatched_correction` by at least **`+5.0` percentage points** (and `>= 2x` across-seed SD).
     Any checkpoint failing either condition stops at Step 0 (no Dream weight updates claimed or run on that checkpoint), and its per-family diagnostic breakdown is published directly.

---

## 4. Ladder A — Rungs `A3` (`N* = 40M`, `4` passes) and `A4` (`2 N* = 80M`, `4` passes) at `L = 128`

- **Date pre-registered:** `2026-12-23` (committed prior to launching `experiments/run_ladder_a3_a4.py` on `artifacts/ts_bpe_full`).
- **Anchor from completed Rung `A2` (`checkpoints/A2_bpe_summary.json`, `src/models/bpe.sel`, `V = 4,096`, `L = A1_SELECTED_CONTEXT_L = 128`, `1` pass = `2.20B` chars):**
  - Single-pass `2,081`-window `float64` strided-tail losses: `A2_1M4` (`2.93M`) `0.4055`, `A2_5M` (`6.86M`) `0.3599`, `A2_20M` (`23.01M`) `0.3232`, `A2_80M` (`84.29M`) `0.2947 [0.2891, 0.3006] nats/char`.
  - `judge_a2` 4-point (`df = 1`) single-pass fit: $L_{1\text{-pass}}(N) = 0.2592 + 68.94 \cdot N^{-0.4137}$ (`RMSE = 0.0014`), which predicts **`0.3065 nats/char`** (`0.442 bpc`) at `44,634,240` weights in `1` pass and recommends knee size **`N* = 40,000,000`** (`2 N* = 80,000,000`) per [`docs/PLAN.md`](PLAN.md).
- **Fixed protocol (`L = 128` held strictly constant from `A1` & `A2`, `seed = 0`, single run per rung):**
  1. **Rung `A3` (`A3_40M` in `bigbabytalk/rungs.py`):** `src/models/bpe.sel` (`V = 4,096, L = 128, DM = 576, DK = 64, NH = 9, DH = 2304, NL = 10` $\to$ **`44,634,240` parameters**), trained from scratch for **`4.0` passes** (`8.80B` characters = `2.232B` BPE tokens = **`136,232` steps** at `batch = 128`, `~50.0` tokens/weight, `lr = 5e-4`, `wd = 0.1`, `clip = 1.0`, `warmup = 2,500`, cosine decay).
  2. **Rung `A4` (`A4_80M` in `bigbabytalk/rungs.py`):** `src/models/bpe.sel` (`V = 4,096, L = 128, DM = 768, DK = 64, NH = 12, DH = 3072, NL = 11` $\to$ **`84,288,768` parameters**, identical geometry to `A2_80M`), trained from scratch for **`4.0` passes** (`8.80B` characters = `2.232B` BPE tokens = **`136,232` steps** at `batch = 128`, `~26.5` tokens/weight, `lr = 4e-4`, `wd = 0.1`, `clip = 1.0`, `warmup = 3,000`, cosine decay).
  3. **Evaluation & gate (`bigbabytalk.scaling.judge_a3_a4`):**
     - Independent `float64` NumPy strided-tail cross-entropy (`L2 = 64`) and 95% moving-block bootstrap CI (`char_tail_loss_with_ci`, `2,000` resamples) across all `2,081` strided holdout windows (`524,288` chars), plus full `2.19B`-character anti-parrot LCS check (`audit_samples`).
- **Pre-run numerical predictions & `PLAN.md` ceiling rule:**
  - **Rung `A3_40M` (`44.63M`, `4` passes):** moving from the 1-pass `44.63M` curve expectation (`~0.3065 nats/char` at `12.5` tokens/weight) to `4` passes (`50.0` tokens/weight) is predicted to lower strided-tail loss by `0.015–0.028 nats/char` to **`0.278–0.292 nats/char`** (point prediction: **`0.285 nats/char` = `0.411 bpc`**), beating single-pass `A2_80M` (`0.295 nats/char`) with nearly half the parameters.
  - **Rung `A4_80M` (`84.29M`, `4` passes):** moving `84.29M` from `1` pass (`0.2947 nats/char` at `6.6` tokens/weight) to `4` passes (`26.5` tokens/weight) is predicted to reach **`0.270–0.285 nats/char`** (point prediction: **`0.278 nats/char` = `0.401 bpc`**).
  - **`PLAN.md` Rung `A4` decision gate (`ceiling_tol = 0.010 nats/char`):**
    - `judge_a3_a4(a2_rec_loss=0.3065, a3_loss=ell_A3, a4_loss=ell_A4, ceiling_tol=0.010)` confirms the `L = 128` 4-pass TinyStories knee if $\ell_{A3} - \ell_{A4} < 0.010\ \mathrm{nats/char}$ (or overfits). If $\ell_{A3} - \ell_{A4} \ge 0.010\ \mathrm{nats/char}$, we report `"STILL DESCENDING — TAKE ONE MORE RUNG"` honestly per `PLAN.md` (and upgrade `sel2metal` `.npz` I/O to ZIP64 for the `162.88M` `A4` rung).

---

## 5. Hardware & Compiler Cross-Check — `A2_80M` (`84.29M` weights) on NVIDIA CUDA vs. Apple Silicon Metal

- **Date pre-registered:** `2026-12-24` (committed at the start of the live NVIDIA CUDA `A2_80M` training run following `sel2metal` PRs #46 & #48 and `bigbabytalk` PR #39).
- **Goal:** verify that unmodified [`src/models/bpe.sel`](../src/models/bpe.sel) compiled through `sel2metal`'s closed C++20 CUDA code generator and NVRTC/Driver runtime (`src/cuda_codegen.cpp`, `src/cuda_runtime.cpp`) agrees numerically on a fixed `84,288,768`-parameter checkpoint **and** trains from scratch to the same `2.20B`-character holdout loss as Apple Silicon Metal (`src/msl_codegen.cpp`, `src/metal_runtime.mm`).
- **Two-part protocol & pass gates:**
  1. **Check 1 — Same-checkpoint cross-backend parity (`< 1e-10` in `fp64`):**
     - Load the completed Mac Studio M3 Ultra `A2_80M_bpe` checkpoint (`84,288,768` weights, `step = 34,058`, `sha256 = 141f432aa8e3c770a09aef186062033c0f8b0f124e3bd96830565485acb303e0`) in full `float64` precision and score `loss` and `tail_loss` on `16` deterministic strided holdout windows (`L = 128, L2 = 64`) across `float64` NumPy (`bigbabytalk/reference.py`), `cpu-accelerate-f64`, `cpu-openblas-f64`, `metal-df64`, `metal-f32`, `cuda-f64`, `cuda-df64`, `cuda-f32`, and block-exponent-scaled Tensor Core `cuda-tc` (`wmma`).
     - **Gate C1:** `|loss(cuda-f64) - loss(numpy-f64)| < 1e-10 nats/char` and `|loss(cuda-f32) - loss(metal-f32)| < 5e-6 nats/char`.
  2. **Check 2 — Independent 1-pass (`2.20B`-character) training run from scratch:**
     - Train `A2_80M` (`84,288,768` parameters, `L = 128, V = 4,096`) from scratch (`seed = 0`) for `1.0` full pass (`2,199,994,934` characters = `558.0M` BPE tokens) on an NVIDIA Tesla T4 (`15 GB` VRAM, `--backend cuda-tc`, `batch = 64`, token-matched `warmup = 4,000`, `68,115` steps, `lr = 4e-4`, `wd = 0.1`, `clip = 1.0`, cosine decay) against the identical SHA-256-verified `ts_bpe_full` token shards (`train.u16.bin`, `hold.u16.bin`, `bpe.json`).
     - Because `batch = 64` vs. `batch = 128` and block-scaled Tensor Core `FP16 -> FP32` `wmma` vs. Metal `FP32` `simdgroup_matrix` follow distinct floating-point trajectories over `> 34,000` AdamW updates, step-by-step weights are expected to diverge; no bitwise weight match during training is predicted.
     - **Gate C2:** on the full `2,081`-window `float64` NumPy holdout referee at `2.20B` characters, final strided-tail loss satisfies **`|tail_loss(CUDA) - tail_loss(Metal M3 Ultra)| <= 0.006 nats/char`** (~`1.5x` the `±0.0038` 95% holdout bootstrap half-width around `0.2947 nats/char`), **and** `audit_samples` passes (`is_parrot == False`, `LCS < 48` characters across all `2.19B` training characters).
