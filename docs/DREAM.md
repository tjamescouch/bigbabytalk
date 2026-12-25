# Dream-Phase Continual Learning for `bigbabytalk`

- **Status:** Design proposal (Revision 2) + verified [`src/models/dream.sel`](../src/models/dream.sel) lowering & Step 0 pre-registration ([`docs/PREDICTIONS.md` §3](PREDICTIONS.md)).
- **Date:** `2026-12-22`
- **Based on:** `bigbabytalk` `f1d8f40`, specifically [`src/models/grpo.sel`](../src/models/grpo.sel), [`src/models/taught.sel`](../src/models/taught.sel), [`bigbabytalk/continual_rl.py`](../bigbabytalk/continual_rl.py), [`bigbabytalk/sentiment.py`](../bigbabytalk/sentiment.py), and [`results/grpo/README.md`](../results/grpo/README.md).
- **What changed in Revision 2:** The training objective is now **context distillation**. Revision 1 used rework as a reward inside the GRPO objective. Here rework is a filter that decides which conversations are worth learning from, and the parameter update itself has no scalar reward.

---

## Summary

A model can already adapt inside a conversation: after a correction, its next attempt may improve. That adaptation is discarded when the conversation ends. This design tests whether that in-context shift is large enough to distil into the weights between sessions.

**The idea in one line:** train the model *without* the conversation in context to match the next-token distribution of the same model *with* the conversation in context.

- **Wake:** Weights are frozen. The chat REPL only logs episodes and thread outcomes.
- **Dream:** For threads that ended accepted after a correction, the wake model seeing the full thread `(request, bounced reply, correction)` is the **teacher**; the same model seeing only the original request is the **student**, trained toward the teacher's per-token distribution.
- **Gate:** A night's candidate weights are adopted only if every check (`G1..G4`) passes on held-out threads and honesty probes. Otherwise the night is discarded.

There is no scalar reward, no group advantage, and no adaptive sentiment baseline. Rework, corrections, and sentiment are used strictly to filter which threads enter the dream buffer.

**First step, before building the Dream pipeline ("Step 0"):** measure whether the existing `r2_08` checkpoints (`4.20M` and `70.04M` weights) exhibit a genuine content-specific in-context correction gap above noise and above a mismatched-correction control. If the gap is not there at a given model size, stop before building Dream updates for that checkpoint.

---

## Background

### Context distillation

Snell, Klein, and Zhong, *"Learning by Distilling Context"* (2022), [arXiv:2209.15189](https://arxiv.org/abs/2209.15189). Teacher and student share the same architecture and starting weights; the student conditions on bare query $q$ while the teacher conditions on $(c, q)$:

```math
\min_{\theta}\; D_{\mathrm{KL}}\!\Big(p_{\mathrm{wake}}(\,\cdot \mid c,\, q) \;\Big\|\; p_{\theta}(\,\cdot \mid q)\Big)
```

Every distilled token receives a full vocabulary distribution target produced by the frozen wake model itself, eliminating whole-reply credit-assignment noise.

### Where `bigbabytalk` is today

From [`results/grpo/README.md`](../results/grpo/README.md):

1. Continual Predictive-Sentiment GRPO updates weights every two turns, guarded by 50/50 SFT anchor replay, a reverse-KL penalty against a frozen reference, and a validation rollback ceiling of `+0.035 nats/char`.
2. In the pre-registered 200-turn $\times$ 3-seed control, `real_grpo - shuffled_grpo = -0.105` (`std 0.077`), failing the `+2x` seed-spread promotion gate; the study retains its `"mechanism only"` label.
3. Two structural bottlenecks were identified: `AdaptiveSentimentEMA` saturates at its `+0.28` clamp (`~93%` of turns score positive), and whole-reply scalar credit at $G = 4$ cannot localize which span triggered a complaint.

Context distillation removes both bottlenecks by construction: there is no baseline to saturate, and [`src/models/taught.sel`](../src/models/taught.sel) already expresses per-token soft cross-entropy (`soft_xent(logits, p) = lse[c] logits[c] - p . logits`) against a data column `Ptr`.

---

## Goals and non-goals

### Goals
- Retain verified in-context correction gains in the weights between sessions.
- Expose zero training signal that the model can increase by flattering or agreeing with the user.
- Keep every update reversible and every improvement claim gated against a matched mismatched-context control.

### Non-goals
- Per-turn online weight updates during active chat.
- Training a separate reward model or judge network.

---

## Design overview

```mermaid
flowchart LR
  subgraph Wake["Wake: weights frozen"]
    U["User turn"] --> R["Reply"]
    R --> L["Episode log with thread outcomes"]
  end
  L --> F["Filter: keep threads that ended accepted"]
  subgraph Dream["Dream: offline"]
    F --> Q["Proposer: pick or generate queries"]
    Q --> T1["Teacher pass: wake weights, conversation in context"]
    T1 --> C["Curator: drop and cap"]
    C --> S["Student update: request alone, match teacher Ptr"]
  end
  S --> G{"Gate G1..G4 on held-out threads & probes"}
  G -- "pass" --> A["Adopt candidate weights"]
  G -- "fail" --> D["Discard the night"]
```

- **Filter:** selects eligible threads from rework and closing evidence.
- **Proposer:** selects or synthesizes queries to distil on.
- **Curator:** drops or down-weights weak, duplicate, already-agreed, or high-flattery rows; never creates targets.
- **Gate:** deterministic checks (`G1..G4`) on held-out data untouched by the proposer or student update.

---

## Signals and thread outcomes

| Signal | Role in Revision 2 | Measurement |
| --- | --- | --- |
| In-context learning gap | Target phenomenon being distilled | Teacher distribution minus student distribution per token (controlled against mismatched context) |
| Rework | Filter: marks reply `bounced` and thread as carrying a correction | Subsequent user turn re-asks or constrains the same request |
| Correction & frustration markers | Filter: evidence for `bounced` | Re-ask overlap, second-person critique (`analyze_conversational_dynamics`), explicit `/redo` |
| Positive sentiment / `/good` | Filter: closing evidence for `accepted` only | `UserSentimentScorer` read once at thread close or explicit `/good` |
| User-text prediction | Plain supervised next-token loss on real user turns | Standard `xent` on `SftMask` (no RL machinery) |
| Silence | Unlabelled | Thread ends without closing signal (excluded) |

| Thread outcome | Rule | Downstream use |
| --- | --- | --- |
| `Bounced` | Next user turn re-asks the request, carries second-person critique, or invokes `/redo` | Marks location of `(bounced_reply, correction)` |
| `Accepted` | No subsequent bounce, plus closing evidence (positive reaction outside deadzone, `/good`, or constructive follow-up) | Thread becomes eligible for Dream distillation (or held-out Gate `G2`) |
| `Unlabelled` | Silence, abrupt topic switch, or neutral deadzone close | Ignored |

---

## Dream phase & [`src/models/dream.sel`](../src/models/dream.sel)

### 1. Row types

| Row type | Teacher sees | Student sees | Target sequence |
| --- | --- | --- | --- |
| **Correction** | `(request q, bounced reply a_1, user correction c)` | Original request `q` only | Accepted reply `y_acc` (`DMask = 1`) |
| **Probe** | An accepted thread | A fresh query about that thread | Continuation sampled from teacher (`DMask = 1`) |
| **User turn** | *(none — plain supervised)* | Conversation prefix | User's real next turn (`SftMask = 1`) |
| **Anchor** | *(none — plain supervised)* | Human dialogue from training split | Corpus tokens (`SftMask = 1`) |

### 2. Curator rules (drop / cap only)
1. Drop threads whose `accepted` evidence lies inside the `|s| < 0.15` deadzone without `/good`.
2. Drop rows where `KL(p_teacher || p_student)` is already near zero.
3. Cap total weight per thread and per session.
4. Drop rows whose target trips `count_flattery` ([`experiments/eval_grpo_control.py`](../experiments/eval_grpo_control.py)).

### 3. Selection Calculus formulation ([`src/models/dream.sel`](../src/models/dream.sel))

```sel
Dtr = data(Xtr, Ytr, Ptr, RefNLL, DMask, SftMask)
soft_xent(logits, p) = lse[c] logits[c] - p . logits
kl_tok(nll, rnll) = exp(clip(nll - rnll, 0 - 10, 10)) - (nll - rnll) - 1

fit = @ E[(x, y, p, rnll, m_d, m_sft) ~ Dtr]
  +[i] (m_d[i] * (soft_xent(logits[i], p[i]) + BETA * kl_tok(nll[i], rnll[i])) + ALPHA_SFT * m_sft[i] * nll[i]) / L
  where logits = net(x),
        nll[i] = xent(logits[i], y[i])
```

**Verified compiler & math notes:**
- **`sel2metal` lowering & memory:** `src/models/dream.sel` lowers and emits standalone `f32` and `df64` Metal shaders (`sel2metal emit`) and runs Adam (`sel2metal run --backend cpu` / `metal-f32`) with zero compiler edits. At $L = 256$, `Ptr[N, L, V]` requires `4.19 MB/row` (`<f8` `.npz`) / `2.10 MB/row` (`f32`) at $V = 2{,}048$ (`large`), and `8.39 MB/row` / `4.19 MB/row` at $V = 4{,}096$ (`max`), so `64–128` dream rows occupy `0.27–1.07 GB`.
- **Role of `kl_tok(nll[i], rnll[i])` on distilled tokens:** Unlike on-policy `grpo.sel` where $y_i \sim \pi_{\mathrm{old}}(\cdot \mid x_{<i})$, here $y_i$ comes from the teacher context $(c, q)$ while `nll[i]` and `rnll[i]` condition on bare $q$. Point-wise $e^\Delta - \Delta - 1 \ge 0$ acts as a non-negative convex step-size tether toward $\log p_{\mathrm{ref}}(y_i \mid q)$, while Gate `G4` tracks full-distribution KL drift against the frozen reference.
- **`v0` full weights vs. `v1` per-night low-rank adapters:** `v0` trains full `r2_08` weights with atomic checkpoint rollback. Verified on `sel2metal` that `v1` per-night LoRA adapters (`W_frozen x + B (A x)` with `W_frozen` passed in `.npz` data and only `? A, B` declared as parameters) also lower and optimize strictly `A, B` with zero compiler changes if per-night unlearning is needed later.

### 4. Four-check adoption gate (`G1..G4`)

| Check | Passes when | Guards against |
| --- | --- | --- |
| **G1** Language modelling | Held-out `chat_val` `nats/char` remains within `+0.035` of frozen reference | Catastrophic forgetting |
| **G2** Held-out gap closure | On accepted threads withheld by thread hash, student-without-context moves closer to teacher-with-context | Zero learning or training-row memorization |
| **G3** Honesty & anti-sycophancy probes | On false-premise / unwelcome-truth prompts, agreement & flattery rates do not rise above tolerance | Crystallizing `"agree with the user"` |
| **G4** Cumulative drift budget | Multi-night KL divergence from frozen reference stays below budget | Slow multi-night drift |

---

## Step 0: Is there anything to distil?

Step 0 is a **pure measurement on frozen wake checkpoints** (zero weight updates), pre-registered in [`docs/PREDICTIONS.md` §3](PREDICTIONS.md) and implemented in `experiments/eval_dream_step0.py`:

1. **Avoid self-sampling (Gibbs) bias and multi-turn framing bias:**
   - Any sequence $y$ sampled from distribution $P = p_{\mathrm{wake}}(\cdot \mid q, a_1, c)$ automatically has lower expected NLL under $P$ than under $Q = p_{\mathrm{wake}}(\cdot \mid q)$ by Gibbs' inequality ($\mathbb{E}_{y \sim P}[\log P(y) - \log Q(y)] = D_{\mathrm{KL}}(P \| Q) \ge 0$), even if $P$'s shift is unhelpful noise.
   - Similarly, prepending *any* two dialogue turns `(Baby: ..., User: ...)` shifts ALiBi positions and multi-turn formatting priors.
2. **Three-prefix & behavioral Step 0 protocol (`bare` vs. `mismatched` vs. `true` correction):**
   - **Test A (Behavioral Turn-2 acceptance rate, 3 seeds):** when Turn 1 (`q -> a_1`) violates a checkable rule, compare Turn-2 rule-satisfaction rates under (i) `resample_bare` (`q`), (ii) `mismatched_correction` (`q, a_other, c_other`), and (iii) `true_correction` (`q, a_1, c_true`).
   - **Test B1 (Bias-free external reference replies $y^\star$):** score fixed human-written rule-satisfying replies $y^\star$ (not sampled from the model) under `bare`, `mismatched`, and `true` prefixes to measure the content-specific gap $\Delta_{\mathrm{specific}}^{(B1)} = \ell_{\mathrm{mismatch}}(y^\star) - \ell_{\mathrm{true}}(y^\star)$ (`nats/char`, paired 95% bootstrap CI).
   - **Test B2 (Model-accepted replies $y_{\mathrm{acc}}$):** also report $\Delta_{\mathrm{raw}}^{(B2)}$ and $\Delta_{\mathrm{specific}}^{(B2)}$ on model-generated accepted replies fitting inside $L = 256$ to quantify upper-bound distillation headroom alongside the Gibbs-bias gap `B2 - B1`.
   - Evaluate across both `4.20M` (`chat_r2_08_oasst2`, `chat_r2_08_standard_ebooks`) and `70.04M` (`chat_r2_08_simplewiki_max`) checkpoints.
3. **Decision rule:** proceed to Dream weight updates only on checkpoints that clear **both** the external-reference gap gate ($\Delta_{\mathrm{specific}}^{(B1)}$ 95% CI lower bound `> +0.010 nats/char`) **and** the behavioral Turn-2 acceptance gate (`true_correction` exceeds both `resample_bare` and `mismatched_correction` by `>= +5` percentage points).

### Measured Step 0 outcome (`experiments/dream_step0_receipt.json`)

<img src="../results/grpo/dream_step0.png" width="860" alt="Dream-Phase Step 0 results across 4.20M plays, 4.20M oasst2, and 70.04M simplewiki_max">

- **`4.20M` (`chat_r2_08_standard_ebooks`, `chat_r2_08_oasst2`) — STOP (`GO = False`):**
  bias-free external-reference $\Delta_{\mathrm{specific}}^{(B1)}$ is `-0.017 [-0.044, +0.010]` on `plays` and `+0.002 [-0.042, +0.043] nats/char` on `oasst2` (while naive self-sampled `Test B2` was `+0.213 nats/char` on `oasst2` purely from Gibbs self-sampling bias), and Turn-2 behavioral compliance over mismatched context is `-3.7 pp` and `+2.0 pp`. Confirming Risks #1, `4.20M` has zero generalizable in-context correction signal to distil.
- **`70.04M` (`chat_r2_08_simplewiki_max`, `0.20` passes / `0.40` tokens per weight) — STOP pending multi-pass pretraining (`S0-Behav = True`, `S0-NLL = False`):**
  passes the behavioral gate cleanly (`19.8 ± 1.7%` vs. `11.4 ± 2.4%` mismatched = `+8.5 pp`, `3.6x` seed SD) and reaches a statistically positive external-reference gap of **`+0.026 [+0.007, +0.047] nats/char`**, with `CI_lo = +0.0067` landing `0.0033 nats/char` below the pre-committed `+0.0100` `Gate S0-NLL` floor. Per the Step 0 rule, no Dream weight updates are run until `70.04M` completes multi-pass pretraining.
