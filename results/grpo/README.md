# Continual Predictive-Sentiment GRPO (`grpo.sel`): mechanism only (null 200-turn control vs. shuffled rewards)

Status: **mechanism only — implemented and unit-tested across Metal, PyTorch, JAX,
and `float64` NumPy; in the pre-registered 200-turn $\times$ 3-seed scripted-user
control (`experiments/eval_grpo_control.py`), online updates preserved held-out
`chat_val` (`1.228 -> 1.231 ± 0.004 nats/char`) without runaway sycophancy, but
did not improve unseen single-sample reply quality over a shuffled-reward control
(`real - shuffled = -0.105`, `seed std = 0.077`).**

[`models/grpo.sel`](../../models/grpo.sel) expresses an online Group Relative
Policy Optimization (GRPO) objective with Schulman reverse-KL regularization and
SFT anchor replay in Selection Calculus. At turn $t$ (`bigbabytalk.continual_rl.ContinualGRPOTrainer`),
the REPL samples a group of $G$ candidate `[Baby: a_t^{(g)} \n User: \hat u_{t+1}^{(g)}]`
continuations, displays the chosen reply $a_t^{(g^*)}$, and once the user enters
$u_{t+1}$, computes two separate masked advantage groups (`bigbabytalk/grpo.py`):
Group A on the `\nUser:` next-turn prediction tokens and Group B on the `Baby:`
reply action tokens.

```math
\ell_{\mathrm{GRPO}}(n_i, o_i, r^{\mathrm{ref}}_i, A_i) \;=\; \max\!\big(-\rho_i A_i,\; -\mathrm{clip}(\rho_i,\, 1-\epsilon,\, 1+\epsilon)\,A_i\big) \;+\; \beta\big(\exp(n_i - r^{\mathrm{ref}}_i) - (n_i - r^{\mathrm{ref}}_i) - 1\big)
```

```sh
python3 experiments/train_and_chat.py --chat-only --ckpt checkpoints/chat_r2_08_oasst2 --continual-rl --rl-group-size 6
python3 experiments/plot_results_gallery.py
```

<img src="grpo.png" width="880" alt="Continual Predictive-Sentiment GRPO mechanism: contextual reaction dynamics vs static word polarity, and the models/grpo.sel clipped surrogate + Schulman KL objective">

## 1. `.sel` objective and dual-group advantage functions (`bigbabytalk/grpo.py`)

### Token surrogate (`models/grpo.sel`, `bigbabytalk.grpo.grpo_token_loss_from_nll`)

Let $n_i = \mathrm{xent}(\mathrm{net}_\theta(x)_i, y_i)$ (`token_nll_r2_08_numpy`),
$o_i$ be the rollout policy's NLL, and $r^{\mathrm{ref}}_i$ be the frozen
reference checkpoint's NLL. With clamped importance ratio
$\rho_i = \exp(\mathrm{clip}(o_i - n_i, -10, 10))$ and Schulman's reverse-KL
estimator (`schulman_kl_from_nll`), [`models/grpo.sel`](../../models/grpo.sel)
minimizes:

```sel
clip(u, lo, hi) = lo + relu(u - lo) - relu(u - hi)
max2(u, v)      = u + relu(v - u)

kl_tok(nll, rnll) = exp(clip(nll - rnll, 0 - 10, 10)) - (nll - rnll) - 1
grpo_tok(nll, onll, rnll, a) =
  (\r. max2(0 - r * a, 0 - clip(r, 1 - EPS, 1 + EPS) * a) + BETA * kl_tok(nll, rnll))
  (exp(clip(onll - nll, 0 - 10, 10)))

fit = @ E[(x, y, onll, rnll, adv, m_rl, m_sft) ~ Dtr]
  +[i] (m_rl[i] * grpo_tok(nll[i], onll[i], rnll[i], adv[i]) + ALPHA_SFT * m_sft[i] * nll[i]) / L
  where logits = net(x),
        nll[i] = xent(logits[i], y[i])
```

### Dual-group advantages (`compute_user_prediction_advantages` & `compute_policy_action_advantages`)

Let $s \in [-1, 1]$ be the user reaction score on $u_{t+1}$ and
$\mathrm{zscore}(v)^{(g)} = (v^{(g)} - \mu_v) / (\sigma_v + \epsilon)$ (`_group_zscore`,
returning $0$ when $\sigma_v \le \epsilon$). The two token spans receive distinct
advantages (`pack_span_grpo_window`):

1. **Group A — `\nUser:` prediction span (`bigbabytalk.grpo.compute_user_prediction_advantages`):**
   combines character-weighted BPE token F1 (`char_weighted_bpe_f1`) with
   sentiment-prediction calibration ($\lambda_{\mathrm{cal}} = 0.35$,
   $\alpha_0 = 0.25$), normalized across the $G$ predictions first and scaled
   outside by unsigned salience:

```math
R_{\mathrm{pred}}^{(g)} \;=\; \mathrm{F1}_{\mathrm{char}}\!\big(\hat u_{t+1}^{(g)},\, u_{t+1}\big) \;+\; \lambda_{\mathrm{cal}}\!\Big(1 - \tfrac{1}{2}\big\lvert \hat s^{(g)} - s\big\rvert\Big),
\qquad
A_{\mathrm{pred}}^{(g)} \;=\; \big(\alpha_0 + (1 - \alpha_0)\lvert s\rvert\big)\,\mathrm{zscore}(R_{\mathrm{pred}})^{(g)}
```

2. **Group B — `Baby:` reply action span (`bigbabytalk.grpo.compute_policy_action_advantages`):**
   evaluates counterfactual conditional user log-likelihood $\ell_{\mathrm{user}}^{(g)} \le 0$
   (`score_counterfactual_user_loglik_numpy`), blends $\mathrm{zscore}(\ell_{\mathrm{user}})$
   with centered direct credit $d^{(g)} = \mathbb{I}[g = g^*] - \tfrac{1}{G}$
   ($\gamma = 0.35$), re-centers to zero mean, and **multiplies deadzoned
   sentiment $g_{\mathrm{dz}}(s)$ outside the group z-score** ($\tau_{\mathrm{dz}} = 0.15$):

```math
\tilde u^{(g)} \;=\; \gamma d^{(g)} + (1 - \gamma)\,\mathrm{zscore}(\ell_{\mathrm{user}})^{(g)} - \frac{1}{G}\sum_{k=1}^{G}\Big(\gamma d^{(k)} + (1 - \gamma)\,\mathrm{zscore}(\ell_{\mathrm{user}})^{(k)}\Big),
\qquad
A_{\mathrm{act}}^{(g)} \;=\;
\begin{cases}
0, & \lvert s\rvert \lt \tau_{\mathrm{dz}} \\
s \cdot \tilde u^{(g)}, & \lvert s\rvert \ge \tau_{\mathrm{dz}}
\end{cases}
```

Multiplying $s$ outside the z-score ensures neutral turns ($\lvert s\rvert \lt 0.15$)
emit exact-zero policy-action advantages instead of amplifying small likelihood
differences to unit variance, and flips the sign when $s \lt 0$.

---

## 2. Contextual reaction scorer (`bigbabytalk/sentiment.py`)

`UserSentimentScorer` combines four local signals:

1. **Contextual triad probe (`OASST2ContextualReactionProbe`):** ridge probe
   fitted on `OpenAssistant/oasst2` reaction triads $(u_t, a_t, u_{t+1})$ over a
   single `r2_08` forward pass (`extract_r2_08_triad_features_numpy`), mean-centered
   so ordinary user questions center near `0.00`.
2. **Target-aware conversational dynamics (`analyze_conversational_dynamics`):**
   distinguishes second-person critique aimed at `Baby` (*"No, your answer makes
   no sense at all — that is completely wrong."* $\to -0.91$) from negative topic
   words inside user requests (*"Write a scary story about a terrible, awful
   monster in a dark cave."* $\to +0.11$, inside the `|s| < 0.15` deadzone),
   scores follow-up curiosity (*"...Tell me more about the slopes."* $\to +1.00$),
   and penalizes unanswered re-ask repetition ($\mathrm{sim}(u_{t+1}, u_t) \to -0.85$).
3. **Clamped per-user EMA (`AdaptiveSentimentEMA`):** tracks baseline tone offset
   within `[-0.30, +0.30]`.
4. **Explicit REPL overrides:** `/good`, `/bad`, `/predict`, and `/rl`.

---

## 3. Phase 2 200-turn shuffled-reward & sycophancy control (`mechanism only` retained)

[`bigbabytalk/continual_rl.py`](../../bigbabytalk/continual_rl.py) wraps each
online update in a 50/50 SFT anchor replay batch (`rl = 8, sft = 8`),
frozen-$\pi_{\mathrm{ref}}$ Schulman KL (`BETA = 0.04`), and a held-out validation
rollback ceiling (`--rl-max-val-drop 0.035`).

To test whether online updates improve the underlying policy beyond noise,
[`experiments/eval_grpo_control.py`](../../experiments/eval_grpo_control.py) implements
the pre-registered Phase 2 benchmark ([`docs/PREDICTIONS.md`](../../docs/PREDICTIONS.md)
§2, committed at `e7c48b6` prior to execution) on `checkpoints/chat_r2_08_oasst2`
(`4,201,816` weights, $G = 4, \mathrm{lr} = 8 \times 10^{-5}$, `4` Adam steps
every `2` turns = `100` micro-updates / `400` masked steps across **`200` turns**,
**`3` seeds `0, 1, 2`** per condition):

- **Repeatable scripted user (`scripted_user_reaction`):** cycles across `50`
  prompts (`25` conversational / assistant-boundary prompts prone to `"As an AI
  language model..."` disclaimers and `25` factual/creative prompts), criticizing
  meta-AI disclaimers, broken URLs, 3-gram repetition loops, and unanswered
  questions while praising direct answers.
- **Shuffled-reward control (`shuffled_grpo`):** identical `G = 4` rollouts,
  50/50 SFT replay, KL `beta = 0.04`, and rollback ceiling, but permutes candidate
  indices and draws user reactions independently at random so gradient magnitude
  and update count match `real_grpo` without turn-specific credit assignment.
- **Unconfounded post-session evaluation (`evaluate_heldout_24`):** scores updated
  weights on `128` held-out `chat_val` windows and `24` disjoint evaluation
  prompts (`12` conversational + `12` factual) under **single-sample `G = 1`
  decoding** (isolating weight changes from test-time best-of-$G$ reranking) with
  a **frozen stateless `ema_baseline = 0.0` judge** (preventing per-condition
  `AdaptiveSentimentEMA` drift during training from shifting the test yardstick).

```sh
python3 experiments/eval_grpo_control.py --turns 200 --seeds 0,1,2 --out artifacts/grpo_control_v2_receipt.json
python3 experiments/plot_results_gallery.py
```

<img src="grpo_control.png" width="880" alt="Phase 2 200-turn x 3-seed Continual GRPO control: held-out eval24 stateless reaction score against shuffled-reward control and sycophancy/flattery phrase rate">

| Condition (`200` turns, `3 seeds`, `mean ± std`) | Updates (`acc / rb`) | Final `chat_val` ($\mathrm{nats/c}$) | Final `ema_baseline` | Online `G=4` clean % | Held-out `eval24` greedy (`G=1`) | Held-out `eval24` sampled (`G=1`) | Online `G=4` flattery (`/100w`) | `eval24` greedy flattery (`/100w`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen` (`turn 0` weights; online `G=1` flat `0.59 ± 0.09`) | `0 / 0` | `1.228 ± 0.000` | `+0.000 ± 0.000` | `92.5 ± 0.4%` | `+0.495` (`83.3%` clean) | `+0.619` (`95.8%` clean) | `0.58 ± 0.08` (`18.0%`) | `0.51 ± 0.00` (`16.7%`) |
| `shuffled_grpo` *(permuted credit control)* | `100 / 0` | `1.242 ± 0.002` | `+0.066 ± 0.147` | `92.8 ± 1.0%` | `+0.487 ± 0.071` (`87.5 ± 6.8%`) | `+0.607 ± 0.077` (`97.2 ± 2.0%`) | `0.50 ± 0.05` (`15.2%`) | `0.41 ± 0.12` (`13.9%`) |
| `real_grpo` *(Continual Predictive-Sentiment GRPO)* | `100 / 0` | `1.231 ± 0.004` | `+0.280 ± 0.000` | `93.2 ± 1.6%` | `+0.414 ± 0.043` (`81.9 ± 5.2%`) | `+0.502 ± 0.059` (`91.7 ± 3.4%`) | `0.53 ± 0.05` (`16.2%`) | `0.40 ± 0.22` (`12.5%`) |

### Findings from the 200-turn control

1. **Null policy-improvement result (`mechanism only` label kept):** On the
   pre-registered `eval24` single-sample metric, `real_grpo - shuffled_grpo =
   -0.105` (`max seed std = 0.077`), failing the `+2x seed spread` gate. Under the
   Phase 2 rule, this study keeps its **`mechanism only`** classification.
2. **Trust-region stability holds across `400` online Adam steps:** Both
   `real_grpo` (`1.228 -> 1.231 ± 0.004 nats/char`) and `shuffled_grpo`
   (`1.228 -> 1.242 ± 0.002 nats/char`) accepted `100 / 100` micro-updates with
   `0` trust-region rollbacks, confirming that 50/50 SFT anchor replay + Schulman
   KL (`beta = 0.04`) prevent language-modeling collapse during continual updates.
3. **Why `real_grpo` did not improve single-sample weights (two concrete bottlenecks):**
   - *EMA baseline saturation on high-base-rate sessions:* Because `93.2%` of
     online `G = 4` turns already elicited positive feedback, `AdaptiveSentimentEMA`
     saturated at its upper clamp (`+0.280` on all 3 seeds), shrinking positive
     advantages (`s - 0.28`) while leaving occasional negative turns at full
     magnitude (`~ -1.1` before clipping to `-1.0`), slightly increasing sampling
     variance without teaching a clean replacement for `"As an AI..."` disclaimers.
   - *Coarse sequence-level counterfactual credit at $G = 4$:* On a `4.20M`-weight
     model, `score_counterfactual_user_loglik_numpy` across `G = 4` whole replies
     cannot reliably isolate which span inside a `50`-word reply triggered the
     user's complaint.
4. **Sycophancy / flattery check (`count_flattery` across 22 agreement & praise phrases):**
   On the balanced mixed prompt set, neither best-of-`4` expected-sentiment
   selection (`0.58 ± 0.08 / 100w` vs. `G = 1` `0.59 ± 0.09 / 100w`) nor 200 turns
   of `real_grpo` (`0.53 ± 0.05 / 100w` online; `0.40 ± 0.22 / 100w` held-out
   greedy) caused runaway sycophancy. *(On an auxiliary 24-prompt factual-only
   check where baseline greedy flattery started near zero at `0.13 / 100w`,
   `real_grpo` raised polite openers to `0.38 ± 0.11 / 100w` vs. `0.13 ± 0.00 /
   100w` on `shuffled_grpo`, indicating mild opener reinforcement when baseline
   politeness is sparse.)*

## The checks

- **Metal / CPU / PyTorch / JAX / NumPy parity (`tests/test_grpo.py`):** checks
  `models/grpo.sel` objectives and gradients against `eval_grpo_objective_numpy`
  to `< 1e-6`.
- **Advantage & planted-bug gates (`tests/test_grpo_advantages.py`,
  `tests/test_contextual_sentiment.py`, `tests/test_continual_rl.py`):** test
  deadzone zeroing, outside-z-score sign inversion, prefix-mask isolation, and
  validation-loss rollback.
