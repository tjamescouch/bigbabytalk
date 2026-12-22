# Continual Predictive-Sentiment GRPO (`grpo.sel`): mechanism implemented; no measured effect yet

Status: **mechanism only — implemented and unit-tested across Metal, PyTorch, JAX,
and `float64` NumPy; no controlled multi-turn benchmark against a shuffled-reward
baseline has been run yet.**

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

## 3. Trust-region guards & required Phase 2 controls

[`bigbabytalk/continual_rl.py`](../../bigbabytalk/continual_rl.py) wraps each GPU
update in a 50/50 SFT anchor replay batch (`rl = 8, sft = 8`), frozen-$\pi_{\mathrm{ref}}$
Schulman KL (`BETA = 0.04`), and a held-out validation rollback check
(`--rl-max-val-drop`). A single smoke update during an interactive session
confirmed the Metal execution path runs end-to-end (`step=27,830 | obj=0.3539 |
kl=0.0013 | val=1.3469 nats/c | ACCEPTED`), **but does not measure whether the
policy improves**.

Before claiming any RL improvement, Phase 2 requires:
- A **shuffled-reward control** against real rewards across $\ge 200$ turns with
  a repeatable scripted user (`>= 3` seeds), scored on held-out `chat_val` and a
  fixed prompt set.
- A **sycophancy / flattery check** tracking agreement and praise-phrase rates
  across real vs. shuffled runs, because `ContinualGRPOTrainer` selects the
  candidate reply predicted to elicit higher user satisfaction.

## The checks

- **Metal / CPU / PyTorch / JAX / NumPy parity (`tests/test_grpo.py`):** checks
  `models/grpo.sel` objectives and gradients against `eval_grpo_objective_numpy`
  to `< 1e-6`.
- **Advantage & planted-bug gates (`tests/test_grpo_advantages.py`,
  `tests/test_contextual_sentiment.py`, `tests/test_continual_rl.py`):** test
  deadzone zeroing, outside-z-score sign inversion, prefix-mask isolation, and
  validation-loss rollback.
