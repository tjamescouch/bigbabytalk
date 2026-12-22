# Continual Predictive-Sentiment GRPO during live chat (`grpo.sel`)

[`models/grpo.sel`](../../models/grpo.sel) turns an interactive REPL conversation
into an online reinforcement learning loop — without a separate critic network
and without leaving Selection Calculus. At each turn $t$, `Baby` samples a group
of $G$ candidate `[Baby: a_t^{(g)} \n User: \hat u_{t+1}^{(g)}]` trajectories,
speaks $a_t^{(1)}$, and waits for the user's real next utterance $u_{t+1}$ to
score both **how the user reacted** and **how accurately each rollout predicted
what the user would say**.

```math
\ell_{\mathrm{GRPO}}(n_i, o_i, r^{\mathrm{ref}}_i, A_i) \;=\; \max\!\big(-\rho_i A_i,\; -\mathrm{clip}(\rho_i,\, 1-\epsilon,\, 1+\epsilon)\,A_i\big) \;+\; \beta\big(\exp(n_i - r^{\mathrm{ref}}_i) - (n_i - r^{\mathrm{ref}}_i) - 1\big)
```

```sh
python3 experiments/train_and_chat.py --chat-only --ckpt checkpoints/chat_r2_08_oasst2 --continual-rl --rl-group-size 6
python3 experiments/plot_results_gallery.py
```

<img src="grpo.png" width="880" alt="Continual Predictive-Sentiment GRPO: contextual reaction triad vs static word polarity, and the exact models/grpo.sel clipped surrogate + Schulman KL landscape">

## 1. One `.sel` objective: clipped GRPO + Schulman KL + SFT anchor replay

Let $n_i = \mathrm{xent}(\mathrm{net}_\theta(x)_i, y_i)$ denote the live token
negative log-likelihood, $o_i$ the rollout policy's NLL, and $r^{\mathrm{ref}}_i$
the frozen reference checkpoint's NLL. Importance ratio
$\rho_i = \exp(o_i - n_i)$ and Schulman's non-negative reverse-KL estimator
$\exp(n_i - r^{\mathrm{ref}}_i) - (n_i - r^{\mathrm{ref}}_i) - 1 \ge 0$ compile
straight to Apple Silicon Metal alongside `ALPHA_SFT`-weighted human-dialogue
anchor replay (`m_sft`):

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

Group-relative advantage normalization (`bigbabytalk/grpo.py`) centers and scales
each $G$-rollout group $(R^{(1)}, \dots, R^{(G)})$ with zero learned value head:

```math
R_t^{(g)} \;=\; s_{\mathrm{ctx}}(u_t,\, a_t^{(1)},\, u_{t+1}) \;+\; \lambda_{\mathrm{pred}}\,\mathrm{F1}\!\big(\hat u_{t+1}^{(g)},\; u_{t+1}\big),
\qquad
A_t^{(g)} \;=\; \frac{R_t^{(g)} - \mu_R}{\sigma_R + 10^{-6}}
```

---

## 2. Four-signal contextual reaction scorer (`bigbabytalk/sentiment.py`)

A naive word-polarity lexicon misreads *"Write a story about a terrible monster"*
as `-0.62` punishment and misses polite re-asks (*"Why does ice float on liquid
water?"* repeated verbatim after a non-answer). `UserSentimentScorer` combines
four local, `Apache-2.0`-clean signals:

1. **Contextual Triad Reaction Probe (`OASST2ContextualReactionProbe`, v2):**
   ridge probe trained on `OpenAssistant/oasst2` human-rated reaction triads
   $(u_t, a_t, u_{t+1}) \mapsto \text{satisfaction}(a_t)$ over a single causal
   `r2_08` forward pass `[User: u_t \n Baby: a_t \n User: u_{t+1}]`, empirically
   mean-centered so ordinary user questions score `0.00` instead of drifting
   negative.
2. **Target-aware conversational dynamics (`analyze_conversational_dynamics`):**
   separates second-person critique aimed at `Baby` (*"your answer makes no
   sense"* $\to -0.91$) from dark topic adjectives inside user requests
   (*"write a scary story about a terrible monster"* $\to +0.11$, suppressed
   inside the `|s| < 0.15` deadzone), rewards voluntary follow-up curiosity
   (*"tell me more"* $\to +1.00$), and penalizes unanswered re-ask repetition
   ($\mathrm{sim}(u_{t+1}, u_t) \to -0.85$).
3. **Winsorized & clamped per-user EMA (`AdaptiveSentimentEMA`):** adapts to a
   user's baseline tone within `[-0.30, +0.30]` without washing out sustained
   praise or sustained frustration (preventing hedonic-treadmill collapse).
4. **Explicit REPL overrides:** `/good`, `/bad`, `/predict`, and `/rl`.

---

## 3. Stability gates & live M3 Ultra REPL receipt

Continual online RL on small (`4.20M`-weight) models collapses quickly without
trust-region guards. [`bigbabytalk/continual_rl.py`](../../bigbabytalk/continual_rl.py)
enforces four invariants around every GPU update:

- **Neutral deadzone (`|s| < 0.15`):** ordinary factual turns contribute zero
  spurious policy-gradient drift unless user-prediction F1 separates candidates.
- **50/50 SFT anchor replay (`ALPHA_SFT`):** every microbatch pairs `rl = 8`
  episodic ring-buffer windows with `sft = 8` human-dialogue shard windows.
- **Frozen $\pi_{\mathrm{ref}}$ Schulman KL (`BETA = 0.04`):** anchors the live
  checkpoint to the initial dialogue model throughout the session.
- **Held-out validation rollback gate (`--rl-max-val-drop`):** evaluates
  held-out `val` after each Metal update and automatically restores the pre-step
  weights if validation cross-entropy degrades past the budget:

```text
[rl] turn #2 | sentiment=-0.07 (hybrid_oasst2_lexicon) | user-pred F1=0.20 | +win=6 (buf 18)
[rl:update] ACCEPTED step=27,830 | obj=0.3539 | kl=0.0013 | val=1.3469 nats/c (rl=8, sft=8, 13588 ms)
```

## The checks

- **Metal / CPU / NumPy VJP parity:** `tests/test_grpo.py` verifies `models/grpo.sel`
  forward objectives and parameter gradients against an independent `float64`
  NumPy implementation of clipped GRPO + Schulman KL (`< 1e-6`).
- **Contextual triad & anti-collapse tests:** `tests/test_contextual_sentiment.py`,
  `tests/test_continual_rl.py`, and `tests/test_continual_repl.py` pin topic-word
  immunity, re-ask penalties, clamped EMA stability, and validation-loss rollback.
