"""Continual Predictive-Sentiment GRPO buffer, 50/50 SFT anchor replay batcher,
and `nats/char` trust-region guarded online trainer (`PR 3`).

Connects:
  - `models/grpo.sel` & stateful multi-backend Adam runners (`bigbabytalk.grpo`),
  - License-clean user sentiment & friction scoring (`bigbabytalk.sentiment`),
  - Exact KV-cached rollout generation (`ALiBiSwiGLUDecoder` in `bigbabytalk.chat`),
  - Atomic checkpointing (`bigbabytalk.checkpoint`) with automatic bit-exact
    rollback whenever an online update degrades held-out `nats/char` past the
    configured trust-region ceiling.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
import time

import numpy as np

from .bpe import BPETokenizer
from .chat import (
    CHAT_END_TAG,
    STOP_STRINGS,
    ALiBiSwiGLUDecoder,
    eval_r2_08_loss_numpy,
    generate_reply,
)
from .checkpoint import save_checkpoint
from .corpus import sample_batch_64
from .grpo import (
    GRPOConfig,
    GrpoBatch,
    char_weighted_bpe_f1,
    compute_policy_action_advantages,
    compute_user_prediction_advantages,
    eval_grpo_objective_numpy,
    make_grpo_runner,
    pack_span_grpo_window,
    score_counterfactual_user_loglik_numpy,
)
from .rungs import RungSpec
from .sentiment import (
    OASST2ContextualReactionProbe,
    SentimentEstimate,
    UserSentimentScorer,
    apply_sentiment_deadzone,
)


USER_STOP_STRINGS: tuple[str, ...] = (CHAT_END_TAG, "\nBaby:", "\nUser:", "\nYou:")


@dataclass(frozen=True)
class ContinualRLConfig:
    """Configuration for online continual Predictive-Sentiment GRPO."""

    group_size: int = 6
    lr: float = 8.0e-5
    steps_per_update: int = 4
    update_every_turns: int = 2
    min_buffer_rows: int = 4
    buffer_capacity: int = 256
    rl_batch_rows: int = 8
    sft_anchor_rows: int = 8
    max_val_degradation_nats: float = 0.035
    sentiment_deadzone: float = 0.15
    enable_sentiment_ema: bool = True
    sentiment_ema_alpha: float = 0.22
    sentiment_ema_max_shift: float = 0.28
    direct_credit_weight: float = 0.35
    sentiment_cal_weight: float = 0.35
    user_pred_neutral_floor: float = 0.25
    user_pred_max_tokens: int = 44
    min_advantage_abs: float = 1e-4
    grpo: GRPOConfig = field(default_factory=GRPOConfig)

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError(f"Continual GRPO requires group_size >= 2, got {self.group_size}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.steps_per_update < 1:
            raise ValueError(f"steps_per_update must be >= 1, got {self.steps_per_update}")
        if self.buffer_capacity < 4:
            raise ValueError(f"buffer_capacity must be >= 4, got {self.buffer_capacity}")
        if self.max_val_degradation_nats < 0.0:
            raise ValueError(
                f"max_val_degradation_nats must be >= 0, got {self.max_val_degradation_nats}"
            )


@dataclass(frozen=True)
class EpisodicWindow:
    """Single length-`L` rollout window stored in `EpisodicGRPORingBuffer`."""

    X: np.ndarray
    Y: np.ndarray
    OldNLL: np.ndarray
    RefNLL: np.ndarray
    Adv: np.ndarray
    RlMask: np.ndarray
    kind: str  # "policy" | "user_pred"
    priority: float
    turn_id: int


class EpisodicGRPORingBuffer:
    """Bounded priority-weighted FIFO ring buffer of validated span-masked RL windows."""

    def __init__(self, *, capacity: int = 256, seq_len: int) -> None:
        if capacity < 1 or seq_len < 2:
            raise ValueError(f"Invalid ring buffer capacity={capacity}, seq_len={seq_len}")
        self.capacity = int(capacity)
        self.seq_len = int(seq_len)
        self._items: deque[EpisodicWindow] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._items)

    @property
    def items(self) -> tuple[EpisodicWindow, ...]:
        return tuple(self._items)

    def add_packed_row(
        self,
        row: dict[str, np.ndarray],
        *,
        kind: str,
        priority: float,
        turn_id: int,
        prefix_guard_tokens: int = 0,
    ) -> EpisodicWindow:
        if kind not in ("policy", "user_pred"):
            raise ValueError(f"Unknown window kind {kind!r}")
        L = self.seq_len
        x = np.asarray(row["X"], dtype=np.int32)
        y = np.asarray(row["Y"], dtype=np.int32)
        onll = np.asarray(row["OldNLL"], dtype=np.float64)
        rnll = np.asarray(row["RefNLL"], dtype=np.float64)
        adv = np.asarray(row["Adv"], dtype=np.float64)
        m_rl = np.asarray(row["RlMask"], dtype=np.float64)

        for nm, arr in (("X", x), ("Y", y), ("OldNLL", onll), ("RefNLL", rnll), ("Adv", adv), ("RlMask", m_rl)):
            if arr.shape != (L,):
                raise ValueError(f"Window {nm} shape {arr.shape} != ({L},)")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Window {nm} has non-finite entries")

        if not np.all((m_rl == 0.0) | (m_rl == 1.0)):
            raise ValueError("RlMask must be strictly binary {0.0, 1.0}")
        active = int(np.sum(m_rl))
        if active < 1:
            raise ValueError("RlMask must mark at least 1 target span token")
        if prefix_guard_tokens > 0 and np.any(m_rl[: int(prefix_guard_tokens)] != 0.0):
            raise ValueError(
                f"Span-mask boundary violation: RlMask leaked into first {prefix_guard_tokens} prompt-prefix positions"
            )
        if np.any(adv[m_rl == 0.0] != 0.0):
            raise ValueError("Span-mask boundary violation: non-zero Adv outside RlMask == 1")

        win = EpisodicWindow(
            X=x.copy(),
            Y=y.copy(),
            OldNLL=onll.copy(),
            RefNLL=rnll.copy(),
            Adv=adv.copy(),
            RlMask=m_rl.copy(),
            kind=kind,
            priority=float(max(1e-3, priority)),
            turn_id=int(turn_id),
        )
        self._items.append(win)
        return win

    def sample_rl_rows(self, n_rows: int, rng: np.random.Generator) -> list[EpisodicWindow]:
        buf = list(self._items)
        if not buf:
            raise ValueError("Cannot sample from an empty EpisodicGRPORingBuffer")
        k = max(1, min(int(n_rows), len(buf)))
        weights = np.array([w.priority for w in buf], dtype=np.float64)
        weights /= np.sum(weights)
        chosen = rng.choice(len(buf), size=k, replace=False, p=weights)
        return [buf[int(i)] for i in chosen]


def _extract_last_user_utterance(prompt_text: str) -> str:
    """Extract trailing `u_t` from `...User: <u_t>\\nBaby:` dialogue prompts."""
    txt = (prompt_text or "").strip()
    marker = "User:"
    idx = txt.rfind(marker)
    if idx == -1:
        return ""
    tail = txt[idx + len(marker) :]
    b_idx = tail.find("\nBaby:")
    if b_idx != -1:
        tail = tail[:b_idx]
    return tail.strip()


@dataclass(frozen=True)
class PendingTurnRollout:
    """Captured turn-`t` policy group and idle-time user-token prediction group."""

    turn_id: int
    prompt_text: str
    prompt_ids: np.ndarray
    candidate_replies: tuple[str, ...]
    candidate_reply_ids: tuple[np.ndarray, ...]
    chosen_index: int
    chosen_reply: str
    predicted_user_texts: tuple[str, ...]
    predicted_user_ids: tuple[np.ndarray, ...]
    predicted_user_sentiments: np.ndarray
    rollout_params: dict[str, np.ndarray]
    user_utterance: str = ""


@dataclass(frozen=True)
class UpdateReceipt:
    """Telemetry and trust-region outcome for one continual GRPO micro-chunk update."""

    accepted: bool
    reason: str
    step: int
    grpo_obj: float
    mean_kl: float
    clip_fraction: float
    baseline_val_nats_per_char: float
    pre_val_nats_per_char: float
    post_val_nats_per_char: float
    rl_rows: int
    sft_rows: int
    elapsed_ms: float


@dataclass(frozen=True)
class TurnScoreReport:
    """Per-turn continual RL scoring & optional update receipt."""

    turn_id: int
    actual_user_text: str
    sentiment: SentimentEstimate
    gated_sentiment: float
    best_user_pred_f1: float
    mean_user_pred_f1: float
    best_predicted_user_text: str
    user_pred_f1s: tuple[float, ...]
    policy_advantages: np.ndarray
    user_pred_advantages: np.ndarray
    windows_added: int
    buffer_size: int
    update_receipt: UpdateReceipt | None


class ContinualGRPOTrainer:
    """Online Predictive-Sentiment GRPO trainer with frozen reference KL,
    50/50 SFT anchor replay, and automatic `nats/char` trust-region rollback.
    """

    def __init__(
        self,
        *,
        spec: RungSpec,
        params: dict[str, np.ndarray],
        bpe: BPETokenizer,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        anchor_stream: np.ndarray | None = None,
        opt_m: dict[str, np.ndarray] | None = None,
        opt_v: dict[str, np.ndarray] | None = None,
        cur_step: int = 0,
        cfg: ContinualRLConfig = ContinualRLConfig(),
        sentiment_scorer: UserSentimentScorer | None = None,
        ckpt_dir: Path | None = None,
        ckpt_extra: dict | None = None,
        backend: str = "auto",
        sel2metal_bin: str | None = None,
        seed: int = 0,
    ) -> None:
        self.spec = spec
        self.bpe = bpe
        self.vocab_size = int(bpe.vocab_size)
        self.clen = np.asarray(bpe.token_char_lengths, dtype=np.float64)
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed + 9001)
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else None
        self.ckpt_extra = dict(ckpt_extra or {})

        self.X_val = np.asarray(X_val, dtype=np.int32)
        self.Y_val = np.asarray(Y_val, dtype=np.int32)
        if self.X_val.ndim != 2 or self.X_val.shape[1] != spec.L or self.Y_val.shape != self.X_val.shape:
            raise ValueError(
                f"X_val/Y_val must have shape [N, {spec.L}], got {self.X_val.shape} / {self.Y_val.shape}"
            )
        self.anchor_stream = anchor_stream

        # Frozen reference policy pi_ref (`params_ref`) for exact Schulman KL anchoring
        self.params_ref: dict[str, np.ndarray] = {
            k: np.array(v, dtype=np.float32, copy=True) for k, v in params.items()
        }
        self.runner, self.backend_banner = make_grpo_runner(
            spec=spec,
            vocab_size=self.vocab_size,
            clen=self.clen,
            X_val=self.X_val,
            Y_val=self.Y_val,
            params=params,
            opt_m=opt_m,
            opt_v=opt_v,
            cur_step=cur_step,
            cfg=cfg.grpo,
            backend=backend,
            sel2metal_bin=sel2metal_bin,
            seed=seed,
        )
        self.buffer = EpisodicGRPORingBuffer(capacity=cfg.buffer_capacity, seq_len=spec.L)
        self.sentiment_scorer = (
            sentiment_scorer
            if sentiment_scorer is not None
            else UserSentimentScorer(
                params=self.params_ref,
                bpe=bpe,
                deadzone=cfg.sentiment_deadzone,
                enable_ema=cfg.enable_sentiment_ema,
                ema_alpha=cfg.sentiment_ema_alpha,
                max_ema_shift=cfg.sentiment_ema_max_shift,
            )
        )

        self.baseline_val_nats_per_char = self.eval_val_nats_per_char(self.params)
        self.current_val_nats_per_char = self.baseline_val_nats_per_char

        self.turn_counter = 0
        self.scored_turns = 0
        self.turns_since_update = 0
        self.accepted_updates = 0
        self.rolled_back_updates = 0
        self.update_history: list[UpdateReceipt] = []
        self.last_pending: PendingTurnRollout | None = None
        self.last_report: TurnScoreReport | None = None
        self._user_bridge_ids = bpe.encode("\nUser:")

    @property
    def params(self) -> dict[str, np.ndarray]:
        return self.runner.params

    def eval_val_nats_per_char(self, params: dict[str, np.ndarray] | None = None) -> float:
        p = self.params if params is None else params
        return eval_r2_08_loss_numpy(
            p,
            self.X_val,
            self.Y_val,
            token_char_lengths=self.clen,
            start_pos=self.spec.L2,
            dtype=np.float32,
        )

    def rollout_reply_and_user_predictions(
        self,
        decoder: ALiBiSwiGLUDecoder,
        prompt_text: str,
        *,
        user_utterance: str | None = None,
        context_limit: int | None = None,
        max_new_tokens: int = 160,
        temperature: float = 0.72,
        top_p: float = 0.90,
        repetition_penalty: float = 1.12,
        seed: int | None = None,
    ) -> PendingTurnRollout:
        """Sample `G` candidate `Baby:` replies, pick the highest expected-sentiment reply,
        and sample `G` predicted `\\nUser:` token continuations for next-turn verification.
        """
        self.turn_counter += 1
        t_id = self.turn_counter
        ctx = int(context_limit or self.spec.L)
        G = int(self.cfg.group_size)
        base_seed = int(self.rng.integers(0, 2**30)) if seed is None else int(seed)
        snap_params = {k: v.copy() for k, v in self.params.items()}
        u_prev_txt = (
            user_utterance.strip()
            if user_utterance is not None
            else _extract_last_user_utterance(prompt_text)
        )

        p_ids = self.bpe.encode(prompt_text)
        if p_ids.size == 0:
            p_ids = self.bpe.encode("User: Hi\nBaby:")

        base_temp = max(0.25, float(temperature))
        cand_texts: list[str] = []
        cand_ids: list[np.ndarray] = []
        cand_exp_sent: list[float] = []

        for g in range(G):
            # Mild temperature spread across group members guarantees distinct rollouts
            t_g = base_temp * (0.88 + 0.28 * (float(g) / max(1.0, float(G - 1))))
            rep_txt = generate_reply(
                decoder,
                self.bpe,
                prompt_text,
                context_limit=ctx,
                max_new_tokens=max_new_tokens,
                temperature=t_g,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop_strings=STOP_STRINGS,
                strip_leading_space=True,
                seed=base_seed + g * 31,
            ).strip()
            if not rep_txt:
                rep_txt = "..."
            r_ids = self.bpe.encode(" " + rep_txt)
            cand_texts.append(rep_txt)
            cand_ids.append(r_ids)

            # Fast 1-sample short user-reaction lookahead scored contextually without mutating EMA
            lookahead_prompt = f"{prompt_text} {rep_txt}\nUser:"
            pred_u_look = generate_reply(
                decoder,
                self.bpe,
                lookahead_prompt,
                context_limit=ctx,
                max_new_tokens=min(24, self.cfg.user_pred_max_tokens),
                temperature=max(0.45, base_temp * 0.9),
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop_strings=USER_STOP_STRINGS,
                strip_leading_space=True,
                seed=base_seed + 1000 + g * 37,
            ).strip()
            est_s = (
                self.sentiment_scorer.peek_score(
                    pred_u_look,
                    prev_user_text=u_prev_txt,
                    baby_reply=rep_txt,
                ).score
                if pred_u_look
                else 0.0
            )
            cand_exp_sent.append(est_s)

        chosen_idx = int(np.argmax(np.asarray(cand_exp_sent, dtype=np.float64)))
        chosen_reply = cand_texts[chosen_idx]

        # Sample Group A: G predicted `\nUser:` utterances conditioned on the displayed reply
        user_pred_prompt = f"{prompt_text} {chosen_reply}\nUser:"
        pred_u_texts: list[str] = []
        pred_u_ids: list[np.ndarray] = []
        pred_u_sents: list[float] = []
        for g in range(G):
            t_g = max(0.35, base_temp * (0.85 + 0.35 * (float(g) / max(1.0, float(G - 1)))))
            u_txt = generate_reply(
                decoder,
                self.bpe,
                user_pred_prompt,
                context_limit=ctx,
                max_new_tokens=self.cfg.user_pred_max_tokens,
                temperature=t_g,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop_strings=USER_STOP_STRINGS,
                strip_leading_space=True,
                seed=base_seed + 5000 + g * 43,
            ).strip()
            if not u_txt:
                u_txt = "..."
            u_ids = self.bpe.encode(" " + u_txt)
            pred_u_texts.append(u_txt)
            pred_u_ids.append(u_ids)
            pred_u_sents.append(
                self.sentiment_scorer.peek_score(
                    u_txt,
                    prev_user_text=u_prev_txt,
                    baby_reply=chosen_reply,
                ).score
            )

        return PendingTurnRollout(
            turn_id=t_id,
            prompt_text=prompt_text,
            prompt_ids=p_ids,
            candidate_replies=tuple(cand_texts),
            candidate_reply_ids=tuple(cand_ids),
            chosen_index=chosen_idx,
            chosen_reply=chosen_reply,
            predicted_user_texts=tuple(pred_u_texts),
            predicted_user_ids=tuple(pred_u_ids),
            predicted_user_sentiments=np.asarray(pred_u_sents, dtype=np.float64),
            rollout_params=snap_params,
            user_utterance=u_prev_txt,
        )

    def _enqueue_turn_windows(
        self,
        pending: PendingTurnRollout,
        actual_user_ids: np.ndarray,
        sent_est: SentimentEstimate,
        gated_s: float,
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, ...], int]:
        added = 0
        # 1. Group A: User-token prediction windows (`\nUser:` tokens)
        f1_list = tuple(
            char_weighted_bpe_f1(p_ids, actual_user_ids, self.clen)
            for p_ids in pending.predicted_user_ids
        )
        adv_pred, _ = compute_user_prediction_advantages(
            list(pending.predicted_user_ids),
            pending.predicted_user_sentiments,
            actual_user_ids,
            sent_est.score,
            self.clen,
            sentiment_cal_weight=self.cfg.sentiment_cal_weight,
            neutral_floor=self.cfg.user_pred_neutral_floor,
        )
        user_prefix_ids = np.concatenate(
            [
                pending.prompt_ids,
                pending.candidate_reply_ids[pending.chosen_index],
                self._user_bridge_ids,
            ]
        )
        for g, a_val in enumerate(adv_pred.tolist()):
            if abs(a_val) < self.cfg.min_advantage_abs:
                continue
            packed = pack_span_grpo_window(
                user_prefix_ids,
                pending.predicted_user_ids[g],
                pending.rollout_params,
                self.params_ref,
                a_val,
                seq_len=self.spec.L,
            )
            if packed is not None:
                prio = 0.20 + 0.5 * abs(sent_est.score) + abs(a_val)
                self.buffer.add_packed_row(packed, kind="user_pred", priority=prio, turn_id=pending.turn_id)
                added += 1

        # 2. Group B: Sentiment-gated counterfactual policy windows (`Baby:` tokens)
        cond_ll = score_counterfactual_user_loglik_numpy(
            pending.rollout_params,
            pending.prompt_ids,
            list(pending.candidate_reply_ids),
            self._user_bridge_ids,
            actual_user_ids,
            self.clen,
            context_limit=self.spec.L,
        )
        adv_act = compute_policy_action_advantages(
            cond_ll,
            pending.chosen_index,
            sent_est.score,
            deadzone=self.cfg.sentiment_deadzone,
            direct_credit_weight=self.cfg.direct_credit_weight,
        )
        if abs(gated_s) > 0.0:
            for g, a_val in enumerate(adv_act.tolist()):
                if abs(a_val) < self.cfg.min_advantage_abs:
                    continue
                packed = pack_span_grpo_window(
                    pending.prompt_ids,
                    pending.candidate_reply_ids[g],
                    pending.rollout_params,
                    self.params_ref,
                    a_val,
                    seq_len=self.spec.L,
                )
                if packed is not None:
                    prio = 0.35 + abs(gated_s) + abs(a_val)
                    self.buffer.add_packed_row(packed, kind="policy", priority=prio, turn_id=pending.turn_id)
                    added += 1

        return adv_act, adv_pred, f1_list, added

    def observe_user_turn(
        self,
        pending: PendingTurnRollout,
        actual_user_text: str,
        *,
        explicit_sentiment: float | None = None,
        abrupt_reset: bool = False,
        auto_update: bool = True,
    ) -> TurnScoreReport:
        """Score the pending turn against the user's actual utterance + sentiment,
        append dual-group RL windows to the episodic buffer, and run an online
        micro-chunk update when due.
        """
        clean_u = (actual_user_text or "").strip()
        u_ids = self.bpe.encode(" " + clean_u) if clean_u else np.zeros((0,), dtype=np.int64)
        # Evaluate contextual `(u_t, a_t, u_{t+1})` sentiment strictly ONCE per turn so
        # per-user AdaptiveSentimentEMA updates exactly once per real human message!
        sent_est = self.sentiment_scorer.score(
            clean_u,
            prev_user_text=pending.user_utterance,
            baby_reply=pending.chosen_reply,
            explicit_override=explicit_sentiment,
            abrupt_reset=abrupt_reset,
            update_ema=True,
        )
        gated_s = (
            sent_est.score
            if (explicit_sentiment is not None or abrupt_reset)
            else apply_sentiment_deadzone(sent_est.score, self.cfg.sentiment_deadzone)
        )

        if u_ids.size > 0:
            adv_act, adv_pred, f1s, added = self._enqueue_turn_windows(pending, u_ids, sent_est, gated_s)
        else:
            # e.g. abrupt `/reset` with no user text: apply direct policy penalty on chosen reply
            f1s = tuple(0.0 for _ in pending.predicted_user_ids)
            adv_pred = np.zeros((len(pending.predicted_user_ids),), dtype=np.float64)
            adv_act = compute_policy_action_advantages(
                np.zeros((len(pending.candidate_reply_ids),), dtype=np.float64),
                pending.chosen_index,
                sent_est.score,
                deadzone=0.0,
                direct_credit_weight=1.0,
            )
            added = 0
            for g, a_val in enumerate(adv_act.tolist()):
                if abs(a_val) < self.cfg.min_advantage_abs:
                    continue
                packed = pack_span_grpo_window(
                    pending.prompt_ids,
                    pending.candidate_reply_ids[g],
                    pending.rollout_params,
                    self.params_ref,
                    a_val,
                    seq_len=self.spec.L,
                )
                if packed is not None:
                    self.buffer.add_packed_row(
                        packed,
                        kind="policy",
                        priority=0.5 + abs(sent_est.score) + abs(a_val),
                        turn_id=pending.turn_id,
                    )
                    added += 1

        self.scored_turns += 1
        if added > 0:
            self.turns_since_update += 1

        upd_receipt: UpdateReceipt | None = None
        if (
            auto_update
            and self.turns_since_update >= self.cfg.update_every_turns
            and len(self.buffer) >= self.cfg.min_buffer_rows
        ):
            upd_receipt = self.run_update()

        best_idx = int(np.argmax(np.asarray(f1s, dtype=np.float64))) if f1s else 0
        report = TurnScoreReport(
            turn_id=pending.turn_id,
            actual_user_text=clean_u,
            sentiment=sent_est,
            gated_sentiment=gated_s,
            best_user_pred_f1=float(f1s[best_idx]) if f1s else 0.0,
            mean_user_pred_f1=float(np.mean(f1s)) if f1s else 0.0,
            best_predicted_user_text=pending.predicted_user_texts[best_idx] if pending.predicted_user_texts else "",
            user_pred_f1s=f1s,
            policy_advantages=adv_act,
            user_pred_advantages=adv_pred,
            windows_added=added,
            buffer_size=len(self.buffer),
            update_receipt=upd_receipt,
        )
        self.last_pending = pending
        self.last_report = report
        return report

    def apply_explicit_feedback_on_last_turn(
        self,
        explicit_sentiment: float,
        *,
        note_text: str = "",
        force_update: bool = True,
    ) -> TurnScoreReport | None:
        """Re-score the most recent turn with an explicit `/good` or `/bad` user signal."""
        if self.last_pending is None:
            return None
        ref_txt = note_text.strip() or (self.last_report.actual_user_text if self.last_report else "")
        rep = self.observe_user_turn(
            self.last_pending,
            ref_txt,
            explicit_sentiment=float(np.clip(explicit_sentiment, -1.0, 1.0)),
            auto_update=False,
        )
        if force_update and len(self.buffer) >= max(2, min(self.cfg.min_buffer_rows, len(self.buffer))):
            upd = self.run_update()
            rep = TurnScoreReport(
                turn_id=rep.turn_id,
                actual_user_text=rep.actual_user_text,
                sentiment=rep.sentiment,
                gated_sentiment=rep.gated_sentiment,
                best_user_pred_f1=rep.best_user_pred_f1,
                mean_user_pred_f1=rep.mean_user_pred_f1,
                best_predicted_user_text=rep.best_predicted_user_text,
                user_pred_f1s=rep.user_pred_f1s,
                policy_advantages=rep.policy_advantages,
                user_pred_advantages=rep.user_pred_advantages,
                windows_added=rep.windows_added,
                buffer_size=len(self.buffer),
                update_receipt=upd,
            )
            self.last_report = rep
        return rep

    def _assemble_mixed_batch(self) -> tuple[GrpoBatch, int, int]:
        rl_wins = self.buffer.sample_rl_rows(self.cfg.rl_batch_rows, self.rng)
        n_rl = len(rl_wins)
        L = self.spec.L

        X_parts = [np.stack([w.X for w in rl_wins], axis=0)]
        Y_parts = [np.stack([w.Y for w in rl_wins], axis=0)]
        O_parts = [np.stack([w.OldNLL for w in rl_wins], axis=0)]
        R_parts = [np.stack([w.RefNLL for w in rl_wins], axis=0)]
        A_parts = [np.stack([w.Adv for w in rl_wins], axis=0)]
        Mrl_parts = [np.stack([w.RlMask for w in rl_wins], axis=0)]
        Msft_parts = [np.zeros((n_rl, L), dtype=np.float64)]

        n_sft = 0
        if (
            self.cfg.sft_anchor_rows > 0
            and self.cfg.grpo.alpha_sft > 0.0
            and self.anchor_stream is not None
            and int(self.anchor_stream.shape[0]) > L + 2
        ):
            n_sft = int(self.cfg.sft_anchor_rows)
            sft_seed = int(self.rng.integers(0, 2**31 - 1))
            Xs, Ys = sample_batch_64(self.anchor_stream, L, n_sft, sft_seed)
            X_parts.append(np.asarray(Xs, dtype=np.int32))
            Y_parts.append(np.asarray(Ys, dtype=np.int32))
            O_parts.append(np.zeros((n_sft, L), dtype=np.float64))
            R_parts.append(np.zeros((n_sft, L), dtype=np.float64))
            A_parts.append(np.zeros((n_sft, L), dtype=np.float64))
            Mrl_parts.append(np.zeros((n_sft, L), dtype=np.float64))
            Msft_parts.append(np.ones((n_sft, L), dtype=np.float64))

        batch = GrpoBatch(
            Xtr=np.concatenate(X_parts, axis=0),
            Ytr=np.concatenate(Y_parts, axis=0),
            OldNLL=np.concatenate(O_parts, axis=0),
            RefNLL=np.concatenate(R_parts, axis=0),
            Adv=np.concatenate(A_parts, axis=0),
            RlMask=np.concatenate(Mrl_parts, axis=0),
            SftMask=np.concatenate(Msft_parts, axis=0),
        ).validate(expected_L=L, vocab_size=self.vocab_size)
        return batch, n_rl, n_sft

    def run_update(
        self,
        *,
        lr_override: float | None = None,
        steps_override: int | None = None,
    ) -> UpdateReceipt:
        """Execute one online GRPO + SFT-anchor micro-chunk with automatic `nats/char`
        trust-region rollback if held-out validation loss degrades past ceiling.
        """
        if len(self.buffer) == 0:
            raise ValueError("Cannot run_update() with an empty episodic buffer")

        t0 = time.time()
        lr_eff = float(self.cfg.lr if lr_override is None else lr_override)
        steps_eff = int(self.cfg.steps_per_update if steps_override is None else steps_override)
        pre_val = self.current_val_nats_per_char
        snap = self.runner.snapshot_state()
        batch, n_rl, n_sft = self._assemble_mixed_batch()

        chunk_out = self.runner.run_grpo_chunk(
            batch,
            steps=steps_eff,
            lr=lr_eff,
            minibatch_size=min(batch.num_rows, max(4, self.spec.batch)),
        )
        post_val = float(chunk_out["val_tail_nats_per_char"])
        diag = eval_grpo_objective_numpy(self.runner.params, batch, cfg=self.cfg.grpo, dtype=np.float32)
        elapsed_ms = 1000.0 * (time.time() - t0)

        ceiling = self.baseline_val_nats_per_char + float(self.cfg.max_val_degradation_nats)
        if (not math.isfinite(post_val)) or (not math.isfinite(diag["grpo_obj"])) or (post_val > ceiling):
            self.runner.restore_state(snap)
            self.rolled_back_updates += 1
            self.turns_since_update = 0
            rec = UpdateReceipt(
                accepted=False,
                reason=f"trust_region_rollback ({post_val:.4f} > {ceiling:.4f} nats/char)",
                step=self.runner.cur_step,
                grpo_obj=float(diag["grpo_obj"]),
                mean_kl=float(diag["mean_kl"]),
                clip_fraction=float(diag["clip_fraction"]),
                baseline_val_nats_per_char=self.baseline_val_nats_per_char,
                pre_val_nats_per_char=pre_val,
                post_val_nats_per_char=post_val,
                rl_rows=n_rl,
                sft_rows=n_sft,
                elapsed_ms=elapsed_ms,
            )
            self.update_history.append(rec)
            return rec

        self.current_val_nats_per_char = post_val
        self.accepted_updates += 1
        self.turns_since_update = 0
        # Ratchet baseline downward only when held-out generalization improves
        if post_val < self.baseline_val_nats_per_char:
            self.baseline_val_nats_per_char = post_val

        if self.ckpt_dir is not None:
            extra = {
                **self.ckpt_extra,
                "val_tail_nats_per_char": post_val,
                "continual_rl_accepted_updates": self.accepted_updates,
                "continual_rl_rolled_back_updates": self.rolled_back_updates,
                "continual_rl_scored_turns": self.scored_turns,
            }
            save_checkpoint(
                self.ckpt_dir,
                rung=self.spec.name,
                step=self.runner.cur_step,
                chars_seen=int(self.ckpt_extra.get("chars_seen", 0)),
                seed=self.seed,
                params=self.runner.params,
                opt_m=self.runner.opt_m,
                opt_v=self.runner.opt_v,
                history=[],
                extra=extra,
                keep_last=2,
            )

        rec = UpdateReceipt(
            accepted=True,
            reason="accepted",
            step=self.runner.cur_step,
            grpo_obj=float(diag["grpo_obj"]),
            mean_kl=float(diag["mean_kl"]),
            clip_fraction=float(diag["clip_fraction"]),
            baseline_val_nats_per_char=self.baseline_val_nats_per_char,
            pre_val_nats_per_char=pre_val,
            post_val_nats_per_char=post_val,
            rl_rows=n_rl,
            sft_rows=n_sft,
            elapsed_ms=elapsed_ms,
        )
        self.update_history.append(rec)
        return rec

    def status_summary(self) -> dict[str, object]:
        rp = getattr(self.sentiment_scorer, "reaction_probe", None)
        return {
            "backend": self.backend_banner,
            "step": self.runner.cur_step,
            "scored_turns": self.scored_turns,
            "buffer_size": len(self.buffer),
            "buffer_capacity": self.buffer.capacity,
            "accepted_updates": self.accepted_updates,
            "rolled_back_updates": self.rolled_back_updates,
            "baseline_val_nats_per_char": self.baseline_val_nats_per_char,
            "current_val_nats_per_char": self.current_val_nats_per_char,
            "trust_ceiling_nats_per_char": self.baseline_val_nats_per_char + self.cfg.max_val_degradation_nats,
            "sentiment_ema_baseline": self.sentiment_scorer.ema_baseline,
            "reaction_probe_cv_corr": float(rp.cv_corr) if rp is not None else None,
        }


def infer_r2_08_spec_from_params(
    params: dict[str, np.ndarray],
    *,
    context_tokens: int = 192,
    meta: dict | None = None,
) -> RungSpec:
    """Reconstruct a `RungSpec` matching a loaded `r2_08` parameter dictionary."""
    info = meta or {}
    L = int(context_tokens or info.get("L", 192))
    DM = int(params["embed0.Em"].shape[1])
    NH = int(params["attn0.Wq"].shape[0])
    DK = int(params["attn0.Wq"].shape[1])
    dhg = int(params["ffn0.Wg"].shape[0])
    DH = int(info.get("DH") or round(1.5 * float(dhg)))
    NL = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    batch = int(info.get("batch", 16))
    peak_lr = float(info.get("peak_lr", 1e-3))
    return RungSpec(
        name=str(info.get("preset", "chat_rl")),
        stage="continual_rl",
        L=L,
        DM=DM,
        DK=DK,
        NH=NH,
        DH=DH,
        NL=NL,
        lr=peak_lr,
        weight_decay=0.01,
        grad_clip=1.0,
        batch=batch,
        passes=1.0,
        target_chars=L * batch * 64,
        warmup_steps=0,
        dtype="f32",
        predicted_nats=0.9,
        gate_rule="continual predictive-sentiment GRPO",
    )


def build_continual_rl_trainer_from_bundle(
    params: dict[str, np.ndarray],
    bpe: BPETokenizer,
    *,
    context_tokens: int = 192,
    meta: dict | None = None,
    ckpt_dir: Path | None = None,
    cfg: ContinualRLConfig = ContinualRLConfig(),
    backend: str = "auto",
    sel2metal_bin: str | None = None,
    eval_windows: int = 32,
    require_chat_sft: bool = True,
    seed: int = 0,
) -> ContinualGRPOTrainer:
    """Build a ready-to-run `ContinualGRPOTrainer` from a loaded chat bundle.

    Enforces native-dialogue hygiene (`require_chat_sft=True`): refuses to wrap
    raw prose checkpoints (`has_chat_sft=False`) in synthetic `User:`/`Baby:` RL.
    """
    import os
    from .checkpoint import latest_checkpoint_path, load_checkpoint
    from .corpus import make_eval_windows
    from .instruct_corpora import OASST2_FILENAME

    info = dict(meta or {})
    has_chat = (
        bool(info["has_chat_sft"])
        if "has_chat_sft" in info
        else bool(info.get("chat_val_tail_nats_per_char") is not None)
    )
    if require_chat_sft and not has_chat:
        raise ValueError(
            "Continual User:/Baby: GRPO requires a native dialogue-trained checkpoint "
            "(--corpus oasst2, --corpus simplewiki, or custom --input with native User:/Baby: turns)."
        )

    spec = infer_r2_08_spec_from_params(params, context_tokens=context_tokens, meta=info)
    opt_m: dict[str, np.ndarray] = {}
    opt_v: dict[str, np.ndarray] = {}
    cur_step = int(info.get("step", 0))
    if ckpt_dir is not None and latest_checkpoint_path(Path(ckpt_dir)) is not None:
        st = load_checkpoint(Path(ckpt_dir))
        opt_m = st.opt_m
        opt_v = st.opt_v
        cur_step = st.step

    anchor_stream: np.ndarray | None = None
    X_val: np.ndarray | None = None
    Y_val: np.ndarray | None = None
    shards_dir_s = info.get("shards_dir")
    if shards_dir_s:
        sdir = Path(str(shards_dir_s))
        for tr_name in ("chat_train.u16.bin", "train.u16.bin"):
            tr_p = sdir / tr_name
            if tr_p.exists() and tr_p.stat().st_size >= (spec.L + 4) * 2:
                n_tok = tr_p.stat().st_size // 2
                anchor_stream = np.memmap(tr_p, dtype=np.uint16, mode="r", shape=(n_tok,))
                break
        for va_name in ("chat_val.u16.bin", "val.u16.bin"):
            va_p = sdir / va_name
            if va_p.exists() and va_p.stat().st_size >= (spec.L + 2) * 2:
                n_vtok = va_p.stat().st_size // 2
                va_mm = np.memmap(va_p, dtype=np.uint16, mode="r", shape=(n_vtok,))
                X_val, Y_val = make_eval_windows(
                    va_mm, spec.L, max_windows=max(4, int(eval_windows)), stride=spec.L2
                )
                break

    if (X_val is None or Y_val is None) and anchor_stream is not None:
        X_val, Y_val = make_eval_windows(
            anchor_stream, spec.L, max_windows=max(4, min(16, int(eval_windows))), stride=spec.L2
        )
    if X_val is None or Y_val is None:
        # Standalone checkpoint fallback when original token shards were moved
        fallback_dialogue = (
            "User: Hello, can you explain how a compass works?\n"
            "Baby: A compass needle is a small magnet that aligns with Earth's magnetic field.\n"
            "User: Thank you, that makes sense!\n"
            "Baby: You are welcome! Feel free to ask another question.<|end|>\n\n"
        ) * max(4, (spec.L // 16) + 2)
        fb_ids = bpe.encode(fallback_dialogue).astype(np.uint16)
        X_val, Y_val = make_eval_windows(fb_ids, spec.L, max_windows=4, stride=max(1, spec.L2))

    # Load or fit v2 contextual `(u_t, a_t, u_{t+1})` Apache-2.0 OASST2 reaction probe
    # (stored under `oasst2_reaction_probe_v2.npz` so legacy v1 single-turn caches upgrade cleanly)
    reaction_probe: OASST2ContextualReactionProbe | None = None
    probe_cache = (Path(ckpt_dir) / "oasst2_reaction_probe_v2.npz") if ckpt_dir is not None else None
    if probe_cache is not None and probe_cache.exists():
        try:
            cand = OASST2ContextualReactionProbe.load(probe_cache)
            if cand.matches_params(params):
                reaction_probe = cand
        except Exception:
            reaction_probe = None
    if reaction_probe is None:
        cache_root = Path(os.environ.get("SEL_DATA_DIR", str(Path.home() / ".cache" / "sel"))).expanduser()
        oasst_gz = cache_root / OASST2_FILENAME
        if oasst_gz.exists():
            try:
                reaction_probe = OASST2ContextualReactionProbe.fit_from_oasst2_gz(
                    oasst_gz, params, bpe, max_samples=640
                )
                if probe_cache is not None:
                    reaction_probe.save(probe_cache)
            except Exception:
                reaction_probe = None

    scorer = UserSentimentScorer(
        reaction_probe=reaction_probe,
        params=params,
        bpe=bpe,
        deadzone=cfg.sentiment_deadzone,
        enable_ema=cfg.enable_sentiment_ema,
        ema_alpha=cfg.sentiment_ema_alpha,
        max_ema_shift=cfg.sentiment_ema_max_shift,
    )
    return ContinualGRPOTrainer(
        spec=spec,
        params=params,
        bpe=bpe,
        X_val=X_val,
        Y_val=Y_val,
        anchor_stream=anchor_stream,
        opt_m=opt_m,
        opt_v=opt_v,
        cur_step=cur_step,
        cfg=cfg,
        sentiment_scorer=scorer,
        ckpt_dir=ckpt_dir,
        ckpt_extra=info,
        backend=backend,
        sel2metal_bin=sel2metal_bin,
        seed=seed,
    )

