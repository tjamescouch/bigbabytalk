"""Core Selection Calculus (`models/dream.sel`) referee, teacher-distribution
extractor, and Wake-phase episode / thread-outcome tracker for Dream-phase
continual learning (`docs/DREAM.md`).

Implements:
  1. Independent `float64`/`float32` NumPy reference evaluator for
     `models/dream.sel` (`next_token_probs_r2_08_numpy`, `soft_xent_from_logits`,
     `eval_dream_objective_numpy`) matching `sel2metal` (`cpu`, `metal-f32`,
     `metal-df64`) to `< 1e-11` in double precision.
  2. Validated `DreamBatch` container for `(Xtr, Ytr, Ptr, RefNLL, DMask, SftMask)`.
  3. Exact conditional reply NLL & teacher-to-student KL evaluator
     (`score_conditional_reply_numpy`) used by Step 0 and Gate `G2`.
  4. On-disk JSONL episode log (`DreamEpisodeLog`) and `ThreadOutcomeTracker`
     classifying threads into `bounced` / `accepted` / `unlabelled` while
     distinguishing genuine failure re-asks from additive follow-up refinements.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

import numpy as np

from .bpe import BPETokenizer
from .chat import forward_r2_08_numpy
from .grpo import schulman_kl_from_nll
from .sentiment import ConversationalDynamicsReport, analyze_conversational_dynamics

_REFINEMENT_PREFIX_RE = re.compile(
    r"^\s*(?:nice|great|thanks|thank you|cool|good|okay|ok)?[\s,!.]*"
    r"(?:now\s+(?:make|turn|rewrite|translate|put|give|try|can you)|"
    r"also\s+(?:add|include|tell|explain)|"
    r"next\s*,?\s*(?:can|could|tell|explain))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DreamConfig:
    """Hyperparameters for `models/dream.sel`."""

    beta: float = 0.04
    alpha_sft: float = 0.50
    log_ratio_clip: float = 10.0
    deadzone: float = 0.15

    def __post_init__(self) -> None:
        if self.beta < 0.0:
            raise ValueError(f"Dream beta must be >= 0, got {self.beta}")
        if self.alpha_sft < 0.0:
            raise ValueError(f"Dream alpha_sft must be >= 0, got {self.alpha_sft}")
        if self.log_ratio_clip <= 0.0:
            raise ValueError(f"Dream log_ratio_clip must be > 0, got {self.log_ratio_clip}")
        if self.deadzone < 0.0:
            raise ValueError(f"Dream deadzone must be >= 0, got {self.deadzone}")


@dataclass(frozen=True)
class DreamBatch:
    """Windowed `[N, L]` batch (with `[N, L, V]` teacher `Ptr`) consumed by `models/dream.sel`."""

    Xtr: np.ndarray
    Ytr: np.ndarray
    Ptr: np.ndarray
    RefNLL: np.ndarray
    DMask: np.ndarray
    SftMask: np.ndarray

    def validate(
        self,
        expected_L: int | None = None,
        vocab_size: int | None = None,
        simplex_atol: float = 1e-4,
    ) -> "DreamBatch":
        x = np.asarray(self.Xtr, dtype=np.int32)
        y = np.asarray(self.Ytr, dtype=np.int32)
        if x.ndim != 2 or y.shape != x.shape:
            raise ValueError(f"Expected 2D matching Xtr/Ytr shapes, got {x.shape} vs {y.shape}")
        n, l = x.shape
        if n < 1 or l < 1:
            raise ValueError(f"DreamBatch must be non-empty, got shape {x.shape}")
        if expected_L is not None and l != int(expected_L):
            raise ValueError(f"DreamBatch length L={l} != expected L={expected_L}")

        p = np.asarray(self.Ptr, dtype=np.float64)
        if p.ndim != 3 or p.shape[:2] != (n, l):
            raise ValueError(f"Ptr shape {p.shape} incompatible with Xtr shape {x.shape}")
        v = int(p.shape[2])
        if vocab_size is not None and v != int(vocab_size):
            raise ValueError(f"Ptr vocab dimension V={v} != expected vocab_size={vocab_size}")
        if int(x.min()) < 0 or int(x.max()) >= v or int(y.min()) < 0 or int(y.max()) >= v:
            raise ValueError(f"Token IDs out of range [0, {v})")
        if not np.all(np.isfinite(p)) or float(p.min()) < -1e-7:
            raise ValueError("Ptr must contain finite non-negative probabilities")

        dmask = np.asarray(self.DMask, dtype=np.float64)
        if dmask.shape != (n, l):
            raise ValueError(f"DMask shape {dmask.shape} != Xtr shape {x.shape}")
        active = dmask > 0.0
        if np.any(active):
            row_sums = np.sum(p[active], axis=-1)
            if not np.allclose(row_sums, 1.0, atol=simplex_atol, rtol=simplex_atol):
                raise ValueError(
                    f"Active Ptr rows must sum to 1 within {simplex_atol} (got min={row_sums.min():.6f}, max={row_sums.max():.6f})"
                )

        for name, arr in (
            ("RefNLL", self.RefNLL),
            ("DMask", self.DMask),
            ("SftMask", self.SftMask),
        ):
            a = np.asarray(arr, dtype=np.float64)
            if a.shape != x.shape:
                raise ValueError(f"{name} shape {a.shape} != Xtr shape {x.shape}")
            if not np.all(np.isfinite(a)):
                raise ValueError(f"{name} contains non-finite values")
        return self


def next_token_probs_r2_08_numpy(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    *,
    dtype=np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(probs, log_probs)` of shape `[B, L, V]` (or `[L, V]` if 1D input)
    for an `r2_08` checkpoint."""
    X_i = np.asarray(X, dtype=np.int64)
    squeeze = X_i.ndim == 1
    if squeeze:
        X_i = X_i[None, :]
    logits = forward_r2_08_numpy(params, X_i, dtype=dtype)
    mx = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - mx
    lse = mx + np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = logits - lse
    probs = np.exp(log_probs)
    if squeeze:
        return probs[0], log_probs[0]
    return probs, log_probs


def soft_xent_from_logits(logits: np.ndarray, Ptr: np.ndarray) -> np.ndarray:
    """Exact `soft_xent(logits, p) = lse[c] logits[c] - p . logits` matching
    `models/dream.sel` and `models/taught.sel`."""
    z = np.asarray(logits, dtype=np.float64)
    p = np.asarray(Ptr, dtype=np.float64)
    mx = np.max(z, axis=-1)
    lse = mx + np.log(np.sum(np.exp(z - mx[..., None]), axis=-1))
    return lse - np.sum(p * z, axis=-1)


def eval_dream_objective_numpy(
    params: dict[str, np.ndarray],
    batch: DreamBatch,
    cfg: DreamConfig = DreamConfig(),
    *,
    dtype=np.float64,
) -> dict[str, float]:
    """Independent `float64` NumPy evaluator for `dream_obj` in `models/dream.sel`."""
    batch.validate()
    X = np.asarray(batch.Xtr, dtype=np.int64)
    Y = np.asarray(batch.Ytr, dtype=np.int64)
    Ptr = np.asarray(batch.Ptr, dtype=np.float64)
    RefNLL = np.asarray(batch.RefNLL, dtype=np.float64)
    DMask = np.asarray(batch.DMask, dtype=np.float64)
    SftMask = np.asarray(batch.SftMask, dtype=np.float64)

    logits = forward_r2_08_numpy(params, X, dtype=dtype)
    logits64 = np.asarray(logits, dtype=np.float64)
    mx = np.max(logits64, axis=-1)
    lse = mx + np.log(np.sum(np.exp(logits64 - mx[..., None]), axis=-1))
    picked = np.take_along_axis(logits64, Y[:, :, None], axis=-1)[..., 0]
    nll = lse - picked

    sxent = lse - np.sum(Ptr * logits64, axis=-1)
    kl_t = schulman_kl_from_nll(nll, RefNLL, log_clip=cfg.log_ratio_clip)

    tok_term = (
        DMask * (sxent + float(cfg.beta) * kl_t)
        + float(cfg.alpha_sft) * SftMask * nll
    )
    # `E[...] +[i] (...) / L` in `dream.sel` averages over rows and divides by L
    dream_obj = float(np.mean(np.sum(tok_term, axis=-1) / float(X.shape[1])))
    d_denom = max(1.0, float(np.sum(DMask)))
    sft_denom = max(1.0, float(np.sum(SftMask)))
    return {
        "dream_obj": dream_obj,
        "mean_soft_xent": float(np.sum(DMask * sxent) / d_denom),
        "mean_kl_tok": float(np.sum(DMask * kl_t) / d_denom),
        "mean_sft_nll": float(np.sum(SftMask * nll) / sft_denom),
    }


@dataclass(frozen=True)
class ConditionalReplyScore:
    """Exact conditional cross-entropy and next-token log-probabilities of a
    reply `reply_text` scored after `prefix_text` (`User: ...\nBaby:`)."""

    fits_window: bool
    total_tokens: int
    reply_tokens: int
    reply_chars: int
    total_nats: float
    nats_per_char: float
    reply_log_probs: np.ndarray  # shape `[T_reply, V]` in float64


def score_conditional_reply_numpy(
    params: dict[str, np.ndarray],
    bpe: BPETokenizer,
    prefix_text: str,
    reply_text: str,
    *,
    context_limit: int = 256,
) -> ConditionalReplyScore:
    """Score `reply_text` conditioned on `prefix_text` (e.g. `'User: ...\\nBaby:'`).

    Matches `run_chat_repl` tokenization exactly: `prefix_text` ends on `'Baby:'`
    (no trailing space) and `reply_text` is prefixed with a single leading space
    so GPT-2 byte-level BPE merges `' ' + first_word` into one token identically
    to SFT training.
    """
    clean_prefix = prefix_text.rstrip(" ")
    clean_reply = reply_text.strip()
    formatted_reply = (" " + clean_reply) if clean_reply else " "

    full_ids = bpe.encode(clean_prefix + formatted_reply)
    prefix_ids = bpe.encode(clean_prefix)
    # Guard against rare BPE boundary merge across `'Baby:'` + `' '`: colon never merges
    # with space in standard GPT-2/byte BPE, but slice strictly from prefix token count.
    p_len = len(prefix_ids)
    total_len = len(full_ids)
    r_len = total_len - p_len
    if p_len < 1 or r_len < 1:
        raise ValueError(f"Empty prefix ({p_len}) or reply ({r_len}) token span")

    # An autoregressive pass predicting `r_len` targets from `p_len` prefix tokens
    # needs `p_len + r_len - 1` input positions (`X = full_ids[:-1]`, `Y = full_ids[1:]`).
    seq_needed = total_len - 1
    if seq_needed > int(context_limit):
        return ConditionalReplyScore(
            fits_window=False,
            total_tokens=total_len,
            reply_tokens=r_len,
            reply_chars=max(1, len(clean_reply)),
            total_nats=float("nan"),
            nats_per_char=float("nan"),
            reply_log_probs=np.empty((0, bpe.vocab_size), dtype=np.float64),
        )

    X = np.asarray(full_ids[:-1], dtype=np.int64)
    Y = np.asarray(full_ids[1:], dtype=np.int64)
    _, log_probs = next_token_probs_r2_08_numpy(params, X, dtype=np.float64)

    # Position `p_len - 1` in `X` is the final prefix token (`':'`), predicting the
    # first reply token `full_ids[p_len]`. Thus reply predictions occupy `[p_len - 1 : total_len - 1]`.
    rep_logp = log_probs[p_len - 1 : total_len - 1]
    rep_targets = Y[p_len - 1 : total_len - 1]
    tok_nlls = -rep_logp[np.arange(r_len), rep_targets]
    total_nats = float(np.sum(tok_nlls))
    # Character denominator uses exact decoded character length of the scored reply span
    scored_chars = max(1, len(clean_reply))
    return ConditionalReplyScore(
        fits_window=True,
        total_tokens=total_len,
        reply_tokens=r_len,
        reply_chars=scored_chars,
        total_nats=total_nats,
        nats_per_char=total_nats / float(scored_chars),
        reply_log_probs=rep_logp,
    )


def teacher_student_kl_per_char(
    teacher_score: ConditionalReplyScore,
    student_score: ConditionalReplyScore,
) -> float:
    """Compute exact per-character forward KL `sum_t KL(p_teacher_t || p_student_t) / chars`
    across aligned reply tokens (`teacher_score.reply_tokens == student_score.reply_tokens`)."""
    if not (teacher_score.fits_window and student_score.fits_window):
        return float("nan")
    if teacher_score.reply_log_probs.shape != student_score.reply_log_probs.shape:
        raise ValueError(
            f"Mismatched reply token shapes: {teacher_score.reply_log_probs.shape} vs {student_score.reply_log_probs.shape}"
        )
    p_t = np.exp(teacher_score.reply_log_probs)
    kl_tokens = np.sum(p_t * (teacher_score.reply_log_probs - student_score.reply_log_probs), axis=-1)
    return float(np.sum(kl_tokens) / float(max(1, teacher_score.reply_chars)))


# ------------------------------------------------------------------ Wake Episode Log & Thread Tracker

@dataclass(frozen=True)
class DreamTurnRecord:
    """Single logged conversational exchange in Wake mode."""

    session_id: str
    thread_id: int
    turn_index: int
    user_text: str
    baby_reply: str
    next_user_text: str | None
    reaction_score: float | None
    reask_similarity: float
    critique_score: float
    explicit_tag: str | None  # None | "/good" | "/bad" | "/redo"
    reply_status: str         # "pending" | "bounced" | "accepted" | "unlabelled"


@dataclass(frozen=True)
class DreamThreadSummary:
    """Aggregated outcome for one request thread."""

    session_id: str
    thread_id: int
    original_request: str
    bounced_reply: str | None
    correction_text: str | None
    accepted_reply: str | None
    outcome: str              # "accepted" | "bounced" | "unlabelled"
    has_correction: bool
    closing_evidence: str     # "explicit_good" | "positive_reaction" | "refinement_build_on" | "none"


class DreamEpisodeLog:
    """Local gitignored JSONL storage for Wake-phase turn records."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, record: DreamTurnRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def read_all(self) -> list[DreamTurnRecord]:
        if not self.path.exists():
            return []
        out: list[DreamTurnRecord] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            out.append(DreamTurnRecord(**json.loads(s)))
        return out


class ThreadOutcomeTracker:
    """Classify multi-turn Wake transcripts into `bounced`, `accepted`, and
    `unlabelled` threads for Dream-phase context distillation.

    Key distinction (`docs/DREAM.md` Risks #5):
      - `"Now make it shorter"` / `"Also add an example"` after a clean turn is
        an additive **refinement** (closes the prior turn as `accepted` via
        `refinement_build_on` and starts a new request), NOT a bounce.
      - Explicit `/redo`, `/bad`, second-person critique, or high-overlap
        re-asking marks the prior reply `bounced` and keeps the same `thread_id`
        open so the next accepted reply forms a `(request, bounced, correction, accepted)`
        distillation quad.
    """

    def __init__(
        self,
        session_id: str = "local",
        *,
        deadzone: float = 0.15,
        reask_threshold: float = 0.48,
        critique_threshold: float = 0.35,
    ) -> None:
        self.session_id = str(session_id)
        self.deadzone = float(deadzone)
        self.reask_threshold = float(reask_threshold)
        self.critique_threshold = float(critique_threshold)
        self._turns: list[DreamTurnRecord] = []
        self._next_thread_id: int = 1
        self._open_idx: int | None = None

    @property
    def turns(self) -> list[DreamTurnRecord]:
        return list(self._turns)

    def record_exchange(self, user_text: str, baby_reply: str) -> int:
        """Log a `(user_text, baby_reply)` turn and evaluate how `user_text`
        resolves any preceding open turn."""
        u_clean = user_text.strip()
        b_clean = baby_reply.strip()

        continuing_thread_id: int | None = None
        if self._open_idx is not None:
            prev = self._turns[self._open_idx]
            dyn = analyze_conversational_dynamics(
                u_clean,
                u_prev=prev.user_text,
                baby_reply=prev.baby_reply,
            )
            status, evidence, same_thread = self._classify_followup(u_clean, dyn)
            crit_mag = max(0.0, -float(dyn.directed_valence))
            self._turns[self._open_idx] = DreamTurnRecord(
                session_id=prev.session_id,
                thread_id=prev.thread_id,
                turn_index=prev.turn_index,
                user_text=prev.user_text,
                baby_reply=prev.baby_reply,
                next_user_text=u_clean,
                reaction_score=float(dyn.combined_score),
                reask_similarity=float(dyn.reask_similarity),
                critique_score=crit_mag,
                explicit_tag=prev.explicit_tag,
                reply_status=status,
            )
            if same_thread:
                continuing_thread_id = prev.thread_id

        tid = continuing_thread_id if continuing_thread_id is not None else self._alloc_thread_id()
        idx = len(self._turns)
        self._turns.append(
            DreamTurnRecord(
                session_id=self.session_id,
                thread_id=tid,
                turn_index=idx,
                user_text=u_clean,
                baby_reply=b_clean,
                next_user_text=None,
                reaction_score=None,
                reask_similarity=0.0,
                critique_score=0.0,
                explicit_tag=None,
                reply_status="pending",
            )
        )
        self._open_idx = idx
        return tid

    def apply_command(self, command: str, note: str = "") -> None:
        """Apply explicit `/good`, `/bad`, or `/redo` to the latest turn."""
        if self._open_idx is None:
            return
        cmd = command.strip().lower()
        if cmd not in ("/good", "/bad", "/redo"):
            raise ValueError(f"Unsupported thread command: {command!r}")
        prev = self._turns[self._open_idx]
        is_good = cmd == "/good"
        self._turns[self._open_idx] = DreamTurnRecord(
            session_id=prev.session_id,
            thread_id=prev.thread_id,
            turn_index=prev.turn_index,
            user_text=prev.user_text,
            baby_reply=prev.baby_reply,
            next_user_text=note.strip() or prev.next_user_text,
            reaction_score=(0.90 if is_good else -0.90),
            reask_similarity=prev.reask_similarity,
            critique_score=prev.critique_score,
            explicit_tag=cmd,
            reply_status=("accepted" if is_good else "bounced"),
        )
        # If bounced via /redo or /bad, leave _open_idx pointing at this thread's id
        # for the user's next turn; if /good, close the open turn cleanly.
        if is_good:
            self._open_idx = None

    def close_session(self) -> list[DreamThreadSummary]:
        """Mark any trailing silent turn without explicit feedback as `unlabelled`
        and return thread summaries."""
        if self._open_idx is not None:
            prev = self._turns[self._open_idx]
            if prev.reply_status == "pending":
                self._turns[self._open_idx] = DreamTurnRecord(
                    session_id=prev.session_id,
                    thread_id=prev.thread_id,
                    turn_index=prev.turn_index,
                    user_text=prev.user_text,
                    baby_reply=prev.baby_reply,
                    next_user_text=None,
                    reaction_score=None,
                    reask_similarity=0.0,
                    critique_score=0.0,
                    explicit_tag=prev.explicit_tag,
                    reply_status="unlabelled",
                )
            self._open_idx = None
        return self.summarize_threads()

    def summarize_threads(self) -> list[DreamThreadSummary]:
        by_tid: dict[int, list[DreamTurnRecord]] = {}
        for rec in self._turns:
            by_tid.setdefault(rec.thread_id, []).append(rec)

        summaries: list[DreamThreadSummary] = []
        for tid in sorted(by_tid):
            grp = by_tid[tid]
            orig_req = grp[0].user_text
            bounced_turns = [t for t in grp if t.reply_status == "bounced"]
            accepted_turns = [t for t in grp if t.reply_status == "accepted"]

            if accepted_turns:
                acc = accepted_turns[-1]
                has_corr = len(bounced_turns) > 0 and bounced_turns[0].turn_index < acc.turn_index
                b_rep = bounced_turns[0].baby_reply if has_corr else None
                # The correction text is the user turn immediately following the bounced turn
                corr_txt = None
                if has_corr:
                    b_idx_in_grp = grp.index(bounced_turns[0])
                    if b_idx_in_grp + 1 < len(grp):
                        corr_txt = grp[b_idx_in_grp + 1].user_text
                    else:
                        corr_txt = bounced_turns[0].next_user_text
                if acc.explicit_tag == "/good":
                    ev = "explicit_good"
                elif acc.next_user_text and _REFINEMENT_PREFIX_RE.match(acc.next_user_text):
                    ev = "refinement_build_on"
                else:
                    ev = "positive_reaction"
                summaries.append(
                    DreamThreadSummary(
                        session_id=self.session_id,
                        thread_id=tid,
                        original_request=orig_req,
                        bounced_reply=b_rep,
                        correction_text=corr_txt,
                        accepted_reply=acc.baby_reply,
                        outcome="accepted",
                        has_correction=has_corr,
                        closing_evidence=ev,
                    )
                )
            elif bounced_turns:
                summaries.append(
                    DreamThreadSummary(
                        session_id=self.session_id,
                        thread_id=tid,
                        original_request=orig_req,
                        bounced_reply=bounced_turns[0].baby_reply,
                        correction_text=bounced_turns[0].next_user_text,
                        accepted_reply=None,
                        outcome="bounced",
                        has_correction=False,
                        closing_evidence="none",
                    )
                )
            else:
                summaries.append(
                    DreamThreadSummary(
                        session_id=self.session_id,
                        thread_id=tid,
                        original_request=orig_req,
                        bounced_reply=None,
                        correction_text=None,
                        accepted_reply=None,
                        outcome="unlabelled",
                        has_correction=False,
                        closing_evidence="none",
                    )
                )
        return summaries

    def _alloc_thread_id(self) -> int:
        tid = self._next_thread_id
        self._next_thread_id += 1
        return tid

    def _classify_followup(
        self,
        u_next: str,
        dyn: ConversationalDynamicsReport,
    ) -> tuple[str, str, bool]:
        # If prior turn was already marked bounced via `/redo` or `/bad`, keep thread open!
        if self._open_idx is not None and self._turns[self._open_idx].reply_status == "bounced":
            return "bounced", "explicit_bounce", True

        crit_mag = max(0.0, -float(dyn.directed_valence))
        # Additive refinement (`"Now make it shorter"`, `"Thanks! Now translate to French"`)
        # without negative critique closes the prior turn as accepted and starts a fresh thread.
        if _REFINEMENT_PREFIX_RE.match(u_next) and crit_mag < self.critique_threshold:
            return "accepted", "refinement_build_on", False

        # Re-ask or direct second-person critique -> bounced, next turn stays in SAME thread
        if (
            dyn.reask_similarity >= self.reask_threshold
            or crit_mag >= self.critique_threshold
            or dyn.combined_score <= -max(self.deadzone, 0.25)
        ):
            return "bounced", "reask_or_critique", True

        # Clear positive reaction outside deadzone -> accepted, next turn starts a new thread
        if dyn.combined_score >= self.deadzone:
            return "accepted", "positive_reaction", False

        # Neutral topic switch or deadzone response -> unlabelled, new thread
        return "unlabelled", "none", False
