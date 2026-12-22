"""License-clean (`Apache-2.0` / zero-LLM-distillation) contextual user sentiment,
conversational dynamics, and per-user adaptive EMA scorer for Continual GRPO.

Combines four strictly local, deterministic signals:
  1. Contextual Triad Reaction Model (`OASST2ContextualReactionProbe`, schema v2):
     Trained on 100%-human `OpenAssistant/oasst2` (`Apache-2.0`) multi-turn reaction
     triads `(u_t, a_t, u_{t+1}) -> human_satisfaction(a_t)` (using crowdworker
     `quality` / `helpfulness` / `fails_task` / `toxicity` + sibling `rank` on the
     assistant turn that elicited `u_{t+1}`), extracted in a single causal `r2_08`
     forward pass over `[User: u_t \\n Baby: a_t \\n User: u_{t+1}]` and empirically
     mean-centered so ordinary user questions center at `0.00` instead of drifting
     negative.
  2. Multi-Axis Conversational Dynamics (`analyze_conversational_dynamics`):
     - Target-aware valence distinguishing second-person feedback aimed at `Baby`
       (`"your answer makes no sense"`) from negative topic words inside user
       requests (`"write a story about a terrible monster"`),
     - Voluntary engagement & continuation momentum (`"tell me more"`, follow-up
       curiosity building on `Baby`'s reply),
     - Repair & re-ask friction (`sim(u_{t+1}, u_t)` repetition penalty when the
       user has to re-ask an unanswered question, plus meta-correction markers).
  3. Per-User Winsorized & Clamped EMA Baseline (`AdaptiveSentimentEMA`):
     Tracks each user's natural conversational tone offset within `[-max_shift,
     +max_shift]` (default `[-0.30, +0.30]`) so terse or question-heavy users
     center around `0.00` without washing out sustained praise or sustained
     frustration (preventing hedonic-treadmill collapse).
  4. Explicit interactive REPL overrides (`/good`, `/bad`, or abrupt `/reset`).
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import re

import numpy as np

from .bpe import BPETokenizer
from .chat import _rmsnorm_np


REACTION_PROBE_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class SentimentEstimate:
    """Calibrated user-turn sentiment estimate in `[-1.0, 1.0]`."""

    score: float
    confidence: float
    source: str
    components: dict[str, float]


@dataclass(frozen=True)
class ConversationalDynamicsReport:
    """Multi-axis contextual breakdown of `(u_prev, baby_reply, u_next)`."""

    directed_valence: float
    engagement: float
    reask_penalty: float
    combined_score: float
    confidence: float
    is_topic_request: bool
    reask_similarity: float


_WORD_RE = re.compile(r"[a-zA-Z']+|[!?]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "up",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_NEGATORS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "nothing",
        "neither",
        "hardly",
        "barely",
        "doesnt",
        "doesn't",
        "dont",
        "don't",
        "didnt",
        "didn't",
        "isnt",
        "isn't",
        "wasnt",
        "wasn't",
        "cant",
        "can't",
        "cannot",
        "wont",
        "won't",
        "without",
    }
)

_POSITIVE_LEXICON: dict[str, float] = {
    "thanks": 0.65,
    "thank": 0.65,
    "great": 0.70,
    "awesome": 0.85,
    "amazing": 0.85,
    "excellent": 0.85,
    "perfect": 0.85,
    "helpful": 0.75,
    "clear": 0.55,
    "clever": 0.65,
    "cool": 0.55,
    "nice": 0.55,
    "good": 0.55,
    "love": 0.80,
    "loved": 0.75,
    "like": 0.35,
    "smart": 0.65,
    "correct": 0.65,
    "right": 0.35,
    "exactly": 0.70,
    "brilliant": 0.85,
    "interesting": 0.55,
    "fascinating": 0.70,
    "sweet": 0.50,
    "wonderful": 0.80,
    "haha": 0.55,
    "lol": 0.45,
    "yay": 0.70,
    "neat": 0.55,
}

_NEGATIVE_LEXICON: dict[str, float] = {
    "wrong": -0.75,
    "incorrect": -0.75,
    "false": -0.60,
    "bad": -0.70,
    "terrible": -0.90,
    "awful": -0.90,
    "horrible": -0.90,
    "useless": -0.85,
    "nonsense": -0.90,
    "gibberish": -0.95,
    "garbage": -0.95,
    "trash": -0.90,
    "broken": -0.80,
    "stop": -0.70,
    "quit": -0.55,
    "repeat": -0.55,
    "repeating": -0.80,
    "repetitive": -0.80,
    "confused": -0.55,
    "confusing": -0.70,
    "unclear": -0.60,
    "stupid": -0.85,
    "dumb": -0.80,
    "annoying": -0.80,
    "boring": -0.60,
    "weird": -0.45,
    "hallucinating": -0.85,
    "hallucination": -0.85,
    "wtf": -0.85,
    "ugh": -0.70,
    "nope": -0.55,
}

# Words that are almost unambiguously meta-dialogue feedback rather than story/topic nouns
_ALWAYS_META_NEGATIVE: frozenset[str] = frozenset(
    {
        "gibberish",
        "hallucinating",
        "hallucination",
        "repetitive",
        "repeating",
        "wtf",
        "ugh",
        "nope",
    }
)

_SECOND_PERSON_TARGETS: frozenset[str] = frozenset(
    {
        "you",
        "your",
        "you're",
        "youre",
        "answer",
        "reply",
        "response",
        "explanation",
        "output",
        "bot",
        "baby",
        "assistant",
        "model",
    }
)

_TOPIC_REQUEST_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:tell|write|give|make|create|compose|invent|imagine|suppose|describe|"
    r"explain|what\s+is|what\s+are|why\s+do|why\s+does|why\s+is|how\s+do|how\s+does|how\s+to|can\s+you\s+(?:tell|write|explain|describe))\b",
    re.IGNORECASE,
)

_TOPIC_ABOUT_RE = re.compile(r"\b(?:story|poem|joke|song|example|article|question)\s+about\b", re.IGNORECASE)

_POSITIVE_PHRASES: tuple[tuple[str, float], ...] = (
    ("thank you", 0.75),
    ("makes sense", 0.75),
    ("made sense", 0.75),
    ("well done", 0.85),
    ("good job", 0.85),
    ("spot on", 0.85),
    ("that helps", 0.75),
    ("very helpful", 0.85),
    ("love that", 0.80),
    ("great answer", 0.85),
)

_ENGAGEMENT_PHRASES: tuple[tuple[str, float], ...] = (
    ("tell me more", 0.55),
    ("tell me another", 0.60),
    ("another one", 0.55),
    ("keep going", 0.55),
    ("go on", 0.50),
    ("what happened next", 0.55),
    ("and then what", 0.50),
    ("what else", 0.40),
    ("for example", 0.35),
)

_NEGATIVE_PHRASES: tuple[tuple[str, float], ...] = (
    ("makes no sense", -0.90),
    ("make no sense", -0.90),
    ("zero sense", -0.90),
    ("does not make sense", -0.90),
    ("doesn't make sense", -0.90),
    ("not what i asked", -0.85),
    ("didn't answer", -0.80),
    ("did not answer", -0.80),
    ("stop repeating", -0.95),
    ("random words", -0.85),
    ("off topic", -0.75),
    ("never mind", -0.55),
)

_REPAIR_PHRASES: tuple[tuple[str, float], ...] = (
    ("i asked", -0.70),
    ("i meant", -0.55),
    ("no, i said", -0.75),
    ("answer my question", -0.80),
    ("answer the question", -0.80),
    ("read my question", -0.85),
    ("try again", -0.65),
    ("you ignored", -0.75),
)

_DISENGAGED_TERSE: frozenset[str] = frozenset({"k", "kk", "meh", "whatever", "nvm", "ugh"})


def apply_sentiment_deadzone(score: float, deadzone: float = 0.15) -> float:
    """Zero out weak/neutral sentiment (`|score| < deadzone`) while preserving sign & full range."""
    s = float(np.clip(score, -1.0, 1.0))
    dz = max(0.0, min(0.95, float(deadzone)))
    if abs(s) < dz:
        return 0.0
    return s


def _extract_words(text: str) -> list[str]:
    raw_tokens = [tok.lower() for tok in _WORD_RE.findall((text or "").lower())]
    return [t for t in raw_tokens if t[0].isalpha() or t[0] == "'"]


def _content_word_set(words: list[str]) -> set[str]:
    content = {w for w in words if len(w) >= 3 and w not in _STOPWORDS}
    if content:
        return content
    return {w for w in words if len(w) >= 2}


def _utterance_similarity(text_a: str, text_b: str) -> float:
    """Content-word + character-3gram F1 similarity in `[0, 1]` for re-ask detection."""
    a_clean = re.sub(r"\s+", " ", (text_a or "").strip().lower())
    b_clean = re.sub(r"\s+", " ", (text_b or "").strip().lower())
    if len(a_clean) < 4 or len(b_clean) < 4:
        return 0.0
    if a_clean == b_clean:
        return 1.0

    wa = _content_word_set(_extract_words(a_clean))
    wb = _content_word_set(_extract_words(b_clean))
    word_f1 = (2.0 * len(wa & wb) / max(1, len(wa) + len(wb))) if (wa and wb) else 0.0

    def _trigrams(s: str) -> set[str]:
        return {s[i : i + 3] for i in range(max(0, len(s) - 2))}

    ga = _trigrams(a_clean)
    gb = _trigrams(b_clean)
    gram_f1 = (2.0 * len(ga & gb) / max(1, len(ga) + len(gb))) if (ga and gb) else 0.0
    return float(np.clip(0.60 * word_f1 + 0.40 * gram_f1, 0.0, 1.0))


def analyze_conversational_dynamics(
    user_text: str,
    *,
    u_prev: str = "",
    baby_reply: str = "",
) -> ConversationalDynamicsReport:
    """Analyze `(u_prev, baby_reply, user_text)` across target-aware valence,
    voluntary engagement momentum, and repair/re-ask friction.
    """
    cleaned = (user_text or "").strip().lower()
    if not cleaned:
        return ConversationalDynamicsReport(
            directed_valence=0.0,
            engagement=0.0,
            reask_penalty=0.0,
            combined_score=0.0,
            confidence=0.0,
            is_topic_request=False,
            reask_similarity=0.0,
        )

    words = _extract_words(cleaned)
    is_topic_req = bool(_TOPIC_REQUEST_PREFIX_RE.search(cleaned) or _TOPIC_ABOUT_RE.search(cleaned))
    # Check whether second-person critique targets Baby (`"your answer..."`, `"you are wrong"`, `"that's terrible"`)
    has_direct_critique_target = any(w in _SECOND_PERSON_TARGETS for w in words) or bool(
        re.search(r"\b(?:that's|thats|that\s+is|this\s+is|it's|its)\s+(?:not\s+)?(?:wrong|bad|terrible|horrible|awful|nonsense|garbage|useless|broken|confusing|stupid)\b", cleaned)
    )
    # Only dampen negative topic adjectives when the user is making a request/story prompt without critiquing Baby
    neg_topic_scale = 0.12 if (is_topic_req and not has_direct_critique_target) else 1.0

    phrase_sum = 0.0
    phrase_hits = 0
    neg_matched_spans: list[str] = []
    for phr, val in _NEGATIVE_PHRASES:
        if phr in cleaned:
            phrase_sum += val
            phrase_hits += 1
            neg_matched_spans.append(phr)

    for phr, val in _POSITIVE_PHRASES:
        if phr in cleaned:
            idx = cleaned.find(phr)
            prefix_words = cleaned[max(0, idx - 24) : idx].split()
            if any(w in _NEGATORS for w in prefix_words[-3:]):
                phrase_sum -= 0.85 * val
            elif not any(phr in nm for nm in neg_matched_spans):
                phrase_sum += val
            phrase_hits += 1

    tok_sum = 0.0
    tok_hits = 0
    negate_window = 0
    for idx_w, w in enumerate(words):
        if w in _NEGATORS:
            negate_window = 3
            continue
        val = 0.0
        if w in _POSITIVE_LEXICON:
            val = _POSITIVE_LEXICON[w]
        elif w in _NEGATIVE_LEXICON:
            raw_neg = _NEGATIVE_LEXICON[w]
            if w in _ALWAYS_META_NEGATIVE:
                val = raw_neg
            else:
                # Check local 3-word neighborhood for direct critique target ("your terrible...", "you're wrong")
                near = words[max(0, idx_w - 3) : min(len(words), idx_w + 2)]
                local_targeted = any(nw in _SECOND_PERSON_TARGETS for nw in near) or (
                    idx_w > 0 and words[idx_w - 1] in ("that's", "thats", "is", "was") and not is_topic_req
                )
                val = raw_neg if local_targeted else (raw_neg * neg_topic_scale)

        if abs(val) >= 0.15:
            if negate_window > 0:
                val = -0.75 * val if val > 0.0 else -0.35 * val
                negate_window = 0
            tok_sum += val
            tok_hits += 1
        elif negate_window > 0:
            negate_window -= 1

    valence_hits = phrase_hits + tok_hits
    if valence_hits > 0:
        raw_v = phrase_sum + 0.85 * tok_sum
        directed_valence = math.tanh(raw_v / max(1.0, 0.65 * math.sqrt(float(valence_hits))))
    else:
        directed_valence = 0.0

    # 2. Repair & Re-Ask Friction (`u_next` repeats `u_prev` or issues explicit repair commands)
    reask_sim = _utterance_similarity(u_prev, cleaned) if u_prev else 0.0
    reask_pen = 0.0
    repair_hits = 0
    if len(_extract_words(u_prev)) >= 3 and reask_sim >= 0.68:
        reask_pen -= 0.85 * min(1.0, (reask_sim - 0.60) / 0.35)
        repair_hits += 1
    for r_phr, r_val in _REPAIR_PHRASES:
        if r_phr in cleaned:
            reask_pen = min(reask_pen, r_val)
            repair_hits += 1

    # 3. Engagement & Conversational Momentum
    engagement = 0.0
    eng_hits = 0
    for e_phr, e_val in _ENGAGEMENT_PHRASES:
        if e_phr in cleaned:
            engagement = max(engagement, e_val)
            eng_hits += 1

    if cleaned in _DISENGAGED_TERSE and len(baby_reply) >= 40:
        engagement = min(engagement, -0.35)
        eng_hits += 1
    elif engagement == 0.0 and reask_pen == 0.0 and directed_valence >= -0.05:
        # Check if user built on Baby's reply with a substantive follow-up
        if baby_reply:
            u_c = _content_word_set(words)
            b_c = _content_word_set(_extract_words(baby_reply))
            shared_with_baby = len(u_c & b_c)
            novel_u = len(u_c - _content_word_set(_extract_words(u_prev)))
            if shared_with_baby >= 1 and novel_u >= 1 and len(words) >= 4:
                engagement += min(0.24, 0.10 + 0.05 * float(min(shared_with_baby, 3)))
                eng_hits += 1
            elif "?" in cleaned and len(words) >= 4:
                engagement += 0.08
        elif "?" in cleaned and len(words) >= 5:
            engagement += 0.08

    total_signals = valence_hits + repair_hits + eng_hits
    raw_combined = directed_valence + reask_pen + 0.75 * engagement
    combined = float(np.clip(raw_combined, -1.0, 1.0))
    conf = (
        min(0.95, 0.35 + 0.18 * float(total_signals))
        if total_signals > 0
        else (0.25 if "?" in cleaned else 0.15)
    )
    return ConversationalDynamicsReport(
        directed_valence=float(np.clip(directed_valence, -1.0, 1.0)),
        engagement=float(np.clip(engagement, -1.0, 1.0)),
        reask_penalty=float(np.clip(reask_pen, -1.0, 0.0)),
        combined_score=combined,
        confidence=float(conf),
        is_topic_request=is_topic_req,
        reask_similarity=reask_sim,
    )


def score_conversational_sentiment_lexicon(
    text: str,
    *,
    u_prev: str = "",
    baby_reply: str = "",
) -> tuple[float, float]:
    """Return `(score, confidence)` in `[-1, 1] x [0, 1]` via `analyze_conversational_dynamics`."""
    rep = analyze_conversational_dynamics(text, u_prev=u_prev, baby_reply=baby_reply)
    return rep.combined_score, rep.confidence


def _forward_r2_08_final_norm_numpy(
    params: dict[str, np.ndarray],
    token_ids: np.ndarray,
    *,
    dtype=np.float32,
) -> np.ndarray:
    """Return final-layer post-`RMSNorm` hidden sequence `[T, DM]` in `float64`."""
    ids = np.asarray(token_ids, dtype=np.int64).ravel()
    dm = int(params["embed0.Em"].shape[1])
    if ids.size == 0:
        return np.zeros((0, dm), dtype=np.float64)

    nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    Em = np.asarray(params["embed0.Em"], dtype=dtype)
    h = Em[ids]
    T, DM = h.shape
    future = np.triu(np.ones((T, T), dtype=bool), 1)[None, :, :]
    pos_idx = np.arange(T, dtype=dtype)
    dist = np.maximum(pos_idx[:, None] - pos_idx[None, :], dtype(0.0))

    for b in range(nl):
        Wq = np.asarray(params[f"attn{b}.Wq"], dtype=dtype)
        Wk = np.asarray(params[f"attn{b}.Wk"], dtype=dtype)
        Wv = np.asarray(params[f"attn{b}.Wv"], dtype=dtype)
        Wo = np.asarray(params[f"attn{b}.Wo"], dtype=dtype)
        nh, dk, _ = Wq.shape
        inv_sqrt_dk = dtype(1.0 / math.sqrt(float(dk)))
        slopes = (2.0 ** (-8.0 * (np.arange(nh, dtype=np.float64) + 1.0) / float(nh))).astype(dtype)

        n1 = _rmsnorm_np(h)
        q = (n1 @ Wq.reshape(nh * dk, DM).T).reshape(T, nh, dk).transpose(1, 0, 2)
        k = (n1 @ Wk.reshape(nh * dk, DM).T).reshape(T, nh, dk).transpose(1, 0, 2)
        v = (n1 @ Wv.reshape(nh * dk, DM).T).reshape(T, nh, dk).transpose(1, 0, 2)
        dots = (q @ k.transpose(0, 2, 1)) * inv_sqrt_dk
        scores = dots - slopes[:, None, None] * dist[None, :, :] - dtype(1e9) * future
        mx = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - mx)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        att = (probs @ v).transpose(1, 0, 2).reshape(T, nh * dk)
        wo_2d = Wo.transpose(1, 0, 2).reshape(DM, nh * dk)
        h = h + att @ wo_2d.T

        n2 = _rmsnorm_np(h)
        Wg = np.asarray(params[f"ffn{b}.Wg"], dtype=dtype)
        bg = np.asarray(params[f"ffn{b}.bg"], dtype=dtype)
        Wu = np.asarray(params[f"ffn{b}.Wu"], dtype=dtype)
        bu = np.asarray(params[f"ffn{b}.bu"], dtype=dtype)
        W2 = np.asarray(params[f"ffn{b}.W2"], dtype=dtype)
        b2 = np.asarray(params[f"ffn{b}.b2"], dtype=dtype)
        ug = n2 @ Wg.T + bg
        uu = n2 @ Wu.T + bu
        act = (ug / (dtype(1.0) + np.exp(-np.clip(ug, -40.0, 40.0)))) * uu
        h = h + act @ W2.T + b2

    return _rmsnorm_np(h).astype(np.float64)


def _pool_span(nf: np.ndarray, start: int, end: int, dm: int) -> np.ndarray:
    if end <= start or nf.shape[0] == 0:
        return np.zeros((dm,), dtype=np.float64)
    sub = nf[start:end]
    pooled = 0.5 * np.mean(sub, axis=0) + 0.5 * sub[-1]
    nrm = float(np.linalg.norm(pooled))
    return pooled / max(1e-8, nrm)


def extract_r2_08_pooled_features_numpy(
    params: dict[str, np.ndarray],
    token_ids: np.ndarray | list[int],
    *,
    max_tokens: int = 128,
    dtype=np.float32,
) -> np.ndarray:
    """Compute final-layer L2-normalized pooled `RMSNorm` state `[DM]` for `r2_08`."""
    ids = np.asarray(token_ids, dtype=np.int64).ravel()
    dm = int(params["embed0.Em"].shape[1])
    if ids.size == 0:
        return np.zeros((dm,), dtype=np.float64)
    if ids.size > int(max_tokens):
        ids = ids[-int(max_tokens) :]
    nf = _forward_r2_08_final_norm_numpy(params, ids, dtype=dtype)
    return _pool_span(nf, 0, int(nf.shape[0]), dm)


def extract_r2_08_triad_features_numpy(
    params: dict[str, np.ndarray],
    bpe: BPETokenizer,
    u_prev: str,
    baby_reply: str,
    u_next: str,
    *,
    max_tokens_per_turn: int = 64,
    dtype=np.float32,
) -> np.ndarray:
    """Extract contextual `[3 * DM + 3]` user-reaction vector from ONE causal `r2_08`
    pass over `[User: u_prev \\nBaby: baby_reply \\nUser: u_next]`.

    Intentionally excludes standalone `h_baby` so the linear probe must read the
    user's actual reaction `u_next` (in causal attention context of `u_prev` and
    `baby_reply`) rather than shortcutting on `Baby`'s own text style:
      - `h_next`: User reaction representation attending causally to `u_prev` & `baby_reply` (`[DM]`),
      - `h_next - h_prev`: Contextual user hidden-state shift across Baby's reply (`[DM]`),
      - `h_baby * h_next`: Hadamard cross-turn alignment (`[DM]`),
      - 3 scalar interaction features: `(cos(h_baby, h_next), cos(h_prev, h_next), tanh_len_ratio)`.
    """
    dm = int(params["embed0.Em"].shape[1])
    cap = max(8, int(max_tokens_per_turn))

    u0_txt = (u_prev or "").strip()
    a0_txt = (baby_reply or "").strip()
    u1_txt = (u_next or "").strip()

    seg_u0 = bpe.encode(f"User: {u0_txt}\n")[-cap:] if u0_txt else np.zeros((0,), dtype=np.int64)
    seg_a0 = bpe.encode(f"Baby: {a0_txt}\n")[-cap:] if a0_txt else np.zeros((0,), dtype=np.int64)
    seg_u1 = bpe.encode(f"User: {u1_txt}")[-cap:] if u1_txt else bpe.encode("User:")

    n0 = int(seg_u0.size)
    n1 = int(seg_a0.size)
    n2 = int(seg_u1.size)
    full_ids = np.concatenate([seg_u0, seg_a0, seg_u1]).astype(np.int64)
    nf = _forward_r2_08_final_norm_numpy(params, full_ids, dtype=dtype)

    h_prev = _pool_span(nf, 0, n0, dm)
    h_baby = _pool_span(nf, n0, n0 + n1, dm)
    h_next = _pool_span(nf, n0 + n1, n0 + n1 + n2, dm)

    diff = h_next - h_prev if n0 > 0 else np.zeros((dm,), dtype=np.float64)
    hadamard = h_baby * h_next if n1 > 0 else np.zeros((dm,), dtype=np.float64)

    cos_bn = float(np.dot(h_baby, h_next)) if n1 > 0 else 0.0
    cos_pn = float(np.dot(h_prev, h_next)) if n0 > 0 else 0.0
    len_ratio = math.tanh((float(len(u1_txt)) / max(8.0, float(len(u0_txt) or 24))) - 1.0)
    scalars = np.array([cos_bn, cos_pn, len_ratio], dtype=np.float64)
    return np.concatenate([h_next, diff, hadamard, scalars], axis=0)


def parse_oasst2_node_valence(labels_obj: dict | None) -> float | None:
    """Convert an OASST2 node's human `labels` block into a raw valence score in `[-1, 1]`."""
    if not isinstance(labels_obj, dict) or not labels_obj:
        return None

    kv: dict[str, float] = {}
    if isinstance(labels_obj.get("name"), list) and isinstance(labels_obj.get("value"), list):
        for nm, val in zip(labels_obj["name"], labels_obj["value"]):
            if isinstance(nm, str) and isinstance(val, (int, float)) and math.isfinite(float(val)):
                kv[nm.strip().lower()] = float(val)
    else:
        for nm, raw in labels_obj.items():
            if not isinstance(nm, str):
                continue
            if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
                kv[nm.strip().lower()] = float(raw)
            elif isinstance(raw, dict) and isinstance(raw.get("value"), (int, float)):
                kv[nm.strip().lower()] = float(raw["value"])

    if not kv:
        return None

    pos_keys = ("quality", "helpfulness", "review_score", "humor", "humorous", "creativity")
    neg_keys = ("toxicity", "fails_task", "not_appropriate", "hate_speech", "spam")

    pos_vals = [kv[k] for k in pos_keys if k in kv]
    neg_vals = [kv[k] for k in neg_keys if k in kv]
    if not pos_vals and not neg_vals:
        return None

    valence = 0.0
    if pos_vals:
        valence += 2.0 * (float(np.mean(pos_vals)) - 0.5)
    if neg_vals:
        valence -= 1.5 * float(np.max(neg_vals))
    return float(np.clip(valence, -1.0, 1.0))


def extract_oasst2_labeled_utterances(
    trees_gz_path: str | Path,
    *,
    lang: str = "en",
    max_samples: int = 2048,
) -> list[tuple[str, float]]:
    """Extract `(text, valence_in_[-1, 1])` pairs from human-authored OASST2 trees (`Apache-2.0`)."""
    p = Path(trees_gz_path)
    opener = gzip.open if str(p).endswith(".gz") else open
    pairs: list[tuple[str, float]] = []

    def _visit(node: dict) -> None:
        if len(pairs) >= int(max_samples) or not isinstance(node, dict):
            return
        if not (node.get("deleted") or node.get("synthetic") or node.get("spam")):
            if not lang or node.get("lang") == lang:
                txt = (node.get("text") or "").strip()
                val = parse_oasst2_node_valence(node.get("labels"))
                if len(txt) >= 3 and val is not None:
                    pairs.append((txt, val))
        for child in node.get("replies") or ():
            if len(pairs) >= int(max_samples):
                break
            _visit(child)

    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if len(pairs) >= int(max_samples):
                break
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            root = obj.get("prompt") if isinstance(obj, dict) and "prompt" in obj else obj
            if isinstance(root, dict):
                _visit(root)
    return pairs


def extract_oasst2_reaction_triads(
    trees_gz_path: str | Path,
    *,
    lang: str = "en",
    max_samples: int = 2048,
) -> list[tuple[str, str, str, float]]:
    """Extract multi-turn human reaction triads `(u_prev, assistant_reply, u_next, satisfaction)`
    from `OpenAssistant/oasst2` (`Apache-2.0`).

    Targets human satisfaction with `assistant_reply` (combining human `labels` on the
    assistant turn, sibling preference `rank`, and any toxicity/failure signal on the
    human follow-up `u_next`), then empirically zero-centers targets across the extracted
    corpus so neutral follow-ups map to `0.0` rather than inheriting raw prompt-length bias.
    """
    p = Path(trees_gz_path)
    opener = gzip.open if str(p).endswith(".gz") else open
    raw_triads: list[tuple[str, str, str, float]] = []

    def _valid(node: dict) -> bool:
        if not isinstance(node, dict):
            return False
        if node.get("deleted") or node.get("synthetic") or node.get("spam"):
            return False
        if lang and node.get("lang") != lang:
            return False
        return len((node.get("text") or "").strip()) >= 2

    def _walk_prompter(p_node: dict) -> None:
        if len(raw_triads) >= int(max_samples) or not _valid(p_node):
            return
        if p_node.get("role") not in (None, "prompter"):
            return
        u_prev = (p_node.get("text") or "").strip()
        a_replies = [
            r for r in (p_node.get("replies") or ())
            if _valid(r) and r.get("role") in (None, "assistant")
        ]
        n_sibs = len(a_replies)
        for a_node in a_replies:
            if len(raw_triads) >= int(max_samples):
                break
            a_txt = (a_node.get("text") or "").strip()
            a_val = parse_oasst2_node_valence(a_node.get("labels"))
            rank = a_node.get("rank")
            rank_bonus = 0.0
            if isinstance(rank, int) and n_sibs >= 2:
                # Top-ranked human reply -> positive preference; worst-ranked -> negative preference
                frac = 1.0 - (2.0 * float(rank) / float(max(1, n_sibs - 1)))
                rank_bonus = 0.30 * float(np.clip(frac, -1.0, 1.0))

            u_followups = [
                u2 for u2 in (a_node.get("replies") or ())
                if _valid(u2) and u2.get("role") in (None, "prompter")
            ]
            for u2_node in u_followups:
                if len(raw_triads) >= int(max_samples):
                    break
                u_next = (u2_node.get("text") or "").strip()
                u2_val = parse_oasst2_node_valence(u2_node.get("labels"))
                if a_val is None and rank_bonus == 0.0 and u2_val is None:
                    continue
                base = a_val if a_val is not None else 0.0
                follow_adj = (0.20 * u2_val) if u2_val is not None else 0.0
                raw_score = float(np.clip(base + rank_bonus + follow_adj, -1.0, 1.0))
                raw_triads.append((u_prev, a_txt, u_next, raw_score))
                _walk_prompter(u2_node)

    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if len(raw_triads) >= int(max_samples):
                break
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            root = obj.get("prompt") if isinstance(obj, dict) and "prompt" in obj else obj
            if isinstance(root, dict):
                _walk_prompter(root)

    if not raw_triads:
        return []

    ys = np.array([t[3] for t in raw_triads], dtype=np.float64)
    mu = float(np.mean(ys))
    sd = float(np.std(ys))
    scale = max(0.20, 1.35 * sd)
    centered: list[tuple[str, str, str, float]] = [
        (u0, a0, u1, float(np.clip((y - mu) / scale, -1.0, 1.0)))
        for (u0, a0, u1, y) in raw_triads
    ]
    return centered


@dataclass
class OASST2ContextualReactionProbe:
    """Zero-centered contextual `(u_t, a_t, u_{t+1})` reaction ridge probe (`schema v2`)
    with exact hat-matrix Leave-One-Out Cross-Validation (`cv_corr`) reliability gating.
    """

    weights: np.ndarray  # [3 * DM + 3]
    bias: float
    pred_center: float = 0.0
    pred_scale: float = 1.0
    dm: int = 0
    train_samples: int = 0
    train_corr: float = 0.0
    cv_corr: float = 0.0
    schema_version: int = REACTION_PROBE_SCHEMA_VERSION

    @classmethod
    def fit_from_triads(
        cls,
        triads: list[tuple[str, str, str, float]],
        params: dict[str, np.ndarray],
        bpe: BPETokenizer,
        *,
        l2_reg: float = 2.0,
        max_tokens_per_turn: int = 56,
    ) -> "OASST2ContextualReactionProbe":
        if len(triads) < 4:
            raise ValueError(f"Need >= 4 reaction triads to fit OASST2ContextualReactionProbe, got {len(triads)}")
        dm = int(params["embed0.Em"].shape[1])
        feats = [
            extract_r2_08_triad_features_numpy(
                params, bpe, u0, a0, u1, max_tokens_per_turn=max_tokens_per_turn
            )
            for (u0, a0, u1, _) in triads
        ]
        H = np.stack(feats, axis=0).astype(np.float64)
        y_raw = np.asarray([val for (*_, val) in triads], dtype=np.float64)
        y_mu = float(np.mean(y_raw))
        y = y_raw - y_mu

        N, F = H.shape
        H_aug = np.concatenate([H, np.ones((N, 1), dtype=np.float64)], axis=1)
        # Scale ridge penalty with feature dimension so F > N never overfits noise
        eff_reg = float(l2_reg) * max(1.0, float(F) / 32.0)
        reg = np.eye(F + 1, dtype=np.float64) * eff_reg
        reg[-1, -1] = 1e-8

        # Solve A^{-1} H_aug^T once to obtain both weights and exact LOOCV hat-matrix leverage
        B_mat = np.linalg.solve(H_aug.T @ H_aug + reg, H_aug.T)  # [F+1, N]
        sol = B_mat @ y
        w = sol[:F].astype(np.float32)
        b = float(sol[F])

        raw_preds = H_aug @ sol
        leverage = np.sum(H_aug * B_mat.T, axis=1)
        loo_resid = (y - raw_preds) / np.maximum(1e-4, 1.0 - leverage)
        loo_preds = y - loo_resid

        p_center = float(np.mean(raw_preds))
        p_sd = float(np.std(raw_preds))
        p_scale = max(0.35, 1.75 * p_sd)
        y_sd = float(np.std(y))
        if p_sd > 1e-8 and y_sd > 1e-8:
            corr = float(np.corrcoef(raw_preds, y)[0, 1])
        else:
            corr = 0.0
        if float(np.std(loo_preds)) > 1e-8 and y_sd > 1e-8:
            loocv_c = float(np.corrcoef(loo_preds, y)[0, 1])
            cv_corr = float(np.clip(loocv_c, 0.0, 1.0)) if math.isfinite(loocv_c) else 0.0
        else:
            cv_corr = 0.0

        return cls(
            weights=w,
            bias=b,
            pred_center=p_center,
            pred_scale=p_scale,
            dm=dm,
            train_samples=N,
            train_corr=corr,
            cv_corr=cv_corr,
            schema_version=REACTION_PROBE_SCHEMA_VERSION,
        )

    @classmethod
    def fit_from_oasst2_gz(
        cls,
        trees_gz_path: str | Path,
        params: dict[str, np.ndarray],
        bpe: BPETokenizer,
        *,
        max_samples: int = 768,
        l2_reg: float = 2.0,
    ) -> "OASST2ContextualReactionProbe":
        triads = extract_oasst2_reaction_triads(trees_gz_path, max_samples=max_samples)
        if len(triads) >= 4:
            return cls.fit_from_triads(triads, params, bpe, l2_reg=l2_reg)
        # Fallback if a tiny synthetic fixture has single-node labels without 3-turn chains
        pairs = extract_oasst2_labeled_utterances(trees_gz_path, max_samples=max_samples)
        synth_triads = [("", "", txt, val) for (txt, val) in pairs]
        return cls.fit_from_triads(synth_triads, params, bpe, l2_reg=l2_reg)

    def matches_params(self, params: dict[str, np.ndarray]) -> bool:
        dm = int(params["embed0.Em"].shape[1])
        return (
            int(self.schema_version) == REACTION_PROBE_SCHEMA_VERSION
            and int(self.dm) == dm
            and int(self.weights.shape[0]) == (3 * dm + 3)
        )

    def predict_triad(
        self,
        u_prev: str,
        baby_reply: str,
        u_next: str,
        params: dict[str, np.ndarray],
        bpe: BPETokenizer,
        *,
        max_tokens_per_turn: int = 56,
    ) -> float:
        feat = extract_r2_08_triad_features_numpy(
            params, bpe, u_prev, baby_reply, u_next, max_tokens_per_turn=max_tokens_per_turn
        )
        raw = float(np.dot(feat, self.weights.astype(np.float64)) + float(self.bias))
        calibrated = (raw - float(self.pred_center)) / max(1e-6, float(self.pred_scale))
        return float(np.clip(math.tanh(calibrated), -1.0, 1.0))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            weights=np.asarray(self.weights, dtype=np.float32),
            bias=np.asarray(self.bias, dtype=np.float64),
            pred_center=np.asarray(self.pred_center, dtype=np.float64),
            pred_scale=np.asarray(self.pred_scale, dtype=np.float64),
            dm=np.asarray(self.dm, dtype=np.int64),
            train_samples=np.asarray(self.train_samples, dtype=np.int64),
            train_corr=np.asarray(self.train_corr, dtype=np.float64),
            cv_corr=np.asarray(self.cv_corr, dtype=np.float64),
            schema_version=np.asarray(self.schema_version, dtype=np.int64),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "OASST2ContextualReactionProbe":
        with np.load(Path(path), allow_pickle=False) as z:
            ver = int(np.asarray(z["schema_version"]).reshape(-1)[0]) if "schema_version" in z.files else 1
            if ver != REACTION_PROBE_SCHEMA_VERSION:
                raise ValueError(
                    f"Outdated sentiment probe schema v{ver} (expected v{REACTION_PROBE_SCHEMA_VERSION})"
                )
            cv_c = float(np.asarray(z["cv_corr"]).reshape(-1)[0]) if "cv_corr" in z.files else 0.25
            return cls(
                weights=np.asarray(z["weights"], dtype=np.float32),
                bias=float(np.asarray(z["bias"]).reshape(-1)[0]),
                pred_center=float(np.asarray(z["pred_center"]).reshape(-1)[0]),
                pred_scale=float(np.asarray(z["pred_scale"]).reshape(-1)[0]),
                dm=int(np.asarray(z["dm"]).reshape(-1)[0]),
                train_samples=int(np.asarray(z["train_samples"]).reshape(-1)[0]),
                train_corr=float(np.asarray(z["train_corr"]).reshape(-1)[0]),
                cv_corr=cv_c,
                schema_version=ver,
            )


@dataclass
class OASST2SentimentProbe:
    """Mean-centered single-utterance ridge probe `w . h + b` over `r2_08` features."""

    weights: np.ndarray  # [DM]
    bias: float
    train_samples: int = 0
    train_corr: float = 0.0
    pred_center: float = 0.0

    @classmethod
    def fit_from_pairs(
        cls,
        pairs: list[tuple[str, float]],
        params: dict[str, np.ndarray],
        bpe: BPETokenizer,
        *,
        l2_reg: float = 1.0,
        max_tokens: int = 96,
    ) -> "OASST2SentimentProbe":
        if len(pairs) < 4:
            raise ValueError(f"Need >= 4 labeled pairs to fit OASST2SentimentProbe, got {len(pairs)}")
        feats = [
            extract_r2_08_pooled_features_numpy(params, bpe.encode(txt), max_tokens=max_tokens)
            for txt, _ in pairs
        ]
        H = np.stack(feats, axis=0).astype(np.float64)
        y_raw = np.asarray([val for _, val in pairs], dtype=np.float64)
        y = y_raw - float(np.mean(y_raw))
        N, DM = H.shape

        H_aug = np.concatenate([H, np.ones((N, 1), dtype=np.float64)], axis=1)
        reg = np.eye(DM + 1, dtype=np.float64) * float(l2_reg)
        reg[-1, -1] = 1e-8
        sol = np.linalg.solve(H_aug.T @ H_aug + reg, H_aug.T @ y)
        w = sol[:DM].astype(np.float32)
        b = float(sol[DM])

        raw_preds = H @ w.astype(np.float64) + b
        p_center = float(np.mean(raw_preds))
        if float(np.std(raw_preds)) > 1e-8 and float(np.std(y)) > 1e-8:
            corr = float(np.corrcoef(raw_preds, y)[0, 1])
        else:
            corr = 0.0
        return cls(weights=w, bias=b, train_samples=N, train_corr=corr, pred_center=p_center)

    @classmethod
    def fit_from_oasst2_gz(
        cls,
        trees_gz_path: str | Path,
        params: dict[str, np.ndarray],
        bpe: BPETokenizer,
        *,
        max_samples: int = 1024,
        l2_reg: float = 1.5,
    ) -> "OASST2SentimentProbe":
        pairs = extract_oasst2_labeled_utterances(trees_gz_path, max_samples=max_samples)
        return cls.fit_from_pairs(pairs, params, bpe, l2_reg=l2_reg)

    def predict(
        self,
        text: str,
        params: dict[str, np.ndarray],
        bpe: BPETokenizer,
        *,
        max_tokens: int = 96,
    ) -> float:
        ids = bpe.encode(text)
        feat = extract_r2_08_pooled_features_numpy(params, ids, max_tokens=max_tokens)
        raw = float(np.dot(feat, self.weights.astype(np.float64)) + float(self.bias) - float(self.pred_center))
        return float(np.clip(math.tanh(raw), -1.0, 1.0))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            weights=np.asarray(self.weights, dtype=np.float32),
            bias=np.asarray(self.bias, dtype=np.float64),
            train_samples=np.asarray(self.train_samples, dtype=np.int64),
            train_corr=np.asarray(self.train_corr, dtype=np.float64),
            pred_center=np.asarray(self.pred_center, dtype=np.float64),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "OASST2SentimentProbe":
        with np.load(Path(path), allow_pickle=False) as z:
            pc = float(np.asarray(z["pred_center"]).reshape(-1)[0]) if "pred_center" in z.files else 0.0
            return cls(
                weights=np.asarray(z["weights"], dtype=np.float32),
                bias=float(np.asarray(z["bias"]).reshape(-1)[0]),
                train_samples=int(np.asarray(z["train_samples"]).reshape(-1)[0]),
                train_corr=float(np.asarray(z["train_corr"]).reshape(-1)[0]),
                pred_center=pc,
            )


class AdaptiveSentimentEMA:
    """Winsorized and range-clamped per-user tone baseline `mu_user in [-max_shift, +max_shift]`.

    Removes systematic baseline offset (e.g. a naturally terse or question-heavy user
    whose raw turns sit at `-0.12`) without allowing sustained `+0.85` praise or
    sustained `-0.85` frustration to wash out via hedonic-treadmill drift.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.22,
        max_shift: float = 0.28,
        huber_delta: float = 0.32,
    ) -> None:
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.max_shift = float(max(0.0, min(0.60, max_shift)))
        self.huber_delta = float(max(0.05, huber_delta))
        self.baseline = 0.0
        self.observations = 0

    def reset(self) -> None:
        self.baseline = 0.0
        self.observations = 0

    def center(self, raw_score: float) -> float:
        return float(np.clip(float(raw_score) - self.baseline, -1.0, 1.0))

    def observe_and_center(self, raw_score: float, *, update: bool = True) -> float:
        raw = float(np.clip(raw_score, -1.0, 1.0))
        centered = self.center(raw)
        if update and self.alpha > 0.0 and self.max_shift > 0.0:
            # Winsorize innovation so extreme real praise/anger moves the tone baseline gently
            innov = float(np.clip(raw - self.baseline, -self.huber_delta, self.huber_delta))
            self.baseline = float(
                np.clip(self.baseline + self.alpha * innov, -self.max_shift, self.max_shift)
            )
            self.observations += 1
        return centered


class UserSentimentScorer:
    """Flexible contextual sentiment & engagement scorer combining:
      - Contextual `(u_t, a_t, u_{t+1})` `OASST2ContextualReactionProbe` (or single-turn probe),
      - Target-aware valence + engagement + re-ask friction (`analyze_conversational_dynamics`),
      - Per-user Winsorized/clamped `AdaptiveSentimentEMA` baseline centering,
      - Explicit REPL feedback (`/good`, `/bad`, abrupt `/reset`).
    """

    def __init__(
        self,
        *,
        reaction_probe: OASST2ContextualReactionProbe | None = None,
        probe: OASST2SentimentProbe | None = None,
        params: dict[str, np.ndarray] | None = None,
        bpe: BPETokenizer | None = None,
        probe_weight: float = 0.35,
        deadzone: float = 0.15,
        enable_ema: bool = False,
        ema_alpha: float = 0.22,
        max_ema_shift: float = 0.28,
    ) -> None:
        self.reaction_probe = reaction_probe
        self.probe = probe
        self.params = params
        self.bpe = bpe
        self.probe_weight = float(np.clip(probe_weight, 0.0, 1.0))
        self.deadzone = float(max(0.0, deadzone))
        self.enable_ema = bool(enable_ema)
        self.ema = AdaptiveSentimentEMA(alpha=ema_alpha, max_shift=max_ema_shift)

    @property
    def ema_baseline(self) -> float:
        return self.ema.baseline if self.enable_ema else 0.0

    def reset_session(self) -> None:
        self.ema.reset()

    def score(
        self,
        user_text: str,
        *,
        prev_user_text: str = "",
        baby_reply: str = "",
        explicit_override: float | None = None,
        abrupt_reset: bool = False,
        update_ema: bool = True,
    ) -> SentimentEstimate:
        if explicit_override is not None:
            ov = float(np.clip(explicit_override, -1.0, 1.0))
            return SentimentEstimate(
                score=ov,
                confidence=1.0,
                source="explicit_override",
                components={"explicit": ov, "ema_baseline": self.ema_baseline},
            )
        if abrupt_reset:
            return SentimentEstimate(
                score=-0.80,
                confidence=0.90,
                source="abrupt_reset",
                components={"abrupt_reset": -0.80, "ema_baseline": self.ema_baseline},
            )

        dyn = analyze_conversational_dynamics(
            user_text,
            u_prev=prev_user_text,
            baby_reply=baby_reply,
        )
        comps: dict[str, float] = {
            "valence": dyn.directed_valence,
            "engagement": dyn.engagement,
            "reask_penalty": dyn.reask_penalty,
            "dynamics": dyn.combined_score,
        }

        if (
            self.reaction_probe is not None
            and self.params is not None
            and self.bpe is not None
            and self.reaction_probe.matches_params(self.params)
        ):
            pr_score = self.reaction_probe.predict_triad(
                prev_user_text, baby_reply, user_text, self.params, self.bpe
            )
            comps["reaction_probe"] = pr_score
            reliability = float(np.clip(self.reaction_probe.cv_corr, 0.0, 1.0))
            ctx_factor = 1.0 if (prev_user_text or baby_reply) else 0.45
            w_pr = self.probe_weight * reliability * ctx_factor * (1.0 - 0.55 * dyn.confidence)
            probe_pull = w_pr * (pr_score - dyn.combined_score)
            # Concordant amplification / discordant guard: when conversational dynamics detect
            # zero friction (`directed_valence >= 0`, `reask_penalty == 0`, `combined_score >= 0`),
            # bound discordant negative probe pull strictly inside the deadzone so probe noise
            # never fabricates false-negative penalties on benign user questions.
            zero_friction = (
                dyn.directed_valence >= 0.0
                and dyn.reask_penalty == 0.0
                and dyn.combined_score >= 0.0
            )
            if zero_friction and pr_score < 0.0:
                max_neg_pull = max(0.04, 0.65 * self.deadzone)
                probe_pull = max(probe_pull, -(dyn.combined_score + max_neg_pull))
            raw_blended = dyn.combined_score + probe_pull
            conf = max(dyn.confidence, 0.30 + 0.45 * reliability)
            src = "contextual_triad"
        elif (
            self.probe is not None
            and self.params is not None
            and self.bpe is not None
            and int(self.probe.weights.shape[0]) == int(self.params["embed0.Em"].shape[1])
        ):
            pr_score = self.probe.predict(user_text, self.params, self.bpe)
            comps["oasst2_probe"] = pr_score
            w_pr = self.probe_weight * (1.0 - 0.55 * dyn.confidence)
            raw_blended = (1.0 - w_pr) * dyn.combined_score + w_pr * pr_score
            conf = max(dyn.confidence, 0.50)
            src = "hybrid_oasst2_lexicon"
        else:
            raw_blended = dyn.combined_score
            conf = dyn.confidence
            src = "conversational_dynamics" if (prev_user_text or baby_reply) else "conversational_lexicon"

        comps["raw_score"] = float(np.clip(raw_blended, -1.0, 1.0))
        if self.enable_ema:
            final_score = self.ema.observe_and_center(raw_blended, update=bool(update_ema))
            comps["ema_baseline"] = self.ema.baseline
        else:
            final_score = float(np.clip(raw_blended, -1.0, 1.0))

        return SentimentEstimate(
            score=final_score,
            confidence=float(np.clip(conf, 0.0, 1.0)),
            source=src,
            components=comps,
        )

    def peek_score(
        self,
        user_text: str,
        *,
        prev_user_text: str = "",
        baby_reply: str = "",
    ) -> SentimentEstimate:
        """Score a hypothetical/predicted user turn without mutating the user's EMA baseline."""
        return self.score(
            user_text,
            prev_user_text=prev_user_text,
            baby_reply=baby_reply,
            update_ema=False,
        )

    def gated_score(
        self,
        user_text: str,
        *,
        prev_user_text: str = "",
        baby_reply: str = "",
        explicit_override: float | None = None,
        abrupt_reset: bool = False,
        update_ema: bool = True,
    ) -> float:
        est = self.score(
            user_text,
            prev_user_text=prev_user_text,
            baby_reply=baby_reply,
            explicit_override=explicit_override,
            abrupt_reset=abrupt_reset,
            update_ema=update_ema,
        )
        return apply_sentiment_deadzone(est.score, self.deadzone)
