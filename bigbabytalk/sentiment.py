"""License-clean (`Apache-2.0` / zero-LLM-distillation) user sentiment and
conversational engagement scorer for Continual Predictive-Sentiment GRPO.

Combines three strictly local, deterministic signals:
  1. Optional ridge-regularized linear probe (`OASST2SentimentProbe`) trained on
     100%-human `OpenAssistant/oasst2` (`Apache-2.0`) crowdworker node annotations
     (`quality`, `helpfulness`, `humor`, `creativity`, `toxicity`, `fails_task`,
     `not_appropriate`) over mean-pooled `r2_08` final-layer `RMSNorm` states.
  2. Negation-aware conversational valence & friction analyzer
     (`score_conversational_sentiment_lexicon`) capturing praise, curiosity,
     corrections, repetition complaints, and confusion in `< 0.1 ms`.
  3. Explicit interactive REPL overrides (`/good`, `/bad`, or abrupt `/reset`
     immediately following a generated turn).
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


@dataclass(frozen=True)
class SentimentEstimate:
    """Calibrated user-turn sentiment estimate in `[-1.0, 1.0]`."""

    score: float
    confidence: float
    source: str
    components: dict[str, float]


_WORD_RE = re.compile(r"[a-zA-Z']+|[!?]+")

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
    "like": 0.40,
    "smart": 0.65,
    "correct": 0.65,
    "right": 0.40,
    "exactly": 0.70,
    "brilliant": 0.85,
    "interesting": 0.55,
    "fascinating": 0.70,
    "sweet": 0.50,
    "wonderful": 0.80,
    "haha": 0.55,
    "lol": 0.45,
    "yay": 0.70,
    "yes": 0.30,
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

_POSITIVE_PHRASES: tuple[tuple[str, float], ...] = (
    ("thank you", 0.75),
    ("makes sense", 0.75),
    ("made sense", 0.75),
    ("well done", 0.85),
    ("good job", 0.85),
    ("spot on", 0.85),
    ("that helps", 0.75),
    ("very helpful", 0.85),
    ("tell me more", 0.60),
)

_NEGATIVE_PHRASES: tuple[tuple[str, float], ...] = (
    ("makes no sense", -0.90),
    ("does not make sense", -0.90),
    ("doesn't make sense", -0.90),
    ("not what i asked", -0.85),
    ("didn't answer", -0.80),
    ("did not answer", -0.80),
    ("stop repeating", -0.95),
    ("random words", -0.85),
    ("zero sense", -0.90),
    ("off topic", -0.75),
    ("never mind", -0.55),
)


def apply_sentiment_deadzone(score: float, deadzone: float = 0.15) -> float:
    """Zero out weak/neutral sentiment (`|score| < deadzone`) while preserving sign & full range."""
    s = float(np.clip(score, -1.0, 1.0))
    dz = max(0.0, min(0.95, float(deadzone)))
    if abs(s) < dz:
        return 0.0
    return s


def score_conversational_sentiment_lexicon(text: str) -> tuple[float, float]:
    """Return `(valence_score, confidence)` in `[-1, 1] x [0, 1]` using negation-aware
    conversational valence and dialogue-friction cues.
    """
    cleaned = (text or "").strip().lower()
    if not cleaned:
        return 0.0, 0.0

    phrase_sum = 0.0
    phrase_hits = 0
    # Score negative multi-word phrases first so `"makes no sense"` overrides `"makes sense"`
    neg_matched_spans: list[str] = []
    for phr, val in _NEGATIVE_PHRASES:
        if phr in cleaned:
            phrase_sum += val
            phrase_hits += 1
            neg_matched_spans.append(phr)

    for phr, val in _POSITIVE_PHRASES:
        if phr in cleaned:
            # Skip if preceded by negation (`"doesn't make sense"`, `"not very helpful"`)
            idx = cleaned.find(phr)
            prefix_words = cleaned[max(0, idx - 24) : idx].split()
            if any(w in _NEGATORS for w in prefix_words[-3:]):
                phrase_sum -= 0.85 * val
            elif not any(phr in nm for nm in neg_matched_spans):
                phrase_sum += val
            phrase_hits += 1

    raw_tokens = [tok.lower() for tok in _WORD_RE.findall(cleaned)]
    words = [t for t in raw_tokens if t[0].isalpha() or t[0] == "'"]

    tok_sum = 0.0
    tok_hits = 0
    negate_window = 0
    for w in words:
        if w in _NEGATORS:
            negate_window = 3
            continue
        val = 0.0
        if w in _POSITIVE_LEXICON:
            val = _POSITIVE_LEXICON[w]
        elif w in _NEGATIVE_LEXICON:
            val = _NEGATIVE_LEXICON[w]

        if val != 0.0:
            if negate_window > 0:
                # Negated positive ("not good" -> negative); negated negative ("not bad" -> mildly positive)
                val = -0.75 * val if val > 0.0 else -0.35 * val
                negate_window = 0
            tok_sum += val
            tok_hits += 1
        elif negate_window > 0:
            negate_window -= 1

    total_hits = phrase_hits + tok_hits
    if total_hits == 0:
        # Mild engagement prior for substantive follow-up questions vs terse 1-word replies
        has_q = "?" in cleaned and len(words) >= 5
        if has_q:
            return 0.12, 0.25
        return 0.0, 0.15

    raw = phrase_sum + 0.85 * tok_sum
    # Smooth saturating squashing into [-1, 1]
    score = math.tanh(raw / max(1.0, 0.65 * math.sqrt(float(total_hits))))
    conf = min(0.95, 0.35 + 0.20 * float(total_hits))
    return float(np.clip(score, -1.0, 1.0)), float(conf)


def extract_r2_08_pooled_features_numpy(
    params: dict[str, np.ndarray],
    token_ids: np.ndarray | list[int],
    *,
    max_tokens: int = 128,
    dtype=np.float32,
) -> np.ndarray:
    """Compute final-layer mean-pooled `RMSNorm` hidden representation `[DM]` for `r2_08`."""
    ids = np.asarray(token_ids, dtype=np.int64).ravel()
    if ids.size == 0:
        dm = int(params["embed0.Em"].shape[1])
        return np.zeros((dm,), dtype=np.float64)
    if ids.size > int(max_tokens):
        ids = ids[-int(max_tokens) :]

    nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    Em = np.asarray(params["embed0.Em"], dtype=dtype)
    h = Em[ids]  # [T, DM]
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

    nf = _rmsnorm_np(h).astype(np.float64)
    # Pool 50% mean + 50% final-token state so both full-utterance tone and closing punctuation contribute
    pooled = 0.5 * np.mean(nf, axis=0) + 0.5 * nf[-1]
    norm = float(np.linalg.norm(pooled))
    return pooled / max(1e-8, norm)


def parse_oasst2_node_valence(labels_obj: dict | None) -> float | None:
    """Convert an OASST2 node's human `labels` block into a valence target in `[-1, 1]`.

    Supports both OASST2's parallel-array schema (`{"name": [...], "value": [...]}`)
    and flat dictionary schemas (`{"quality": 0.85, "toxicity": 0.02}`).
    """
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
        # Center [0, 1] human quality/helpfulness ratings around 0.5 -> [-1, 1]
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


@dataclass
class OASST2SentimentProbe:
    """Lightweight ridge-regularized linear probe `w . h + b` over `r2_08` features."""

    weights: np.ndarray  # [DM]
    bias: float
    train_samples: int = 0
    train_corr: float = 0.0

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
        H = np.stack(feats, axis=0).astype(np.float64)  # [N, DM]
        y = np.asarray([val for _, val in pairs], dtype=np.float64)
        N, DM = H.shape

        # Augment bias column without regularizing the intercept
        H_aug = np.concatenate([H, np.ones((N, 1), dtype=np.float64)], axis=1)
        reg = np.eye(DM + 1, dtype=np.float64) * float(l2_reg)
        reg[-1, -1] = 1e-8
        sol = np.linalg.solve(H_aug.T @ H_aug + reg, H_aug.T @ y)
        w = sol[:DM].astype(np.float32)
        b = float(sol[DM])

        preds = np.clip(H @ w.astype(np.float64) + b, -1.0, 1.0)
        if float(np.std(preds)) > 1e-8 and float(np.std(y)) > 1e-8:
            corr = float(np.corrcoef(preds, y)[0, 1])
        else:
            corr = 0.0
        return cls(weights=w, bias=b, train_samples=N, train_corr=corr)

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
        raw = float(np.dot(feat, self.weights.astype(np.float64)) + float(self.bias))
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
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "OASST2SentimentProbe":
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(
                weights=np.asarray(z["weights"], dtype=np.float32),
                bias=float(np.asarray(z["bias"]).reshape(-1)[0]),
                train_samples=int(np.asarray(z["train_samples"]).reshape(-1)[0]),
                train_corr=float(np.asarray(z["train_corr"]).reshape(-1)[0]),
            )


class UserSentimentScorer:
    """Unified license-clean sentiment scorer combining optional OASST2 hidden-state
    probe, conversational valence/friction analyzer, and explicit REPL feedback.
    """

    def __init__(
        self,
        *,
        probe: OASST2SentimentProbe | None = None,
        params: dict[str, np.ndarray] | None = None,
        bpe: BPETokenizer | None = None,
        probe_weight: float = 0.40,
        deadzone: float = 0.15,
    ) -> None:
        self.probe = probe
        self.params = params
        self.bpe = bpe
        self.probe_weight = float(np.clip(probe_weight, 0.0, 1.0))
        self.deadzone = float(max(0.0, deadzone))

    def score(
        self,
        user_text: str,
        *,
        explicit_override: float | None = None,
        abrupt_reset: bool = False,
    ) -> SentimentEstimate:
        if explicit_override is not None:
            ov = float(np.clip(explicit_override, -1.0, 1.0))
            return SentimentEstimate(
                score=ov,
                confidence=1.0,
                source="explicit_override",
                components={"explicit": ov},
            )
        if abrupt_reset:
            return SentimentEstimate(
                score=-0.80,
                confidence=0.90,
                source="abrupt_reset",
                components={"abrupt_reset": -0.80},
            )

        lex_score, lex_conf = score_conversational_sentiment_lexicon(user_text)
        comps: dict[str, float] = {"lexicon": lex_score}

        if (
            self.probe is not None
            and self.params is not None
            and self.bpe is not None
            and int(self.probe.weights.shape[0]) == int(self.params["embed0.Em"].shape[1])
        ):
            pr_score = self.probe.predict(user_text, self.params, self.bpe)
            comps["oasst2_probe"] = pr_score
            # Give lexicon higher authority when high-confidence friction/praise phrases fire
            w_pr = self.probe_weight * (1.0 - 0.5 * lex_conf)
            blended = (1.0 - w_pr) * lex_score + w_pr * pr_score
            conf = max(lex_conf, 0.55)
            src = "hybrid_oasst2_lexicon"
        else:
            blended = lex_score
            conf = lex_conf
            src = "conversational_lexicon"

        return SentimentEstimate(
            score=float(np.clip(blended, -1.0, 1.0)),
            confidence=float(np.clip(conf, 0.0, 1.0)),
            source=src,
            components=comps,
        )

    def gated_score(
        self,
        user_text: str,
        *,
        explicit_override: float | None = None,
        abrupt_reset: bool = False,
    ) -> float:
        est = self.score(user_text, explicit_override=explicit_override, abrupt_reset=abrupt_reset)
        return apply_sentiment_deadzone(est.score, self.deadzone)
