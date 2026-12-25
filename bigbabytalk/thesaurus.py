"""Zero-Distillation Synset Thesaurus & Lexical Diversifier (`bigbabytalk/thesaurus.py`).

Plugs sense-locked English synonym sets (`synsets`) into `TemplateGrammar` and procedural
subject generation so surface phrasing varies combinatorially without ever touching an
external LLM API or risking polysemous flat-thesaurus sense collisions.

Supported lexical backends (probed in priority order, 100% permissive / zero-distillation):
  1. `wn` (`goodmami/wn`, **MIT License**) paired with Open English WordNet / Princeton WordNet.
  2. `nltk.corpus.wordnet` (**Princeton WordNet 3.1**, unencumbered BSD/MIT-style license,
     authored 1985–2012 by human lexicographers at Princeton University).
  3. Curated offline Princeton WordNet synset clusters (guaranteed deterministic fallback on
     minimal CI runners where external lexical databases are not pre-downloaded).
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Dict, List, Sequence, Tuple, Union

# Curated sense-locked single-word & idiomatic synonyms grounded in Princeton WordNet 3.1 synsets
# (guaranteed grammatical drop-in substitutability within each syntactic frame & POS).
CURATED_SYNSETS: Dict[str, Tuple[str, ...]] = {
    # Speech-act & inquiry verbs (past tense, transitive/quotative)
    "ask.v.01": ("asked", "inquired", "questioned", "queried", "wondered"),
    "reply.v.01": ("replied", "answered", "responded", "rejoined"),
    "explain.v.01": ("explained", "clarified", "noted", "pointed out", "observed"),
    "claim.v.01": ("claimed", "argued", "asserted", "contended", "maintained"),
    # Trade, inspect, navigate, & deduce verbs (base form)
    "trade.v.01": ("trade", "barter", "exchange", "swap"),
    "examine.v.02": ("examine", "inspect", "study", "check", "scrutinize"),
    "walk.v.01": ("walk", "stride", "step", "advance", "proceed"),
    "choose.v.01": ("choose", "select", "pick", "opt for"),
    "hide.v.01": ("hide", "conceal", "tuck away", "stash"),
    # Descriptive adjectives (attributive / predicative)
    "bright.s.01": ("bright", "gleaming", "radiant", "luminous", "glowing", "vivid"),
    "clever.s.02": ("clever", "astute", "sharp", "canny", "resourceful", "quick-witted"),
    "careful.a.01": ("careful", "cautious", "attentive", "vigilant", "mindful"),
    "fair.a.01": ("fair", "equitable", "balanced", "honest", "reasonable"),
    "false.a.01": ("false", "untrue", "mistaken", "fabricated", "bogus"),
    "true.a.01": ("true", "accurate", "genuine", "verified", "authentic"),
    "ancient.s.01": ("ancient", "olden", "antique", "weathered", "timeworn"),
    "quiet.a.01": ("quiet", "hushed", "still", "peaceful", "tranquil"),
    # Common concrete game/story nouns (singular)
    "clue.n.01": ("clue", "hint", "lead", "sign", "indicator"),
    "path.n.02": ("path", "passage", "corridor", "route", "walkway"),
    "room.n.01": ("room", "chamber", "hall", "parlor"),
    "bag.n.01": ("bag", "sack", "pouch", "satchel", "pack"),
}

_WN_MIT = None
_NLTK_WN = None
try:
    import wn as _wn_mit_pkg  # type: ignore

    _WN_MIT = _wn_mit_pkg
except Exception:
    _WN_MIT = None

try:
    from nltk.corpus import wordnet as _nltk_wn_pkg  # type: ignore

    _ = _nltk_wn_pkg.synsets("bright")
    _NLTK_WN = _nltk_wn_pkg
except Exception:
    _NLTK_WN = None

_SYNSET_CACHE: Dict[str, Tuple[str, ...]] = {}
_CLEAN_LEMMA_RE = re.compile(r"^[a-z][a-z -]{1,22}[a-z]$")

VocabLimitSpec = Union[str, int, float, None]


@dataclass(frozen=True)
class ThesaurusVocabBudget:
    """Active vocabulary budget gating synonym breadth by model size or explicit CLI cap."""

    mode: str
    max_total_words: int | None
    max_per_synset: int | None
    active_unique_words: int
    full_unique_words: int


_ACTIVE_MAX_PER_SYNSET: int | None = None
_ACTIVE_ALLOWED_WORDS: frozenset[str] | None = None


def active_thesaurus_backend() -> str:
    """Report which permissive lexical backend is active (`wn-mit`, `wordnet-3.1`, or `curated-wordnet`)."""
    if _WN_MIT is not None:
        return "wn-mit"
    if _NLTK_WN is not None:
        return "wordnet-3.1"
    return "curated-wordnet"


def _full_synset_synonyms_uncapped(synset_id: str) -> Tuple[str, ...]:
    """Return all sense-locked synonyms ordered from highest-frequency basic English to rarer lemmas."""
    cached = _SYNSET_CACHE.get(synset_id)
    if cached is not None:
        return cached

    merged: List[str] = list(CURATED_SYNSETS.get(synset_id, ()))

    # Probe Princeton WordNet 3.1 (`nltk.corpus.wordnet`) or MIT `wn` ordered by SemCor frequency + brevity
    if _NLTK_WN is not None and "." in synset_id:
        try:
            syn = _NLTK_WN.synset(synset_id)
            is_past_curated = bool(merged and all(w.endswith("ed") for w in merged[:2]))
            if not is_past_curated:
                scored_lemmas: List[Tuple[int, int, str]] = []
                for lem in syn.lemmas():
                    clean = lem.name().replace("_", " ").strip().lower()
                    if _CLEAN_LEMMA_RE.match(clean) and clean not in merged:
                        freq = int(lem.count()) if hasattr(lem, "count") else 0
                        scored_lemmas.append((-freq, len(clean), clean))
                for _, _, clean in sorted(scored_lemmas):
                    if clean not in merged:
                        merged.append(clean)
        except Exception:
            pass
    elif _WN_MIT is not None and "." in synset_id:
        lemma_head = synset_id.split(".", 1)[0]
        try:
            for syn in _WN_MIT.synsets(lemma_head)[:1]:
                cands = [
                    str(raw_lemma).replace("_", " ").strip().lower()
                    for raw_lemma in syn.lemmas()
                ]
                for clean in sorted(cands, key=lambda w: (len(w), w)):
                    if _CLEAN_LEMMA_RE.match(clean) and clean not in merged:
                        merged.append(clean)
        except Exception:
            pass

    if not merged:
        merged.append(synset_id.split(".", 1)[0].replace("_", " "))

    out = tuple(merged)
    _SYNSET_CACHE[synset_id] = out
    return out


def _auto_budget_for_param_count(param_count: int | None) -> Tuple[int | None, int | None]:
    """Scale `(max_total_words, max_per_synset)` smoothly with brain parameter count."""
    if param_count is None or param_count >= 500_000_000:
        return (None, None)  # 500M+ (e.g. Biggest-Lily 943M): full unbounded vocabulary
    if param_count < 15_000_000:
        return (36, 2)       # <15M (tiny / baby / toddler): basic headwords + 1 common synonym
    if param_count < 60_000_000:
        return (64, 3)       # 15M..60M (Lily-23M): high-frequency core subset
    if param_count < 160_000_000:
        return (120, 4)      # 60M..160M (Big-Lily-104M): mid-tier synonym pool
    return (220, 6)          # 160M..500M (Bigger-Lily-202M): broad pre-literary pool


def configure_thesaurus_vocab(
    limit: VocabLimitSpec = "full",
    *,
    param_count: int | None = None,
    max_per_synset: int | None = None,
) -> ThesaurusVocabBudget:
    """Configure active thesaurus vocabulary size so smaller models aren't flooded by rare synonyms.

    `limit` accepts:
      - `"full"` / `None` / `0` : Unlock 100% of available WordNet & curated synonyms (for large models).
      - `"auto"`                : Scale vocabulary breadth automatically from `param_count`.
      - `int >= 1`              : Hard cap on total unique active synonyms across all synsets
                                  (round-robin by frequency tier; every synset retains at least its rank-0 headword).
      - `float` in `(0.0, 1.0]` : Fraction of the full unique synset dictionary to unlock.
    """
    global _ACTIVE_MAX_PER_SYNSET, _ACTIVE_ALLOWED_WORDS

    all_ids = tuple(CURATED_SYNSETS.keys())
    full_pools = {sid: _full_synset_synonyms_uncapped(sid) for sid in all_ids}
    full_unique: List[str] = []
    seen_full: set[str] = set()
    max_len = max((len(v) for v in full_pools.values()), default=1)
    for tier in range(max_len):
        for sid in all_ids:
            syns = full_pools[sid]
            if tier < len(syns) and syns[tier] not in seen_full:
                seen_full.add(syns[tier])
                full_unique.append(syns[tier])
    full_total = len(full_unique)

    raw_s = str(limit).strip().lower() if isinstance(limit, str) else None
    resolved_total: int | None = None
    resolved_per_syn: int | None = max_per_synset
    mode_label = "full"

    if limit is None or raw_s in ("full", "all", "none", "0", "unlimited"):
        resolved_total = None
        mode_label = "full"
    elif raw_s == "auto":
        auto_tot, auto_per = _auto_budget_for_param_count(param_count)
        resolved_total = auto_tot
        if resolved_per_syn is None:
            resolved_per_syn = auto_per
        mode_label = f"auto({param_count or 'full'})"
    else:
        val = float(limit) if isinstance(limit, (int, float, str)) else 0.0
        if val <= 0.0:
            resolved_total = None
            mode_label = "full"
        elif isinstance(limit, float) and val < 1.0 or (raw_s is not None and "." in raw_s and val <= 1.0):
            resolved_total = max(len(all_ids), int(round(full_total * val)))
            mode_label = f"fraction({val:.2f})"
        else:
            resolved_total = int(round(val))
            mode_label = f"cap({resolved_total})"

    _ACTIVE_MAX_PER_SYNSET = (
        max(1, int(resolved_per_syn)) if resolved_per_syn is not None else None
    )

    if resolved_total is None and _ACTIVE_MAX_PER_SYNSET is None:
        _ACTIVE_ALLOWED_WORDS = None
        return ThesaurusVocabBudget(
            mode=mode_label,
            max_total_words=None,
            max_per_synset=None,
            active_unique_words=full_total,
            full_unique_words=full_total,
        )

    # Always guarantee every synset keeps its rank-0 basic English headword, then fill round-robin by frequency tier
    allowed: set[str] = set()
    cap_n = resolved_total if resolved_total is not None else full_total
    tier_cap = _ACTIVE_MAX_PER_SYNSET if _ACTIVE_MAX_PER_SYNSET is not None else max_len
    for sid in all_ids:
        allowed.add(full_pools[sid][0])
    if cap_n > len(allowed):
        for tier in range(1, tier_cap):
            for sid in all_ids:
                if len(allowed) >= cap_n:
                    break
                syns = full_pools[sid]
                if tier < len(syns):
                    allowed.add(syns[tier])
            if len(allowed) >= cap_n:
                break

    _ACTIVE_ALLOWED_WORDS = frozenset(allowed)
    return ThesaurusVocabBudget(
        mode=mode_label,
        max_total_words=resolved_total,
        max_per_synset=_ACTIVE_MAX_PER_SYNSET,
        active_unique_words=len(allowed),
        full_unique_words=full_total,
    )


def synset_synonyms(
    synset_id: str,
    *,
    max_synonyms: int | None = None,
) -> Tuple[str, ...]:
    """Return sense-locked human synonyms for `synset_id`, honoring the active vocabulary budget."""
    full = _full_synset_synonyms_uncapped(synset_id)
    out = list(full)
    if _ACTIVE_ALLOWED_WORDS is not None and synset_id in CURATED_SYNSETS:
        filtered = [w for w in out if w in _ACTIVE_ALLOWED_WORDS]
        out = filtered if filtered else [full[0]]
    eff_cap = max_synonyms if max_synonyms is not None else _ACTIVE_MAX_PER_SYNSET
    if eff_cap is not None:
        out = out[: max(1, int(eff_cap))]
    return tuple(out)


def sample_synonym(
    synset_id: str,
    rng: random.Random,
    *,
    max_synonyms: int | None = None,
) -> str:
    """Sample one sense-locked synonym from `synset_id` using `rng` within the active vocab cap."""
    choices = synset_synonyms(synset_id, max_synonyms=max_synonyms)
    return choices[rng.randrange(len(choices))]


# Safe whole-word surface diversification map (`(regex, synset_id)`) preserving capitalization:
_SURFACE_SYNSET_RULES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bbright\b"), "bright.s.01"),
    (re.compile(r"\bclever\b"), "clever.s.02"),
    (re.compile(r"\bcareful\b"), "careful.a.01"),
    (re.compile(r"\bancient\b"), "ancient.s.01"),
    (re.compile(r"\bquiet\b"), "quiet.a.01"),
    (re.compile(r"\bexamine\b"), "examine.v.02"),
)


def diversify_surface_synonyms(
    text: str,
    rng: random.Random,
    *,
    replace_prob: float = 0.45,
    protected_words: Sequence[str] = (),
    max_synonyms: int | None = None,
) -> str:
    """Randomly substitute eligible descriptive words with sense-locked WordNet synonyms.

    Never touches words in `protected_words` (e.g. taboo words, `.sel` keywords, or exact target answers),
    and obeys both `max_synonyms` and the global `configure_thesaurus_vocab(...)` budget.
    """
    if not text or replace_prob <= 0.0:
        return text
    protected = {w.lower() for w in protected_words}
    out = text
    for pat, syn_id in _SURFACE_SYNSET_RULES:
        head = syn_id.split(".", 1)[0]
        if head in protected:
            continue
        if pat.search(out) and rng.random() < replace_prob:
            rep = sample_synonym(syn_id, rng, max_synonyms=max_synonyms)
            out = pat.sub(rep, out, count=1)
    return out
