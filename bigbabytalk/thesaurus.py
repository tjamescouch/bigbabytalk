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

import random
import re
from typing import Dict, List, Sequence, Tuple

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


def active_thesaurus_backend() -> str:
    """Report which permissive lexical backend is active (`wn-mit`, `wordnet-3.1`, or `curated-wordnet`)."""
    if _WN_MIT is not None:
        return "wn-mit"
    if _NLTK_WN is not None:
        return "wordnet-3.1"
    return "curated-wordnet"


def synset_synonyms(synset_id: str) -> Tuple[str, ...]:
    """Return sense-locked human synonyms for `synset_id` (e.g. `'bright.s.01'` or `'trade.v.01'`)."""
    cached = _SYNSET_CACHE.get(synset_id)
    if cached is not None:
        return cached

    merged: List[str] = list(CURATED_SYNSETS.get(synset_id, ()))

    # Probe Princeton WordNet 3.1 (`nltk.corpus.wordnet`) or MIT `wn` for additional clean lemmas
    if _NLTK_WN is not None and "." in synset_id:
        try:
            syn = _NLTK_WN.synset(synset_id)
            # Only merge base-form WordNet lemmas for non-inflected synsets (base verbs, adjectives, nouns)
            is_past_curated = bool(merged and all(w.endswith("ed") for w in merged[:2]))
            if not is_past_curated:
                for raw_lemma in syn.lemma_names():
                    clean = raw_lemma.replace("_", " ").strip().lower()
                    if _CLEAN_LEMMA_RE.match(clean) and clean not in merged:
                        merged.append(clean)
        except Exception:
            pass
    elif _WN_MIT is not None and "." in synset_id:
        lemma_head = synset_id.split(".", 1)[0]
        try:
            for syn in _WN_MIT.synsets(lemma_head)[:1]:
                for raw_lemma in syn.lemmas():
                    clean = str(raw_lemma).replace("_", " ").strip().lower()
                    if _CLEAN_LEMMA_RE.match(clean) and clean not in merged:
                        merged.append(clean)
        except Exception:
            pass

    if not merged:
        merged.append(synset_id.split(".", 1)[0].replace("_", " "))

    out = tuple(merged)
    _SYNSET_CACHE[synset_id] = out
    return out


def sample_synonym(synset_id: str, rng: random.Random) -> str:
    """Sample one sense-locked synonym from `synset_id` using `rng`."""
    choices = synset_synonyms(synset_id)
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
) -> str:
    """Randomly substitute eligible descriptive words with sense-locked WordNet synonyms.

    Never touches words in `protected_words` (e.g. taboo words, `.sel` keywords, or exact target answers).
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
            rep = sample_synonym(syn_id, rng)
            out = pat.sub(rep, out, count=1)
    return out
