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
from pathlib import Path
import random
import re
from typing import Dict, FrozenSet, List, Sequence, Tuple, Union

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


# ---------------------------------------------------------------------------
# System Dictionary (`/usr/share/dict`) + Princeton WordNet 3.1 Lexical Pools
# ---------------------------------------------------------------------------

_SYS_DICT_CACHE: FrozenSet[str] | None = None
_SYS_CONN_CACHE: FrozenSet[str] | None = None
_WN_SYN_ANT_CACHE: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, str], ...] | None = None
_WN_POS_POOLS_CACHE: Dict[str, Tuple[str, ...]] | None = None
_WN_CONCRETE_NOUNS_CACHE: Tuple[str, ...] | None = None
_WN_REV_DICT_CACHE: Tuple[Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...]], ...] | None = None

_FALLBACK_CONNECTIVES: Tuple[str, ...] = (
    "the", "a", "an", "and", "or", "but", "while", "until", "after", "before", "near", "beside",
    "across", "inside", "around", "from", "into", "over", "under", "with", "without", "to", "of",
    "in", "on", "at", "by", "for", "through", "between", "among", "during", "toward", "against",
)

_CORE_SYN_ANT_FALLBACK: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, str], ...] = (
    ("happy", ("joyful", "glad", "cheerful", "merry"), ("sad", "gloomy", "unhappy", "sorrowful"), "adjective", "feeling pleasure and enjoyment"),
    ("brave", ("bold", "courageous", "fearless", "daring"), ("timid", "afraid", "cowardly", "fearful"), "adjective", "ready to face danger or difficulty with courage"),
    ("bright", ("shining", "glowing", "radiant", "luminous"), ("dark", "dim", "dull", "shadowy"), "adjective", "emitting or reflecting strong light"),
    ("quick", ("fast", "swift", "rapid", "brisk"), ("slow", "sluggish", "gradual", "unhurried"), "adjective", "moving or acting with high speed"),
    ("quiet", ("silent", "calm", "hushed", "peaceful"), ("loud", "noisy", "booming", "rowdy"), "adjective", "free of loud noise or commotion"),
    ("warm", ("cozy", "toasty", "mild", "pleasant"), ("cold", "chilly", "freezing", "icy"), "adjective", "having a comfortable moderate heat"),
    ("tiny", ("small", "little", "miniature", "petite"), ("huge", "giant", "enormous", "vast"), "adjective", "very small in size"),
    ("clean", ("spotless", "tidy", "pure", "neat"), ("dirty", "messy", "muddy", "filthy"), "adjective", "free from dirt or marks"),
    ("gentle", ("soft", "kind", "tender", "mild"), ("harsh", "rough", "fierce", "stern"), "adjective", "mild and kind in manner"),
    ("safe", ("secure", "protected", "guarded", "harmless"), ("dangerous", "unsafe", "risky", "perilous"), "adjective", "protected from harm or danger"),
    ("ancient", ("old", "aged", "historic", "antique"), ("modern", "new", "recent", "fresh"), "adjective", "belonging to the very distant past"),
    ("begin", ("start", "commence", "launch", "initiate"), ("finish", "end", "stop", "conclude"), "verb", "take the first step in an action"),
    ("gather", ("collect", "assemble", "accumulate", "group"), ("scatter", "spread", "disperse", "separate"), "verb", "bring things together into one place"),
    ("build", ("construct", "create", "assemble", "craft"), ("destroy", "wreck", "demolish", "ruin"), "verb", "make by putting parts or materials together"),
    ("polite", ("courteous", "respectful", "gracious", "civil"), ("rude", "impolite", "disrespectful", "blunt"), "adjective", "showing good manners toward others"),
    ("wise", ("clever", "astute", "sensible", "thoughtful"), ("foolish", "unwise", "reckless", "silly"), "adjective", "having good judgment and knowledge"),
    ("generous", ("giving", "helpful", "charitable", "kind"), ("selfish", "greedy", "stingy", "miserly"), "adjective", "willing to give and share freely"),
    ("calm", ("peaceful", "serene", "tranquil", "steady"), ("stormy", "turbulent", "anxious", "restless"), "adjective", "not agitated or disturbed"),
    ("honest", ("truthful", "sincere", "fair", "genuine"), ("dishonest", "false", "deceitful", "untruthful"), "adjective", "free of deceit and untruthfulness"),
    ("victory", ("triumph", "win", "success", "conquest"), ("defeat", "loss", "failure", "setback"), "noun", "an act of defeating an opponent in a game"),
    ("friend", ("ally", "companion", "partner", "pal"), ("enemy", "rival", "foe", "opponent"), "noun", "a person bound to another by affection or trust"),
    ("climb", ("ascend", "rise", "scale", "mount"), ("descend", "drop", "fall", "sink"), "verb", "go upward along stairs, a slope, or a peak"),
)


def system_dictionary_words() -> FrozenSet[str]:
    """Load lowercase alphabetic headwords from `/usr/share/dict/words` (or `/usr/share/dict/web2`)."""
    global _SYS_DICT_CACHE
    if _SYS_DICT_CACHE is not None:
        return _SYS_DICT_CACHE
    words: set[str] = set()
    for cand in (Path("/usr/share/dict/words"), Path("/usr/share/dict/web2"), Path("/usr/dict/words")):
        if cand.is_file():
            try:
                with cand.open("r", encoding="utf-8", errors="ignore") as fh:
                    for ln in fh:
                        w = ln.strip()
                        if 3 <= len(w) <= 14 and w.isalpha() and w.islower():
                            words.add(w)
                if words:
                    break
            except Exception:
                pass
    for tup in CURATED_SYNSETS.values():
        for w in tup:
            if w.isalpha() and w.islower():
                words.add(w)
    for hw, s_t, a_t, _, _ in _CORE_SYN_ANT_FALLBACK:
        words.add(hw)
        words.update(s_t)
        words.update(a_t)
    _SYS_DICT_CACHE = frozenset(words)
    return _SYS_DICT_CACHE


def system_connective_words() -> FrozenSet[str]:
    """Load closed-class English function/connective words from `/usr/share/dict/connectives` + determiners."""
    global _SYS_CONN_CACHE
    if _SYS_CONN_CACHE is not None:
        return _SYS_CONN_CACHE
    conn: set[str] = set(_FALLBACK_CONNECTIVES)
    p = Path("/usr/share/dict/connectives")
    if p.is_file():
        try:
            for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                w = ln.strip().lower()
                if w and w.isalpha():
                    conn.add(w)
        except Exception:
            pass
    _SYS_CONN_CACHE = frozenset(conn)
    return _SYS_CONN_CACHE


def wordnet_synonym_antonym_entries(
    *,
    max_entries: int = 900,
    exclude_words: Sequence[str] = ("sturdy", "fragile"),
) -> Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, str], ...]:
    """Harvest `(headword, synonyms, antonyms, pos_label, gloss)` from Princeton WordNet 3.1 + Dictionary."""
    global _WN_SYN_ANT_CACHE
    if _WN_SYN_ANT_CACHE is None:
        sys_dict = system_dictionary_words()
        pos_map = {"a": "adjective", "s": "adjective", "v": "verb", "n": "noun", "r": "adverb"}
        entries: List[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, str]] = list(_CORE_SYN_ANT_FALLBACK)
        seen_hw: set[str] = {e[0] for e in entries}
        if _NLTK_WN is not None:
            for syn in _NLTK_WN.all_synsets():
                p_lbl = pos_map.get(syn.pos())
                if not p_lbl:
                    continue
                defn = syn.definition().strip()
                if len(defn) < 10 or len(defn) > 110 or ";" in defn:
                    continue
                lemmas = syn.lemmas()
                for lem in lemmas:
                    hw = lem.name().lower()
                    if (
                        hw in seen_hw
                        or not hw.isalpha()
                        or not (3 <= len(hw) <= 11)
                        or (sys_dict and hw not in sys_dict)
                    ):
                        continue
                    ants: List[str] = []
                    for ant_lem in lem.antonyms():
                        aw = ant_lem.name().lower()
                        if aw.isalpha() and 3 <= len(aw) <= 12 and aw != hw and (not sys_dict or aw in sys_dict):
                            if aw not in ants:
                                ants.append(aw)
                        for co_ant in ant_lem.synset().lemmas():
                            caw = co_ant.name().lower()
                            if caw.isalpha() and 3 <= len(caw) <= 12 and caw != hw and caw not in ants and (not sys_dict or caw in sys_dict):
                                ants.append(caw)
                    if not ants:
                        continue
                    syns: List[str] = []
                    for s_lem in lemmas:
                        sw = s_lem.name().lower()
                        if sw != hw and sw.isalpha() and 3 <= len(sw) <= 12 and sw not in ants and (not sys_dict or sw in sys_dict):
                            if sw not in syns:
                                syns.append(sw)
                    if not syns:
                        for sim_syn in syn.similar_tos()[:3]:
                            for s_lem in sim_syn.lemmas():
                                sw = s_lem.name().lower()
                                if sw != hw and sw.isalpha() and 3 <= len(sw) <= 12 and sw not in ants and (not sys_dict or sw in sys_dict):
                                    if sw not in syns:
                                        syns.append(sw)
                    if syns and ants:
                        seen_hw.add(hw)
                        entries.append((hw, tuple(syns[:6]), tuple(ants[:6]), p_lbl, defn))
                        if len(entries) >= 260:
                            break
                if len(entries) >= 260:
                    break
        _WN_SYN_ANT_CACHE = tuple(entries)

    excl = {w.lower() for w in exclude_words}
    filtered = [
        e for e in _WN_SYN_ANT_CACHE
        if e[0] not in excl and not (excl & set(e[1])) and not (excl & set(e[2]))
    ]
    return tuple(filtered[:max_entries])


def wordnet_monosemous_pos_pools() -> Dict[str, Tuple[str, ...]]:
    """Build strictly single-POS plural nouns, adjectives, `-ly` adverbs, and `-ed` verbs from WordNet + Dictionary."""
    global _WN_POS_POOLS_CACHE
    if _WN_POS_POOLS_CACHE is not None:
        return _WN_POS_POOLS_CACHE

    sys_dict = system_dictionary_words()
    conns = system_connective_words()
    adjs: List[str] = ["bright", "quiet", "wooden", "gentle", "mossy", "golden", "snowy", "sunny", "polished", "ancient"]
    nouns: List[str] = ["lanterns", "sparrows", "sailors", "harbors", "forests", "compasses", "rowboats", "bakers", "apples", "meadows", "gardens", "telescopes"]
    advs: List[str] = ["softly", "quickly", "calmly", "carefully", "quietly", "gladly", "safely", "eagerly", "steadily", "neatly", "briskly", "smoothly"]
    verbs: List[str] = ["illuminated", "crossed", "carried", "explored", "guarded", "gathered", "admired", "followed", "repaired", "entered", "observed", "opened"]

    if _NLTK_WN is not None:
        adj_set, noun_set, adv_set, verb_set = set(adjs), set(nouns), set(advs), set(verbs)
        for syn in _NLTK_WN.all_synsets():
            for lem in syn.lemmas():
                w = lem.name().lower()
                if not w.isalpha() or w in conns or not (4 <= len(w) <= 10) or (sys_dict and w not in sys_dict):
                    continue
                if len(adjs) < 180 and syn.pos() in ("a", "s") and not w.endswith(("ly", "ed", "ing", "s")):
                    all_pos = {s.pos() for s in _NLTK_WN.synsets(w)}
                    if all_pos <= {"a", "s"} and w not in adj_set and w not in ("sturdy", "fragile", "misty"):
                        adj_set.add(w)
                        adjs.append(w)
                elif len(advs) < 160 and syn.pos() == "r" and w.endswith("ly") and len(w) >= 5:
                    all_pos = {s.pos() for s in _NLTK_WN.synsets(w)}
                    if all_pos == {"r"} and w not in adv_set:
                        adv_set.add(w)
                        advs.append(w)
                elif len(nouns) < 200 and syn.pos() == "n" and not w.endswith(("s", "x", "z", "ch", "sh", "y", "ly", "ed", "ing")):
                    lex = syn.lexname()
                    if lex in ("noun.artifact", "noun.animal", "noun.plant", "noun.object", "noun.food"):
                        pl = w + "s"
                        if (not sys_dict or pl in sys_dict) and pl not in noun_set and not _NLTK_WN.synsets(pl, pos="v"):
                            all_pos = {s.pos() for s in _NLTK_WN.synsets(w)}
                            if all_pos == {"n"} and pl not in ("owls", "cliffs"):
                                noun_set.add(pl)
                                nouns.append(pl)
                elif len(verbs) < 160 and syn.pos() == "v" and not w.endswith(("e", "y", "s", "ed", "ing")):
                    past = w + "ed"
                    if (not sys_dict or past in sys_dict) and past not in verb_set:
                        past_adj = _NLTK_WN.synsets(past, pos="a") + _NLTK_WN.synsets(past, pos="s")
                        if not past_adj:
                            verb_set.add(past)
                            verbs.append(past)
            if len(adjs) >= 180 and len(advs) >= 160 and len(nouns) >= 200 and len(verbs) >= 160:
                break

    _WN_POS_POOLS_CACHE = {
        "adjectives": tuple(adjs),
        "nouns": tuple(nouns),
        "adverbs": tuple(advs),
        "verbs": tuple(verbs),
    }
    return _WN_POS_POOLS_CACHE


def wordnet_concrete_seed_nouns(*, max_words: int = 320) -> Tuple[str, ...]:
    """Return concrete physical/nature singular English nouns verified in WordNet + `/usr/share/dict/words`."""
    global _WN_CONCRETE_NOUNS_CACHE
    if _WN_CONCRETE_NOUNS_CACHE is not None:
        return _WN_CONCRETE_NOUNS_CACHE[:max_words]
    sys_dict = system_dictionary_words()
    seeds: List[str] = [
        "lantern", "harbor", "sparrow", "compass", "clock", "garden", "rowboat", "bridge",
        "telescope", "orchard", "meadow", "violin", "lighthouse", "notebook", "waterfall",
        "kettle", "ribbon", "crystal", "bicycle", "fireplace", "sailboat", "apple", "candle",
        "forest", "rabbit", "basket", "blanket", "window", "kitchen", "butterfly", "mountain",
        "river", "feather", "acorn", "teacup", "pillow", "wagon", "pumpkin", "marble",
        "squirrel", "turtle", "robin", "daisy", "pebble", "seashell", "cookie", "mitten",
        "umbrella", "fountain", "pathway", "cottage", "windmill", "pond",
    ]
    seen = set(seeds)
    if _NLTK_WN is not None:
        for syn in _NLTK_WN.all_synsets("n"):
            if syn.lexname() not in ("noun.artifact", "noun.animal", "noun.plant", "noun.object", "noun.food"):
                continue
            for lem in syn.lemmas()[:2]:
                w = lem.name().lower()
                if (
                    w not in seen
                    and w.isalpha()
                    and 4 <= len(w) <= 10
                    and (not sys_dict or w in sys_dict)
                    and {s.pos() for s in _NLTK_WN.synsets(w)} == {"n"}
                ):
                    seen.add(w)
                    seeds.append(w)
                    if len(seeds) >= 360:
                        break
            if len(seeds) >= 360:
                break
    _WN_CONCRETE_NOUNS_CACHE = tuple(seeds)
    return _WN_CONCRETE_NOUNS_CACHE[:max_words]


_CORE_REV_DICT_FALLBACK: Tuple[Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    ("lantern", "noun", "a portable lamp with a protective case and a handle for carrying light outdoors", ("lamp", "beacon", "torch", "light"), ("darkness",)),
    ("compass", "noun", "a navigation instrument with a magnetized needle that points toward magnetic north", ("navigator", "direction-finder"), ()),
    ("harbor", "noun", "a sheltered port along a coast where ships and boats can dock safely out of storms", ("port", "haven", "anchorage", "marina"), ()),
    ("telescope", "noun", "an optical instrument with lenses or mirrors that makes distant stars and planets appear closer", ("spyglass", "scope"), ()),
    ("brave", "adjective", "ready to face danger, difficulty, or challenge with steady courage", ("bold", "courageous", "fearless", "daring", "valiant"), ("timid", "cowardly", "afraid", "fearful")),
    ("ancient", "adjective", "belonging to a very distant historical past long ago", ("old", "olden", "antique", "archaic", "aged"), ("modern", "new", "recent")),
    ("generous", "adjective", "willing to give, help, and share freely with others", ("giving", "charitable", "bountiful", "unselfish", "helpful"), ("selfish", "stingy", "greedy")),
    ("gather", "verb", "bring scattered things or people together into one group or place", ("collect", "assemble", "accumulate", "rally"), ("scatter", "disperse", "spread")),
    ("whisper", "verb", "speak very softly using breath without vibrating the vocal cords", ("murmur", "mutter", "breathe"), ("shout", "yell", "roar")),
    ("meadow", "noun", "an open field of grass and wildflowers often beside hills or streams", ("pasture", "grassland", "field", "lea"), ()),
    ("bridge", "noun", "a structure built across a river, valley, or road so people and vehicles can cross over", ("span", "overpass", "viaduct", "footbridge"), ()),
    ("fragile", "adjective", "delicate and easily broken, cracked, or damaged if dropped", ("delicate", "brittle", "breakable", "frail"), ("sturdy", "durable", "tough", "strong")),
)


def wordnet_reverse_dictionary_entries(
    *,
    max_entries: int = 360,
    exclude_words: Sequence[str] = ("fragile", "observatory"),
) -> Tuple[Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...]], ...]:
    """Return `(headword, pos_label, clean_definition, thesaurus_synonyms, antonyms)` from WordNet 3.1 + Dictionary.

    Strictly ensures `clean_definition` never contains `headword` (or its >=4-char morphological prefix)
    so reverse-dictionary puzzles never leak the answer inside the clue!
    """
    global _WN_REV_DICT_CACHE
    if _WN_REV_DICT_CACHE is None:
        sys_dict = system_dictionary_words()
        pos_map = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective"}
        entries: List[Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...]]] = list(_CORE_REV_DICT_FALLBACK)
        seen_hw: set[str] = {e[0] for e in entries}
        if _NLTK_WN is not None:
            for syn in _NLTK_WN.all_synsets():
                p_lbl = pos_map.get(syn.pos())
                if not p_lbl:
                    continue
                if syn.pos() == "n" and syn.lexname() not in (
                    "noun.artifact", "noun.animal", "noun.plant", "noun.object",
                    "noun.food", "noun.phenomenon", "noun.location", "noun.communication",
                ):
                    continue
                defn = " ".join(syn.definition().strip().split())
                if not (18 <= len(defn) <= 115) or ";" in defn or "(" in defn:
                    continue
                defn_low = defn.lower()
                lemmas = syn.lemmas()
                for lem in lemmas[:2]:
                    hw = lem.name().lower()
                    if (
                        hw in seen_hw
                        or not hw.isalpha()
                        or not (4 <= len(hw) <= 11)
                        or (sys_dict and hw not in sys_dict)
                    ):
                        continue
                    stem = hw[: max(4, len(hw) - 2)]
                    if hw in defn_low or re.search(rf"\b{re.escape(stem)}", defn_low):
                        continue
                    syns: List[str] = []
                    ants: List[str] = []
                    for s_lem in lemmas:
                        sw = s_lem.name().lower()
                        if sw != hw and sw.isalpha() and 3 <= len(sw) <= 13 and (not sys_dict or sw in sys_dict):
                            if sw not in syns and sw not in defn_low:
                                syns.append(sw)
                        for al in s_lem.antonyms():
                            aw = al.name().lower()
                            if aw.isalpha() and aw != hw and aw not in ants and (not sys_dict or aw in sys_dict):
                                ants.append(aw)
                    for sim_s in (syn.similar_tos()[:2] if syn.pos() in ("a", "s") else syn.hypernyms()[:1]):
                        if syn.pos() in ("a", "s"):
                            for s_lem in sim_s.lemmas():
                                sw = s_lem.name().lower()
                                if sw != hw and sw.isalpha() and 3 <= len(sw) <= 13 and sw not in syns and sw not in ants and sw not in defn_low and (not sys_dict or sw in sys_dict):
                                    syns.append(sw)
                    for cur_id, cur_tup in CURATED_SYNSETS.items():
                        if hw in cur_tup:
                            for cw in cur_tup:
                                if cw != hw and cw.isalpha() and cw not in syns and cw not in defn_low:
                                    syns.append(cw)
                    seen_hw.add(hw)
                    entries.append((hw, p_lbl, defn, tuple(syns[:8]), tuple(ants[:6])))
                    if len(entries) >= 380:
                        break
                if len(entries) >= 380:
                    break
        _WN_REV_DICT_CACHE = tuple(entries)

    excl = {w.lower() for w in exclude_words}
    filtered = [e for e in _WN_REV_DICT_CACHE if e[0] not in excl and not (excl & set(e[3]))]
    return tuple(filtered[:max_entries])
