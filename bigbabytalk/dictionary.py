"""Encapsulated English Dictionary Wrapper for `bigbabytalk`.

Wraps all system dictionary reads (`/usr/share/dict/words`, `/usr/share/dict/web2`,
`/usr/share/dict/connectives`) together with modern supplemental English words
(such as `"goodbye"`, `"okay"`, `"hello"`, `"online"`, etc. omitted from 1934 `web2`),
curated WordNet lemmas, and optional runtime additions.
"""
from __future__ import annotations

from pathlib import Path
from typing import FrozenSet, Iterable, Sequence, Set, Tuple

SYSTEM_DICTIONARY_PATHS: Tuple[Path, ...] = (
    Path("/usr/share/dict/words"),
    Path("/usr/share/dict/web2"),
    Path("/usr/dict/words"),
)

SYSTEM_CONNECTIVES_PATHS: Tuple[Path, ...] = (
    Path("/usr/share/dict/connectives"),
)

SUPPLEMENTAL_DICTIONARY_WORDS: Tuple[str, ...] = (
    "goodbye", "goodbyes", "goodnight", "goodnights", "hello", "hellos", "hi", "hey",
    "bye", "byes", "okay", "ok", "yeah", "yep", "nope", "yay", "hooray", "whoops",
    "oops", "aha", "hmm", "mhm", "uh", "um", "online", "offline", "website", "websites",
    "webpage", "webpages", "email", "emails", "feedback", "dataset", "datasets",
    "chatbot", "chatbots", "app", "apps", "laptop", "laptops", "smartphone", "smartphones",
    "internet", "wifi", "math", "maths", "mom", "moms", "dad", "dads", "grandma",
    "grandmas", "grandpa", "grandpas", "kiddo", "kids", "pizza", "pizzas", "pasta",
    "taco", "tacos", "veggie", "veggies", "fridge", "tv", "undo", "redo", "login",
    "logout", "signup", "setup", "setups", "update", "updates", "updated", "updating",
    "upgrade", "upgrades", "upgraded", "reset", "resets", "resetting", "replay", "replays",
    "multiplayer", "scoreboard", "scoreboards", "leaderboard", "leaderboards", "playoff",
    "playoffs", "rematch", "tiebreaker", "checkmate", "stalemate", "castling", "enpassant",
    "weekend", "weekends", "bedtime", "storytime", "playtime", "daytime", "nighttime",
    "lunchtime", "dinnertime", "teammate", "teammates", "classmate", "classmates",
    "playmate", "playmates", "roommate", "roommates", "backyard", "treehouse", "boathouse",
    "lighthouse", "clocktower", "campsite", "campfire", "backpack", "backpacks",
    "notebook", "notebooks", "storybook", "storybooks", "crossword", "crosswords",
    "flashcard", "flashcards", "bookmark", "bookmarks",
)


class EnglishDictionary:
    """Centralized wrapper around OS word lists and supplemental English vocabulary."""

    def __init__(self) -> None:
        self._headwords_cache: FrozenSet[str] | None = None
        self._full_words_cache: FrozenSet[str] | None = None
        self._connectives_cache: FrozenSet[str] | None = None
        self._extras: Set[str] = set(SUPPLEMENTAL_DICTIONARY_WORDS)

    def add_words(self, words: Iterable[str]) -> None:
        changed = False
        for raw in words:
            w = str(raw or "").strip().lower()
            if w and w not in self._extras:
                self._extras.add(w)
                changed = True
        if changed:
            self._headwords_cache = None
            self._full_words_cache = None

    def supplemental_words(self) -> FrozenSet[str]:
        return frozenset(self._extras)

    def headwords(self, *, extra_seed_words: Iterable[str] = ()) -> FrozenSet[str]:
        if extra_seed_words:
            self.add_words(extra_seed_words)
        if self._headwords_cache is not None:
            return self._headwords_cache
        words: Set[str] = {w for w in self._extras if w.isalpha() and w.islower()}
        for cand in SYSTEM_DICTIONARY_PATHS:
            if cand.is_file():
                try:
                    with cand.open("r", encoding="utf-8", errors="ignore") as fh:
                        for ln in fh:
                            w = ln.strip()
                            if 3 <= len(w) <= 14 and w.isalpha() and w.islower():
                                words.add(w)
                    if len(words) > len(self._extras):
                        break
                except Exception:
                    pass
        self._headwords_cache = frozenset(words)
        return self._headwords_cache

    def all_lowercase_words(self, *, fallback_words: Iterable[str] = ()) -> FrozenSet[str]:
        if self._full_words_cache is None:
            words: Set[str] = set(self._extras)
            for cand in (*SYSTEM_DICTIONARY_PATHS, *SYSTEM_CONNECTIVES_PATHS):
                if cand.is_file():
                    try:
                        with cand.open("r", encoding="utf-8", errors="ignore") as fh:
                            for ln in fh:
                                w = ln.strip().lower()
                                if w:
                                    words.add(w)
                    except Exception:
                        pass
            self._full_words_cache = frozenset(words)
        if fallback_words:
            extra = {str(w).strip().lower() for w in fallback_words if str(w).strip()}
            if not extra.issubset(self._full_words_cache):
                return self._full_words_cache | frozenset(extra)
        return self._full_words_cache

    def connectives(self, *, fallback_connectives: Sequence[str] = ()) -> FrozenSet[str]:
        if self._connectives_cache is None:
            conn: Set[str] = {w.strip().lower() for w in fallback_connectives if w.strip()}
            for p in SYSTEM_CONNECTIVES_PATHS:
                if p.is_file():
                    try:
                        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                            w = ln.strip().lower()
                            if w and w.isalpha():
                                conn.add(w)
                    except Exception:
                        pass
            self._connectives_cache = frozenset(conn)
        elif fallback_connectives:
            missing = {w.strip().lower() for w in fallback_connectives if w.strip()} - self._connectives_cache
            if missing:
                self._connectives_cache = self._connectives_cache | frozenset(missing)
        return self._connectives_cache

    def is_valid_word(self, word: str) -> bool:
        w = str(word or "").strip("'").strip().lower()
        if not w:
            return False
        if w.isdigit():
            return True
        all_w = self.all_lowercase_words()
        if w in all_w:
            return True
        if w.isalpha() and (
            (w.endswith("s") and len(w) > 2 and w[:-1] in all_w)
            or (w.endswith("es") and len(w) > 3 and (w[:-2] in all_w or w[:-1] in all_w))
            or (w.endswith("ies") and len(w) > 4 and (w[:-3] + "y") in all_w)
            or (w.endswith("ed") and len(w) > 3 and (w[:-2] in all_w or w[:-1] in all_w))
            or (w.endswith("ing") and len(w) > 4 and (w[:-3] in all_w or (w[:-3] + "e") in all_w))
            or (w.endswith("ly") and len(w) > 3 and w[:-2] in all_w)
        ):
            return True
        return False


english_dictionary = EnglishDictionary()


def get_english_dictionary() -> EnglishDictionary:
    return english_dictionary


def add_dictionary_words(words: Iterable[str]) -> None:
    english_dictionary.add_words(words)


def is_valid_english_word(word: str) -> bool:
    return english_dictionary.is_valid_word(word)
