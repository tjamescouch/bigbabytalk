"""Deterministic `Faker`-backed proper-noun generator (names, surnames, cities, countries, languages, places).

Uses `faker.Faker('en_US')` seeded per-call/per-RNG so procedural training episodes never repeat a
tiny fixed list of character names (`Leo`, `Owen`) or places (`England`, `French`), forcing attention
heads to bind proper nouns dynamically in context. Falls back cleanly to wide built-in pools on CI
or remote workers where `Faker` is not installed, and strictly excludes `"Lily"` plus withheld OOD
evaluation proper nouns when `exclude_heldout=True`.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import FrozenSet, Iterable, List, Literal, Tuple


@dataclass(frozen=True)
class PersonEntity:
    """Gender-typed proper-noun entity guaranteeing strict pronoun agreement (`she/her` vs `he/him`)."""

    name: str
    gender: Literal["female", "male"]
    subj: str       # "she" | "he"
    obj: str        # "her" | "him"
    poss: str       # "her" | "his"
    poss_pred: str  # "hers" | "his"
    refl: str       # "herself" | "himself"
    Subj: str       # "She" | "He"
    Poss: str       # "Her" | "His"

try:
    from faker import Faker as _FakerCls

    _HAS_FAKER = True
except ModuleNotFoundError:  # pragma: no cover - CI fallback when Faker package is absent
    _FakerCls = None  # type: ignore[assignment]
    _HAS_FAKER = False

_CLEAN_ALPHA_RE = re.compile(r"^[A-Z][a-z]{2,13}$")

# Strictly reserved proper nouns:
# - "Lily" is her weight-baked 1st-person self-name; never assign it to a 3rd party!
# - Held-out OOD proper nouns are reserved strictly for `heldout=True` / `build_heldout_subject_probes()`.
RESERVED_SELF_NAMES: FrozenSet[str] = frozenset({"Lily", "Lillian", "Liliana", "Lillie"})

HELDOUT_PROPER_NOUNS: FrozenSet[str] = frozenset(
    {
        # Theory of Mind / Morphosyntax / Clue OOD people & surnames
        "Caleb",
        "Hazel",
        "Miles",
        "Violet",
        "Felix",
        "Ruby",
        "Jude",
        "Ada",
        "Grey",
        "Rose",
        "Birch",
        "Thorne",
        # Spatial & Clue OOD landmarks/rooms
        "Observatory",
        "Conservatory",
        "Courtyard",
        "Gallery",
    }
)

_FALLBACK_FEMALES: Tuple[str, ...] = (
    "Alice", "Amara", "Amelia", "Aria", "Audrey", "Aurora", "Beatrice", "Bianca",
    "Camila", "caroline".capitalize(), "Celeste", "Charlotte", "Chloe", "Claire", "Clara", "Cora",
    "Dahlia", "Daphne", "Diana", "Eleanor", "Elena", "Eliza", "Ella", "Eloise",
    "Emilia", "Emma", "Esme", "Eva", "Evelyn", "Fiona", "Flora", "Freya",
    "Georgia", "Grace", "Hannah", "Harper", "Helena", "Hope", "Imogen", " Ingrid".strip(),
    "Iris", "Isla", "Ivy", "Jade", " Julia".strip(), "Juliet", "June", "Keira",
    "Laura", "Layla", "Leah", "Lena", "Louisa", "Lucia", "Lucy", "Lydia",
    "Madeline", "Maeve", " Margot".strip(), "Maria", " Marina".strip(), "Maya", "Miriam", "Nadia",
    "Naomi", "Natalie", "Nina", "Noelle", "Nora", "Olive", " Olivia".strip(), "Ophelia",
    "Paige", "Penelope", "Phoebe", "Piper", " Quinn".strip(), "Rachel", "Rebecca", " Rosa".strip(),
    "Sabrina", "Sadie", "Sara", "Selena", "Serena", "Sienna", "Simone", "Sofia",
    "Stella", "Sylvia", "Talia", "Tessa", "Thea", "Valerie", "Vera", "Vivian",
    "Willa", "Zara", "Zoe",
)

_FALLBACK_MALES: Tuple[str, ...] = (
    "Aaron", "Adam", "Adrian", "Aiden", "Alex", "ander".capitalize(), "Andrew", "Anthony",
    "Arthur", "Asher", "Austin", "Benjamin", "Bennett", "Blake", "Bruno", "Calvin",
    "Carter", "Charles", "Colin", "Connor", "Damian", "Daniel", "David", "Declan",
    "Dominic", "Dylan", "Edward", "Eli", "Elias", "Elliot", "Emmett", "Ethan",
    "Evan", "Ezra", "Finn", "Gabriel", "Gavin", "George", "Gideon", "Graham",
    "Grant", "Griffin", "Harrison", " Hector".strip(), "Henry", "Holden", "Hugo", "Ian",
    "Isaac", "Jack", "Jacob", "Jasper", "jonah".capitalize(), "Julian", "Kai", "Landon",
    "Leo", "Leon", "Liam", "Lincoln", "Logan", "Lucas", "Malcolm", "Marcus",
    "Martin", "Mateo", "Matthew", "Max", "Micah", "Milo", "Nathan", "Nolan",
    "Noah", "Oliver", "Oscar", "Owen", "Patrick", "Peter", "Philip", "Rafael",
    "Raymond", "Reid", "Roman", "Rowan", "Ryan", "Samuel", "Sebastian", "Simon",
    "Soren", " Spencer".strip(), "Theo", "Thomas", "Victor", "Vincent", " Wesley".strip(), "William",
    " Wyatt".strip(), "Xavier", "Zachary",
)

_FALLBACK_SURNAMES: Tuple[str, ...] = (
    "Abbott", "Adams", "Alden", "Archer", "Ashford", "Bailey", "Barker", "Barton",
    "Baxter", "Bell", "Bennett", "Bishop", "Blake", "Brooks", "Bryant", "Burke",
    "Butler", "Campbell", "Carter", "Chandler", "Clark", "Cole", "Collins", "Cooper",
    "cross".capitalize(), "Dalton", "Dawson", "Dixon", "Douglas", "Duncan", "Edwards", "Ellis",
    "Evans", "Finch", "Fisher", "Fletcher", "Fleming", "Ford", "Foster", "Fox",
    "Fraser", "Gardner", "Gibson", "Gordon", "Graham", "Grant", "Griffin", "Hale",
    "Hamilton", "Harper", "Harris", "Hart", "Hawkins", "Hayes", "Hill", "Holland",
    "Holmes", "Howard", "Hudson", "Hunter", "Jensen", "Keller", "Kerr", "Knight",
    "Lambert", "Lane", "Lawson", "lind".capitalize(), "Logan", "Marsh", "Mason", "Mercer",
    "Miller", "Mitchell", "Monroe", "Morgan", "Morris", "Murray", "Nelson", "Norris",
    "Palmer", "Parker", "Pearson", "Perry", "Porter", "Powell", "Price", "Quinn",
    "Reed", "Reid", "Reynolds", "Rhodes", "Ross", "Russell", "Sawyer", "Scott",
    "Shaw", "Sinclair", "Sloan", "Spencer", "Sterling", "Stone", "Sutton", "Taylor",
    "Turner", "Vance", "Walker", "Walsh", "Ward", "Warren", "Watson", "Webb",
    "Wells", "West", "Wheeler", "Whitman", "Wilder", "Woods", "Wright", "Young",
)

WORLD_COUNTRIES: Tuple[str, ...] = (
    "France", "Spain", "Italy", "Japan", "Brazil", "Canada", "Norway", "Greece",
    "Ireland", "Portugal", "Sweden", "Mexico", "Peru", "Egypt", "Poland", "Chile",
    "Austria", "Switzerland", "Denmark", "Morocco", "Scotland", "Finland", "Belgium", "Argentina",
    "New Zealand", "Australia", "South Korea", "India", "Kenya", "Iceland", "Netherlands", " Croatia".strip(),
)

WORLD_CITIES: Tuple[str, ...] = (
    "Paris", "Madrid", "Rome", "Kyoto", "Lisbon", "Oslo", "Dublin", "Vienna",
    "Prague", "Montreal", "Athens", "Florence", "Zurich", "Stockholm", "Copenhagen", "Geneva",
    "Edinburgh", "Brussels", "Helsinki", "Warsaw", "Seoul", "Lima", "Cairo", "Santiago",
    "Boston", "Seattle", "Denver", "Portland", "Savannah", "Charleston", "Madison", "vermont".capitalize(),
)

WORLD_LANGUAGES: Tuple[str, ...] = (
    "French", "Spanish", "Italian", "Japanese", "Portuguese", "German", "Greek", "Swedish",
    "Dutch", "Norwegian", "Polish", "Korean", "Arabic", "Danish", "Finnish", "Welsh",
    "Mandarin", "Hindi", "Swahili", "Czech", "Turkish", "Hungarian",
)

PLACE_TYPES: Tuple[str, ...] = (
    "Bridge", "Library", "Windmill", "Orchard", "Workshop", "Harbor",
    "Bakery", "Square", "Garden", "Fountain", "Market", "Station",
)


def _faker_for_rng(rng: random.Random):
    if not _HAS_FAKER or _FakerCls is None:
        return None
    fk = _FakerCls("en_US")
    fk.seed_instance(rng.getrandbits(48))
    return fk


def _blocked_set(exclude_heldout: bool, extra_exclude: Iterable[str] = ()) -> FrozenSet[str]:
    base = set(RESERVED_SELF_NAMES)
    if exclude_heldout:
        base |= set(HELDOUT_PROPER_NOUNS)
    for x in extra_exclude:
        base.add(x)
    return frozenset(base)


def fake_female_name(
    rng: random.Random,
    *,
    exclude_heldout: bool = True,
    exclude: Iterable[str] = (),
) -> str:
    blocked = _blocked_set(exclude_heldout, exclude)
    fk = _faker_for_rng(rng)
    if fk is not None:
        for _ in range(24):
            cand = fk.first_name_female().strip()
            if _CLEAN_ALPHA_RE.match(cand) and cand not in blocked:
                return cand
    pool = [n for n in _FALLBACK_FEMALES if n not in blocked]
    return rng.choice(pool)


def fake_male_name(
    rng: random.Random,
    *,
    exclude_heldout: bool = True,
    exclude: Iterable[str] = (),
) -> str:
    blocked = _blocked_set(exclude_heldout, exclude)
    fk = _faker_for_rng(rng)
    if fk is not None:
        for _ in range(24):
            cand = fk.first_name_male().strip()
            if _CLEAN_ALPHA_RE.match(cand) and cand not in blocked:
                return cand
    pool = [n for n in _FALLBACK_MALES if n not in blocked]
    return rng.choice(pool)


def fake_person(
    rng: random.Random,
    *,
    gender: Literal["female", "male", "any"] = "any",
    exclude_heldout: bool = True,
    exclude: Iterable[str] = (),
) -> PersonEntity:
    """Sample a `PersonEntity` with strictly matching grammatical gender pronouns."""
    chosen_g: Literal["female", "male"]
    if gender == "any":
        chosen_g = "female" if rng.random() < 0.5 else "male"
    else:
        chosen_g = gender
    if chosen_g == "female":
        nm = fake_female_name(rng, exclude_heldout=exclude_heldout, exclude=exclude)
        return PersonEntity(nm, "female", "she", "her", "her", "hers", "herself", "She", "Her")
    nm = fake_male_name(rng, exclude_heldout=exclude_heldout, exclude=exclude)
    return PersonEntity(nm, "male", "he", "him", "his", "his", "himself", "He", "His")


def fake_person_name(
    rng: random.Random,
    *,
    exclude_heldout: bool = True,
    exclude: Iterable[str] = (),
) -> str:
    if rng.random() < 0.5:
        return fake_female_name(rng, exclude_heldout=exclude_heldout, exclude=exclude)
    return fake_male_name(rng, exclude_heldout=exclude_heldout, exclude=exclude)


def fake_distinct_people(
    rng: random.Random,
    count: int,
    *,
    exclude_heldout: bool = True,
    exclude: Iterable[str] = (),
) -> List[str]:
    chosen: List[str] = []
    ex = set(exclude)
    for _ in range(count):
        nm = fake_person_name(rng, exclude_heldout=exclude_heldout, exclude=ex)
        chosen.append(nm)
        ex.add(nm)
    return chosen


def fake_last_name(
    rng: random.Random,
    *,
    exclude_heldout: bool = True,
    exclude: Iterable[str] = (),
) -> str:
    blocked = _blocked_set(exclude_heldout, exclude)
    fk = _faker_for_rng(rng)
    if fk is not None:
        for _ in range(24):
            cand = fk.last_name().strip()
            if _CLEAN_ALPHA_RE.match(cand) and cand not in blocked:
                return cand
    pool = [n for n in _FALLBACK_SURNAMES if n not in blocked]
    return rng.choice(pool)


def fake_country(rng: random.Random, *, exclude: Iterable[str] = ()) -> str:
    blocked = set(exclude)
    fk = _faker_for_rng(rng)
    # Mix clean well-known countries (France, Japan, Spain, Norway, ...) with Faker countries
    if fk is not None and rng.random() < 0.45:
        for _ in range(16):
            c = fk.country().strip()
            if len(c) <= 18 and "," not in c and "(" not in c and c not in blocked:
                return c
    pool = [c for c in WORLD_COUNTRIES if c not in blocked]
    return rng.choice(pool)


def fake_city(rng: random.Random, *, exclude: Iterable[str] = ()) -> str:
    blocked = set(exclude) | set(HELDOUT_PROPER_NOUNS)
    fk = _faker_for_rng(rng)
    if fk is not None and rng.random() < 0.55:
        for _ in range(16):
            c = fk.city().strip()
            if len(c) <= 16 and c not in blocked and all(ch.isalpha() or ch == " " for ch in c):
                return c
    pool = [c for c in WORLD_CITIES if c not in blocked]
    return rng.choice(pool)


def fake_language(rng: random.Random, *, exclude: Iterable[str] = ()) -> str:
    blocked = set(exclude)
    pool = [lg for lg in WORLD_LANGUAGES if lg not in blocked]
    return rng.choice(pool)


def fake_named_landmark(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Generate varied proper-noun landmarks like 'Mercer Bridge', 'Lisbon Harbor', or 'Alden Library'."""
    kind = rng.choice(PLACE_TYPES)
    if rng.random() < 0.5:
        prefix = fake_last_name(rng, exclude_heldout=exclude_heldout)
    else:
        prefix = fake_city(rng)
    return f"{prefix} {kind}"
