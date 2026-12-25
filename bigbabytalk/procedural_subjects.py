"""On-the-fly multi-subject procedural schoolhouse for DiLoCo training (`zero corpora, zero distillation`).

Synthesizes fresh, corpus-free multi-turn dialogues (`"..." asked James. / "..." said Lily.`)
in RAM on every DiLoCo round strictly from programmatic simulators and rule engines across six
diverse subjects plus grounded multi-turn introductions:

  1. `math`      — Integer `+`, `-`, `*`, `/`, comparisons, and two-step mental arithmetic
                   (strictly excluding `HELDOUT_ARITHMETIC_TRIPLES`).
  2. `spatial`   — Procedural 2D village maps & container tracking (`north/south/east/west`,
                   answering follow-up `"Where is the house?"`, `"Which way is X from Y?"`,
                   and `"Where did we leave the lantern?"` instead of generic story replies).
  3. `science`   — Causal state machines for states of matter (`ice <-> water <-> steam`),
                   light & shadow geometry, buoyancy, plant requirements, magnets, and day/night.
  4. `history`   — Scrambled multi-step timelines and invention eras (`campfire -> wheel -> ... -> rocket`),
                   answering `"Which came earlier?"` and `"What happened right before X?"`.
  5. `english`   — Plain-English word definitions & antonyms (including `shrink <-> grow`),
                   adverb-free irregular verb tense world-states, and reversible relative clauses.
  6. `sel_code`  — Selection Calculus (`sel`) `"Does this SEL code compile?"` diagnostics over
                   procedurally generated `.sel` pipelines (`>>`, `?`, `+[i]`, `@ E[...]`),
                   verified in RAM by the real `sel` parser (when installed) plus stage-width
                   type checking.

Every subjectwithholds deterministic out-of-distribution (`A15`) probes (`build_heldout_subject_probes`)
never emitted during training so each DiLoCo sync round measures unseen multi-subject generalization.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import random
import re
import sys
from typing import Callable

import numpy as np

from bigbabytalk.procedural_math import (
    FRIENDS,
    HELDOUT_ARITHMETIC_TRIPLES,
    HeldoutMathProbe,
    _render_one_episode as _render_math_or_anchor_episode,
    build_heldout_arithmetic_probes,
)
from bigbabytalk.faker_entities import (
    fake_city,
    fake_country,
    fake_female_name,
    fake_language,
    fake_last_name,
    fake_male_name,
    fake_named_landmark,
    fake_person_name,
)
from bigbabytalk import reference

# Optional Princeton WordNet 3.1 human lexical dictionary (`117,659` synsets, zero LLM distillation)
_WORDNET = None
_WORDNET_CACHE: list[tuple[str, str, str, str]] | None = None
try:
    from nltk.corpus import wordnet as _wn_mod

    # Trigger lazy load check once
    _ = _wn_mod.synsets("lantern")
    _WORDNET = _wn_mod
except Exception:
    _WORDNET = None


def _get_wordnet_dictionary_entries() -> list[tuple[str, str, str, str]]:
    """Extract clean single-word `(lemma, pos_label, definition, antonym_or_empty)` entries from Princeton WordNet."""
    global _WORDNET_CACHE
    if _WORDNET_CACHE is not None:
        return _WORDNET_CACHE
    if _WORDNET is None:
        _WORDNET_CACHE = []
        return _WORDNET_CACHE
    pos_map = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective", "r": "adverb"}
    entries: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for syn in _WORDNET.all_synsets():
        p_lbl = pos_map.get(syn.pos())
        if not p_lbl:
            continue
        defn = syn.definition().strip()
        if len(defn) < 10 or len(defn) > 110 or ";" in defn or "(" in defn:
            continue
        for lem in syn.lemmas():
            w = lem.name()
            if not w.isalpha() or not w.islower() or len(w) < 4 or len(w) > 11:
                continue
            if w in ("fragile", "sturdy", "well", "right", "still", "close", "sweet", "sweeten", "sweetness", "brush", "lock"):
                continue
            key = (w, p_lbl)
            if key in seen:
                continue
            seen.add(key)
            ants = [a.name() for a in lem.antonyms() if a.name().isalpha() and a.name().islower()]
            entries.append((w, p_lbl, defn, ants[0] if ants else ""))
            if len(entries) >= 4000:
                _WORDNET_CACHE = entries
                return _WORDNET_CACHE
    _WORDNET_CACHE = entries
    return _WORDNET_CACHE

# Optional real Selection Calculus parser (`sel`) for ground-truth AST syntax checks in RAM
_SEL_PARSER = None
try:
    import sel as _sel_mod
    _SEL_PARSER = _sel_mod
except ModuleNotFoundError:
    _here = Path(__file__).resolve().parents[1]
    for _cand in (
        Path(os.environ.get("SEL_PYTHON_SRC", "")) if os.environ.get("SEL_PYTHON_SRC") else None,
        _here.parent / "selection-calculus" / "sel" / "src",
        Path("/Users/jamescouch/dev/selection-calculus/sel/src"),
    ):
        if _cand and _cand.is_dir():
            sys.path.insert(0, str(_cand))
            try:
                import sel as _sel_mod  # type: ignore[no-redef]
                _SEL_PARSER = _sel_mod
                break
            except ModuleNotFoundError:
                pass

ALL_SUBJECTS: tuple[str, ...] = (
    "math",
    "spatial",
    "science",
    "history",
    "english",
    "sel_code",
    "tom",
    "morphosyntax",
    "clue",
)


def parse_subjects_arg(raw: str) -> tuple[str, ...]:
    items = tuple(s.strip().lower() for s in raw.split(",") if s.strip())
    if not items or items == ("all",):
        return ALL_SUBJECTS
    invalid = [s for s in items if s not in ALL_SUBJECTS]
    if invalid:
        raise ValueError(f"Unknown subject(s) {invalid}; valid choices are {ALL_SUBJECTS}")
    return items


# ---------------------------------------------------------------------------
# 1. Grounded Multi-Turn Introductions & Conversational Follow-Ups
# ---------------------------------------------------------------------------

_PROSE_TURN_RE = re.compile(r'^"(.+?)"\s+(said|asked)\s+([A-Za-z]+)\.\s*$')
_PLAY_COLON_RE = re.compile(r"^([A-Za-z]+):\s+(.+)$")


def format_episode_play_style(prose_episode: str) -> str:
    """Convert post-quote prose into native-BPE pre-quote speaker attribution (`Lily said, "..."`).

    Keeps Turn-1 user prompts in `"..." asked James.` form (so zero persona name leaks on Turn 1),
    while moving `Lily said, "` *before* Lily's quote on multi-turn responses—aligning with native
    TinyStories BPE tokens (`[(664, 'Lily'), (324, ' said'), (44, ','), (314, ' "')]`) and avoiding
    untrained `Me:` colon tokens that trigger `"SEL..."` / `"Sun..."` completions.
    """
    out_lines: list[str] = []
    lily_turns_seen = 0
    for raw_ln in prose_episode.strip().splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        m = _PROSE_TURN_RE.match(ln)
        if m:
            utterance, verb, speaker = m.group(1), m.group(2), m.group(3)
            if speaker == "Lily":
                if lily_turns_seen == 0:
                    out_lines.append(f'"{utterance}" said Lily.')
                else:
                    out_lines.append(f'Lily said, "{utterance}"')
                lily_turns_seen += 1
            else:
                out_lines.append(f'"{utterance}" {verb} {speaker}.')
            continue
        mc = _PLAY_COLON_RE.match(ln)
        if mc:
            speaker, utterance = mc.group(1), mc.group(2)
            if speaker in ("Me", "Lily"):
                if lily_turns_seen == 0:
                    out_lines.append(f'"{utterance}" said Lily.')
                else:
                    out_lines.append(f'Lily said, "{utterance}"')
                lily_turns_seen += 1
            else:
                v = "asked" if utterance.endswith("?") else "said"
                out_lines.append(f'"{utterance}" {v} {speaker}.')
            continue
        out_lines.append(ln)
    return "\n".join(out_lines) + "\n\n"


def _render_grounded_intro_episode(rng: random.Random) -> str:
    speaker = "James" if rng.random() < 0.65 else fake_person_name(rng, exclude_heldout=True)
    feelings = (
        "I am feeling happy and curious today!",
        "I feel great and ready to play or solve a puzzle!",
        "I am doing really well, thank you for asking!",
        "I feel cheerful and excited to chat with you!",
    )
    activities = (
        "Let's build a tall castle, make up a story, or play a guessing game!",
        "We could explore the garden, count stars, or try a riddle together!",
        "I would love to play hide and seek, paint a picture, or read a book!",
        "Let's invent a game together or talk about how things work!",
    )
    if rng.random() < 0.65:
        pattern = rng.randint(0, 3)
        if pattern == 0:
            return (
                f'"{rng.choice(("Hello Lily!", "Hi Lily!", "Hey Lily!"))}" said {speaker}.\n'
                f'"Hi {speaker}! It is really nice to talk with you." said Lily.\n'
                f'"How are you feeling?" asked {speaker}.\n'
                f'"{rng.choice(feelings)}" said Lily.\n'
                f'"What would you like to do?" asked {speaker}.\n'
                f'"{rng.choice(activities)}" said Lily.\n\n'
            )
        if pattern == 1:
            return (
                f'"Hello?" asked {speaker}.\n'
                f'"Hello! My name is Lily." said Lily.\n'
                f'"No, my name is {speaker}." said {speaker}.\n'
                f'"Nice to meet you, {speaker}! I am glad we are talking." said Lily.\n'
                f'"What would you like to do?" asked {speaker}.\n'
                f'"{rng.choice(activities)}" said Lily.\n\n'
            )
        if pattern == 2:
            return (
                f'"Welcome, Lily!" said {speaker}.\n'
                f'"Thank you, {speaker}! I am happy to be here." said Lily.\n'
                f'"How are you today?" asked {speaker}.\n'
                f'"{rng.choice(feelings)}" said Lily.\n\n'
            )
        return (
            f'"Hi, my name is {speaker}." said {speaker}.\n'
            f'"Hi {speaker}! My name is Lily." said Lily.\n'
            f'"Who am I talking with?" asked {speaker}.\n'
            f'"You are talking with Lily, and your name is {speaker}!" said Lily.\n\n'
        )

    topic = rng.choice(
        (
            ("tea at our house", "where is the house?", "Our house is by the quiet river, just west of the pine woods."),
            ("reading in the library", "where is the library?", "The village library is on the north side of the square, next to the bakery."),
            ("looking at stars with a telescope", "what does a telescope do?", "A telescope uses curved glass lenses to make faraway stars and planets look close and bright."),
            ("sailing a bark boat on the pond", "why does the bark boat float?", "Dry bark is lighter than the water it pushes aside, so the water holds it up on top."),
            ("building a tall tower with wooden blocks", "how many blocks do we need?", "If we stack four layers with three blocks in each layer, we need twelve blocks in all."),
            ("checking a short SEL model", "what is SEL?", "SEL is Selection Calculus, a clean language where neural networks and optimizers are written as short math equations."),
        )
    )
    intro_style = rng.randint(0, 2)
    if intro_style == 0:
        intro_u = f"My name is {speaker}."
        intro_l = f"Hi {speaker}! My name is Lily. What would you like to talk about today?"
    elif intro_style == 1:
        intro_u = f"I am {speaker}."
        intro_l = f"Hello {speaker}! I am Lily. It is nice to talk with you."
    else:
        intro_u = f"Hello Lily, I'm {speaker}!"
        intro_l = f"Hi {speaker}! I am glad you are here."

    act, follow_q, follow_a = topic
    return (
        f'"{intro_u}" said {speaker}.\n'
        f'"{intro_l}" said Lily.\n'
        f'"What do you want to do?" asked {speaker}.\n'
        f'"Let\'s try {act}!" said Lily.\n'
        f'"{follow_q}" asked {speaker}.\n'
        f'"{follow_a}" said Lily.\n\n'
    )


# ---------------------------------------------------------------------------
# 2. Spatial & World Geography (`"Where is X?"`, Compass Directions, Object Tracking)
# ---------------------------------------------------------------------------

LANDMARKS: tuple[str, ...] = (
    "our house",
    "the stone bridge",
    "the pine woods",
    "the village library",
    "the old windmill",
    "the sunny orchard",
    "the wooden workshop",
    "the quiet pond",
    "the hilltop tower",
    "the brick bakery",
)

PORTABLE_OBJECTS: tuple[tuple[str, str, str], ...] = (
    ("lantern", "wooden table", "kitchen"),
    ("compass", "top shelf", "study"),
    ("red kettle", "iron stove", "kitchen"),
    ("storybook", "blue desk", "bedroom"),
    ("magnifying glass", "oak bench", "garden"),
    ("wooden flute", "woven basket", "porch"),
    ("watering can", "stone steps", "greenhouse"),
)

# Held-out spatial pair never emitted in training: ("the lighthouse", east of "the harbor")
HELDOUT_SPATIAL_LANDMARK = "the glass observatory"


def _render_spatial_episode(rng: random.Random) -> str:
    mode = rng.choice(("where_followup", "compass_pair", "object_memory", "world_trip"))
    if mode == "world_trip":
        traveler = fake_person_name(rng, exclude_heldout=True)
        c_from = fake_country(rng)
        c_to = fake_country(rng, exclude=(c_from,))
        city_stop = fake_city(rng)
        dir1 = rng.choice(("north", "south", "east", "west"))
        return (
            f'"{traveler} traveled from {c_from} to {c_to}, stopping in {city_stop} just {dir1} of the river." said James.\n'
            f'"I mapped the journey from {c_from} to {c_to}." said Lily.\n'
            f'"Which country did {traveler} travel to, and which city did they stop in?" asked James.\n'
            f'"{traveler} traveled to {c_to} and stopped in {city_stop}!" said Lily.\n\n'
        )
    if mode == "where_followup":
        lm_pool = (*LANDMARKS[:5], fake_named_landmark(rng), fake_named_landmark(rng))
        p_home, p_near, p_far = rng.sample(lm_pool, 3)
        dir1 = rng.choice(("north", "south", "east", "west"))
        opp = {"north": "south", "south": "north", "east": "west", "west": "east"}[dir1]
        activity = rng.choice(("have some warm tea", "read a story", "draw a map", "eat fresh apples"))
        q_form = rng.choice((f"Where is {p_home}?", f"where is {p_home}?"))
        return (
            f'"We walked from {p_far} toward {p_near}, and {p_home} sits right {dir1} of {p_near}." said Lily.\n'
            f'"What do you want to do now?" asked James.\n'
            f'"Let\'s go to {p_home} and {activity}." said Lily.\n'
            f'"{q_form}" asked James.\n'
            f'"{p_home.capitalize()} is {dir1} of {p_near}, which means {p_near} is {opp} of {p_home}." said Lily.\n\n'
        )

    if mode == "compass_pair":
        a, b, c = rng.sample(LANDMARKS, 3)
        step1, step2, diag = rng.choice(
            (
                ("north", "east", "northeast"),
                ("north", "west", "northwest"),
                ("south", "east", "southeast"),
                ("south", "west", "southwest"),
            )
        )
        opp1 = {"north": "south", "south": "north"}[step1]
        if rng.random() < 0.5:
            return (
                f'"On our village map, {b} is {step1} of {a}, and {c} is {step2} of {b}." said James.\n'
                f'"Got it! {b.capitalize()} is {step1} of {a}, and {c} is {step2} from there." said Lily.\n'
                f'"Which direction is {a} from {b}?" asked James.\n'
                f'"Since {b} is {step1} of {a}, {a} is {opp1} of {b}." said Lily.\n\n'
            )
        return (
            f'"If you start at {a}, walk {step1} to {b}, and then walk {step2} to {c}, where is {c} compared to {a}?" asked James.\n'
            f'"{c.capitalize()} is {step1} and {step2}—so {diag}—of {a}!" said Lily.\n\n'
        )

    # Object placement & relocation tracking across rooms
    obj, surf1, room1 = rng.choice(PORTABLE_OBJECTS)
    _, surf2, room2 = rng.choice([x for x in PORTABLE_OBJECTS if x[2] != room1])
    friend = fake_person_name(rng, exclude_heldout=True)
    moved = rng.random() < 0.65
    if moved:
        return (
            f'"First I placed the {obj} on the {surf1} in the {room1}. Later, {friend} carried the {obj} to the {surf2} in the {room2}." said James.\n'
            f'"Where is the {obj} now?" asked James.\n'
            f'"The {obj} is on the {surf2} in the {room2}, because {friend} moved it out of the {room1}." said Lily.\n\n'
        )
    return (
        f'"I set the {obj} on the {surf1} in the {room1}, and {friend} went to the {room2} empty-handed." said James.\n'
        f'"Where did we leave the {obj}?" asked James.\n'
        f'"We left the {obj} on the {surf1} in the {room1}." said Lily.\n\n'
    )


# ---------------------------------------------------------------------------
# 3. Natural Science (States of Matter, Shadows, Buoyancy, Plants, Astronomy)
# ---------------------------------------------------------------------------

# Held-out science probe: shadow direction when lantern is in the west -> shadow points east;
# and boiling water cooling back into liquid water (condensation).
SCIENCE_BUOYANCY: tuple[tuple[str, bool, str], ...] = (
    ("a dry pine log", True, "dry wood is less dense than water"),
    ("a hollow cork", True, "cork traps air and weighs less than the water it pushes aside"),
    ("a little bark boat", True, "its shape and light wood displace enough water to hold it up"),
    ("an ice cube", True, "solid ice expands when it freezes, making it slightly less dense than liquid water"),
    ("a heavy granite stone", False, "solid stone is much denser than water"),
    ("an iron key", False, "solid iron is denser than water"),
    ("a copper coin", False, "solid metal weighs more than an equal volume of water"),
)


def _render_science_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    topic = rng.choice(("matter_phase", "shadow_light", "buoyancy", "plants", "day_night", "magnets"))

    if topic == "matter_phase":
        # Exclude ("steam", "cool") when exclude_heldout=True so OOD probe tests unseen condensation!
        transitions = [
            ("solid ice", "warm it above freezing", "melts into liquid water"),
            ("liquid water", "chill it below freezing", "freezes into solid ice"),
            ("liquid water", "boil it in a hot kettle", "turns into invisible water vapor and steam"),
        ]
        if not exclude_heldout:
            transitions.append(("hot steam", "touch a cold glass lid", "cools down and turns back into drops of liquid water"))
        start_state, action, outcome = rng.choice(transitions)
        return (
            f'"In science, what happens if we take {start_state} and {action}?" asked James.\n'
            f'"When we {action}, {start_state} {outcome}!" said Lily.\n\n'
        )

    if topic == "shadow_light":
        # Withhold light_dir == "west" when exclude_heldout=True so ("west" -> "east") is unseen OOD!
        dirs = [("east", "west"), ("north", "south"), ("south", "north")]
        if not exclude_heldout:
            dirs.append(("west", "east"))
        light_dir, shadow_dir = rng.choice(dirs)
        source = rng.choice(("the morning sun", "a bright lantern", "a flashlight"))
        obj = rng.choice(("a tall oak tree", "a wooden fence post", "Lily"))
        return (
            f'"If {source} shines from the {light_dir} onto {obj}, which way does the shadow point?" asked James.\n'
            f'"Shadows always point away from the light, so when light comes from the {light_dir}, the shadow points {shadow_dir}." said Lily.\n\n'
        )

    if topic == "buoyancy":
        item, floats, reason = rng.choice(SCIENCE_BUOYANCY)
        verb = "floats on top" if floats else "sinks to the bottom"
        yn = "It floats" if floats else "It sinks"
        return (
            f'"If we drop {item} into a bucket of water, does it float or sink, and why?" asked James.\n'
            f'"{yn}! {item.capitalize()} {verb} because {reason}." said Lily.\n\n'
        )

    if topic == "plants":
        missing = rng.choice(
            (
                ("kept in a pitch-dark closet with no sunlight", "sunlight", "leaves need light to make food"),
                ("planted in dry dust with zero water for weeks", "water", "roots need water to carry nutrients and sprout"),
            )
        )
        cond, need, why = missing
        return (
            f'"Maya planted a bean seed that was {cond}, and it did not grow well. What was missing?" asked James.\n'
            f'"It was missing {need}, because {why}!" said Lily.\n\n'
        )

    if topic == "day_night":
        return (
            f'"Why do we have daytime and nighttime on Earth?" asked James.\n'
            f'"Earth spins like a top once every twenty-four hours. The side facing the Sun has daytime, and the side turned away from the Sun has nighttime." said Lily.\n\n'
        )

    # Magnets
    attracted, non_mag = rng.choice(
        (
            ("an iron nail", "a wooden spoon"),
            ("a steel paperclip", "a glass marble"),
            ("an iron key", "a rubber eraser"),
        )
    )
    return (
        f'"I hold a magnet near {attracted} and {non_mag}. Which one sticks to the magnet?" asked James.\n'
        f'"{attracted.capitalize()} sticks to the magnet because magnets pull on iron and steel, not wood, glass, or rubber." said Lily.\n\n'
    )


# ---------------------------------------------------------------------------
# 4. History & Chronology (Ordered Eras, Inventions, Scrambled Event Chains)
# ---------------------------------------------------------------------------

INVENTION_TIMELINE: tuple[tuple[str, str], ...] = (
    ("taming campfires", "cooking food and staying warm in caves"),
    ("carving stone hand axes", "shaping wood and cutting hides"),
    ("firing clay pottery", "storing grain and carrying water"),
    ("inventing the wooden wheel", "pulling heavy carts across roads"),
    ("building woven-sail boats", "crossing wide rivers and seas"),
    ("forging iron plows", "turning tough soil on farms"),
    ("building the printing press", "printing books quickly for many readers"),
    ("building the steam locomotive", "pulling trains along iron rails"),
    ("wiring the electric lightbulb", "lighting rooms without open flames"),
    ("building electronic computers", "calculating millions of steps per second"),
    ("launching space rockets", "sending satellites and astronauts into orbit"),
)


def _render_history_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    mode = rng.choice(("inventions_compare", "scrambled_chronology"))

    if mode == "inventions_compare":
        # Withhold exact pair (printing press [6], steam locomotive [7]) for unseen OOD probe
        for _ in range(20):
            i, j = sorted(rng.sample(range(len(INVENTION_TIMELINE)), 2))
            if not (exclude_heldout and i == 6 and j == 7):
                break
        early_name, early_use = INVENTION_TIMELINE[i]
        late_name, late_use = INVENTION_TIMELINE[j]
        if rng.random() < 0.5:
            shown_a, shown_b = early_name, late_name
        else:
            shown_a, shown_b = late_name, early_name
        return (
            f'"In human history, which came earlier: {shown_a} or {shown_b}?" asked James.\n'
            f'"{early_name.capitalize()} came earlier! People began {early_name} for {early_use} long before {late_name} for {late_use}." said Lily.\n\n'
        )

    # Scrambled 3-step historical/village chronicle requiring before/after reconstruction
    events = rng.sample(
        (
            "the masons laid the stone foundation",
            "the carpenters raised the oak roof beams",
            "the townspeople shelved books inside the new hall",
            "the surveyor measured the empty grassy hill",
            "the smith forged iron hinges for the front doors",
        ),
        3,
    )
    # Assign a true chronological order e0 -> e1 -> e2, but narrate in reversed/after order!
    e0, e1, e2 = events
    if rng.random() < 0.5:
        narration = f"After {e0}, {e1}. Before {e2}, {e1}."
    else:
        narration = f"{e2.capitalize()} only after {e1}, which happened right after {e0}."
    ask_first = rng.random() < 0.5
    if ask_first:
        return (
            f'"Listen to this history note: {narration} What happened very first?" asked James.\n'
            f'"First, {e0}. Then {e1}, and last {e2}." said Lily.\n\n'
        )
    return (
        f'"Listen to this history note: {narration} What happened last?" asked James.\n'
        f'"Last, {e2}—that happened after {e0} and {e1}." said Lily.\n\n'
    )


# ---------------------------------------------------------------------------
# 5. English (Definitions, Opposites incl. `shrink/grow`, Grammar & Verb Tense)
# ---------------------------------------------------------------------------

WORD_DEFINITIONS: tuple[tuple[str, str, str], ...] = (
    ("shrink", "to become smaller", "grow"),
    ("expand", "to spread out and become larger", "shrink"),
    ("ancient", "from a very long time ago", "modern"),
    ("hollow", "having an empty space inside", "solid"),
    ("transparent", "clear enough that light passes right through so you can see behind it", "opaque"),
    ("lantern", "a portable lamp with a handle that protects a light inside", ""),
    ("compass", "a tool with a magnetic needle that points north to guide travelers", ""),
    ("orchard", "a piece of land planted with fruit or nut trees", ""),
    ("chronicle", "a written record of historical events in the order they happened", ""),
    ("hypothesis", "a testable scientific idea explaining how or why something happens", ""),
)
# Held-out English antonym/definition probe: "fragile" (easily broken; opposite is sturdy)


def _render_english_episode(rng: random.Random) -> str:
    mode = rng.choice(("definition_and_antonym", "wordnet_dictionary", "verb_tense_state", "relative_clause"))

    if mode == "wordnet_dictionary":
        wn_entries = _get_wordnet_dictionary_entries()
        if wn_entries:
            word, pos_lbl, defn, ant = rng.choice(wn_entries)
            if ant and rng.random() < 0.5:
                return (
                    f'"In the English dictionary, what part of speech is \'{word}\', what does it mean, and what is an opposite?" asked James.\n'
                    f'"\'{word.capitalize()}\' is used as a {pos_lbl} meaning {defn}, and an opposite is \'{ant}\'." said Lily.\n\n'
                )
            return (
                f'"In the English dictionary, what part of speech is \'{word}\' and what does it mean?" asked James.\n'
                f'"\'{word.capitalize()}\' can be a {pos_lbl} that means {defn}." said Lily.\n\n'
            )
        mode = "definition_and_antonym"

    if mode == "definition_and_antonym":
        word, meaning, antonym = rng.choice(WORD_DEFINITIONS)
        if antonym and rng.random() < 0.6:
            return (
                f'"In English, what does the word {word} mean, and what is its opposite?" asked James.\n'
                f'"{word.capitalize()} means {meaning}, and the opposite of {word} is {antonym}." said Lily.\n\n'
            )
        return (
            f'"What does {word} mean?" asked James.\n'
            f'"{word.capitalize()} means {meaning}." said Lily.\n\n'
        )

    if mode == "verb_tense_state":
        subj = fake_person_name(rng, exclude_heldout=True)
        past_s, pres_s, fut_s, q, a_past, a_pres, a_fut = rng.choice(
            (
                (
                    f"{subj} built the birdhouse.",
                    f"{subj} is building the birdhouse.",
                    f"{subj} will build the birdhouse.",
                    "Is the birdhouse finished right now?",
                    "Yes, it is already finished because built is past tense.",
                    "Not yet—it is halfway being put together right now.",
                    "No, the wood has not been put together yet because will build is future tense.",
                ),
                (
                    f"{subj} drank the cup of milk.",
                    f"{subj} is drinking the cup of milk.",
                    f"{subj} will drink the cup of milk.",
                    "Is the cup full or empty right now?",
                    "The cup is empty now because drank is past tense.",
                    "The cup is partly full while it is being sipped right now.",
                    "The cup is still completely full because will drink is future tense.",
                ),
            )
        )
        choice = rng.randint(0, 2)
        sent = (past_s, pres_s, fut_s)[choice]
        ans = (a_past, a_pres, a_fut)[choice]
        return (
            f'"Listen carefully to the verb tense: {sent} {q}" asked James.\n'
            f'"{ans}" said Lily.\n\n'
        )

    # Reversible subject vs. object relative clause (100% identical word multiset!)
    a, b = rng.sample(("kitten", "puppy", "rabbit", "squirrel", "fox"), 2)
    verb = rng.choice(("chased", "helped", "spotted", "followed"))
    if rng.random() < 0.5:
        # Subject relative: `a` did `verb` to `b`
        sent = f"The {a} that {verb} the {b} found an acorn."
        doer = a
    else:
        # Object relative: `b` did `verb` to `a`
        sent = f"The {a} that the {b} {verb} found an acorn."
        doer = b
    return (
        f'"Read this sentence closely: \'{sent}\' Who {verb} whom?" asked James.\n'
        f'"The {doer} did it! In that relative clause, the {doer} {verb} the {b if doer == a else a}." said Lily.\n\n'
    )


# ---------------------------------------------------------------------------
# 6. Selection Calculus (`sel_code`: `"Does this SEL code compile?"`)
# ---------------------------------------------------------------------------

def check_sel_snippet_compiles(src: str, *, stage_widths: tuple[tuple[int, int], ...] = ()) -> tuple[bool, str]:
    """Verify a Selection Calculus snippet with the real `sel` parser + stage pipeline dimensions."""
    if _SEL_PARSER is not None:
        try:
            _SEL_PARSER.parse(src)
        except Exception as exc:
            return False, f"syntax error ({type(exc).__name__})"
    else:
        # Lightweight structural fallback when running on a worker without `sel` Python package
        if ">> >>" in src or src.count("(") != src.count(")") or src.count("[") != src.count("]"):
            return False, "syntax error in brackets or pipeline operator"
        if "= @" in src and " ~ " not in src:
            return False, "malformed expectation binder after @"

    for idx in range(len(stage_widths) - 1):
        out_d = stage_widths[idx][1]
        in_d = stage_widths[idx + 1][0]
        if out_d != in_d:
            return False, f"stage dimension mismatch ({out_d} flowing into {in_d})"
    return True, "every syntax rule and pipeline dimension matches"


def _render_sel_code_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    # Withhold d_model=96 for unseen OOD SEL compile probe
    dims = [32, 64, 128, 256] if exclude_heldout else [32, 64, 96, 128, 256]
    dm = rng.choice(dims)
    dh = dm * 2
    make_valid = rng.random() < 0.5

    if make_valid:
        variant = rng.randint(0, 1)
        if variant == 0:
            code = (
                f"Dtr = data(Xtr, Ytr)\n"
                f"embed(v, d) ? Em[v, d] = \\x. Em[x]\n"
                f"ffn(dm, dh) ? W1[dh, dm], W2[dm, dh] = map(\\x. x + W2 relu(W1 x))\n"
                f"out(dm, v) ? Wo[v, dm] = map(\\x. Wo norm(x))\n"
                f"net = embed(V, {dm}) >> ffn({dm}, {dh}) >> out({dm}, V)\n"
                f"loss = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L"
            )
            widths: tuple[tuple[int, int], ...] = ((dm, dm), (dm, dm), (dm, dm))
        else:
            code = (
                f"vel_next[i] = MU * Vel[i] + Delta[i]\n"
                f"theta_next[i] = Theta[i] - ETA * (MU * vel_next[i] + Delta[i])\n"
                f"sq_norm = +[i] (Delta[i] * Delta[i])"
            )
            widths = ()
        ok, reason = check_sel_snippet_compiles(code, stage_widths=widths)
        assert ok, f"Expected valid SEL snippet to compile: {reason}\n{code}"
        one_line = " ; ".join(code.splitlines())
        return (
            f'"Does this SEL code compile? `{one_line}`" asked James.\n'
            f'"Yes, that SEL program compiles cleanly because {reason}." said Lily.\n\n'
        )

    # Synthesize a concrete compile bug (either parser syntax error or stage width mismatch)
    bug_kind = rng.choice(("dim_mismatch", "unclosed_bracket", "double_pipe"))
    if bug_kind == "dim_mismatch":
        wrong_dm = dm * 2
        code = (
            f"Dtr = data(Xtr, Ytr)\n"
            f"embed(v, d) ? Em[v, d] = \\x. Em[x]\n"
            f"ffn(dm, dh) ? W1[dh, dm], W2[dm, dh] = map(\\x. x + W2 relu(W1 x))\n"
            f"out(dm, v) ? Wo[v, dm] = map(\\x. Wo norm(x))\n"
            f"net = embed(V, {dm}) >> ffn({wrong_dm}, {dh}) >> out({wrong_dm}, V)\n"
            f"loss = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L"
        )
        ok, reason = check_sel_snippet_compiles(code, stage_widths=((dm, dm), (wrong_dm, wrong_dm)))
    elif bug_kind == "unclosed_bracket":
        code = f"vel_next[i = MU * Vel[i] + Delta[i]\nsq_norm = +[i] (Delta[i] * Delta[i])"
        ok, reason = check_sel_snippet_compiles(code)
    else:
        code = f"net = embed(V, {dm}) >> >> out({dm}, V)"
        ok, reason = check_sel_snippet_compiles(code)
    assert not ok, f"Expected broken SEL snippet to fail check:\n{code}"
    one_line = " ; ".join(code.splitlines())
    if bug_kind == "dim_mismatch" and rng.random() < 0.55:
        fixed_line = f"net = embed(V, {dm}) >> ffn({dm}, {dh}) >> out({dm}, V)"
        return (
            f'"Does this SEL code compile? `{one_line}`" asked James.\n'
            f'"No, that SEL code does not compile because of a {reason}. To fix it, keep width {dm} matching across stages: `{fixed_line}`." said Lily.\n\n'
        )
    return (
        f'"Does this SEL code compile? `{one_line}`" asked James.\n'
        f'"No, that SEL code does not compile because of a {reason}." said Lily.\n\n'
    )


# ---------------------------------------------------------------------------
# 7. Deictic & Epistemic Theory of Mind (`tom`: who/what/thinking/I notice you)
# ---------------------------------------------------------------------------

TOM_TRAIN_MALES: tuple[str, ...] = ("Noah", "Leo", "Owen", "Eli")
TOM_TRAIN_FEMALES: tuple[str, ...] = ("Maya", "Clara", "Nora", "Iris")
TOM_TRAIN_CONTAINERS: tuple[str, ...] = ("basket", "drawer", "trunk", "shelf")
TOM_TRAIN_OBJECTS: tuple[tuple[str, str], ...] = (
    ("brass compass", "pointed it toward the north star"),
    ("wool blanket", "wrapped it around cold shoulders"),
    ("glass lantern", "hung it on the dark porch hook"),
    ("wooden flute", "played a quiet tune on it"),
)
# Strictly withheld OOD entities for `tom` probes: Caleb, Hazel, cabinet, lockbox, silver telescope
HELDOUT_TOM_MARKER = "silver telescope"

TOM_BEHAVIOR_CUES: tuple[tuple[str, str], ...] = (
    (
        "My coat is soaked and I keep shivering by the door.",
        "I notice you are cold and wet, so you are thinking about getting warm with a dry blanket!",
    ),
    (
        "I keep yawning and rubbing my eyes over this storybook.",
        "I notice you are sleepy, so you are thinking about resting your eyes!",
    ),
    (
        "I keep peeking at the cookie jar on the top shelf.",
        "I notice you are looking at the cookie jar because you are thinking about a sweet treat!",
    ),
)


def _render_tom_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    containers = TOM_TRAIN_CONTAINERS if exclude_heldout else (*TOM_TRAIN_CONTAINERS, "cabinet", "lockbox")
    objs = TOM_TRAIN_OBJECTS if exclude_heldout else (*TOM_TRAIN_OBJECTS, ("silver telescope", "aimed it at the moon"))

    male = fake_male_name(rng, exclude_heldout=exclude_heldout)
    female = fake_female_name(rng, exclude_heldout=exclude_heldout, exclude=(male,))
    speaker = fake_person_name(rng, exclude_heldout=exclude_heldout, exclude=(male, female))
    c1, c2 = rng.sample(containers, 2)
    (obj_a, act_a), (obj_b, _) = rng.sample(objs, 2)

    rung = rng.choice(
        (
            "who_are_you",
            "who_am_i_known",
            "who_am_i_unknown",
            "who_is_he_she",
            "what_is_it",
            "what_are_you_thinking",
            "what_am_i_thinking_false_belief",
            "what_am_i_thinking_witnessed",
            "i_notice_you_cue",
            "i_notice_you_caught",
            "recursive_belief_outdated",
            "recursive_belief_updated",
            "hidden_motive_pragmatic",
            "counterfactual_perspective",
            "metacognitive_underdetermined",
            "metacognitive_determined",
        )
    )

    if rung == "who_are_you":
        return (
            f'"Hello! My name is {speaker}, and {male} is waiting outside." said {speaker}.\n'
            f'"Hi {speaker}! Come on in." said Lily.\n'
            f'"Who are you?" asked {speaker}.\n'
            f'"I am Lily." said Lily.\n\n'
        )
    if rung == "who_am_i_known":
        return (
            f'"Hi Lily, my name is {speaker}!" said {speaker}.\n'
            f'"Hi {speaker}! Let\'s build a castle together." said Lily.\n'
            f'"Wait—who am I?" asked {speaker}.\n'
            f'"You are {speaker}!" said Lily.\n\n'
        )
    if rung == "who_am_i_unknown":
        return (
            f'"Hello! Let\'s build a tall castle with pillows!" said Visitor.\n'
            f'"Hi! I am Lily. That sounds fun!" said Lily.\n'
            f'"Who am I?" asked Visitor.\n'
            f'"You haven\'t told me your name yet! What is your name?" said Lily.\n\n'
        )
    if rung == "who_is_he_she":
        ask_he = rng.random() < 0.5
        if ask_he:
            return (
                f'"{male} stood by the {c1}, while {female} held the {obj_a}." said James.\n'
                f'"I see both of them." said Lily.\n'
                f'"Who is he?" asked James.\n'
                f'"He is {male}, the friend standing by the {c1}." said Lily.\n\n'
            )
        return (
            f'"{male} stood by the {c1}, while {female} held the {obj_a}." said James.\n'
            f'"I see both of them." said Lily.\n'
            f'"Who is she?" asked James.\n'
            f'"She is {female}, the friend holding the {obj_a}." said Lily.\n\n'
        )
    if rung == "what_is_it":
        return (
            f'"On the table sat a {obj_b} and a {obj_a}. {female} picked up the {obj_a} and {act_a}." said James.\n'
            f'"I watched her use it carefully." said Lily.\n'
            f'"What is it?" asked James.\n'
            f'"It is the {obj_a}." said Lily.\n\n'
        )
    if rung == "what_are_you_thinking":
        return (
            f'"I just peeked inside the {c1} and saw the {obj_a} tucked inside, while the {c2} was empty." said Lily.\n'
            f'"What are you thinking, Lily?" asked James.\n'
            f'"I am thinking about the {obj_a} hidden inside the {c1}." said Lily.\n\n'
        )
    if rung == "what_am_i_thinking_false_belief":
        return (
            f'"I put the {obj_a} in the {c1}, and then I stepped outside while {male} quietly moved it to the {c2}." said James.\n'
            f'"I saw {male} move it while you were gone." said Lily.\n'
            f'"Before anyone told me, what was I thinking—where did I think the {obj_a} was?" asked James.\n'
            f'"You were thinking the {obj_a} was still in the {c1}, because you didn\'t see {male} move it to the {c2}." said Lily.\n\n'
        )
    if rung == "what_am_i_thinking_witnessed":
        return (
            f'"I put the {obj_a} in the {c1}, and I stayed right here watching while {male} moved it into the {c2}." said James.\n'
            f'"We both watched him move it." said Lily.\n'
            f'"What am I thinking—where do I think the {obj_a} is now?" asked James.\n'
            f'"You are thinking the {obj_a} is in the {c2}, because you watched {male} move it there." said Lily.\n\n'
        )
    if rung == "i_notice_you_cue":
        cue, reply = rng.choice(TOM_BEHAVIOR_CUES)
        return (
            f'"{cue}" said James.\n'
            f'"{reply}" said Lily.\n\n'
        )
    if rung == "i_notice_you_caught":
        return (
            f'"I quietly hid the {obj_a} behind my back as a surprise." said Lily.\n'
            f'"I notice you are hiding something behind your back, Lily!" said James.\n'
            f'"You noticed! I hid the {obj_a} behind my back as a surprise for you." said Lily.\n\n'
        )

    # Purely non-spatial text-based Theory of Mind rungs (zero rooms, zero physical containers!)
    topic_lbl, old_val, new_val = rng.choice(
        (
            ("the choir song", "Morning Bell", "River Waltz"),
            ("the secret password", "Starlight", "Pinecone"),
            ("tomorrow's lesson", "fractions", "poetry"),
            ("the birthday treat", "lemon cake", "berry tart"),
        )
    )
    if rung == "recursive_belief_outdated":
        return (
            f'"At noon everyone agreed {topic_lbl} would be \'{old_val}\'. Later, {male} and I changed {topic_lbl} to \'{new_val}\', and {male} knows nobody has told {female} yet." said James.\n'
            f'"What does {male} think {female} believes {topic_lbl} is?" asked James.\n'
            f'"{male} thinks {female} still believes {topic_lbl} is \'{old_val}\', because he knows she hasn\'t been told about \'{new_val}\' yet." said Lily.\n\n'
        )
    if rung == "recursive_belief_updated":
        return (
            f'"First {topic_lbl} was \'{old_val}\'. Then while {male} was listening, I told {female} we changed {topic_lbl} to \'{new_val}\', and {female} repeated \'{new_val}\' back." said James.\n'
            f'"What does {male} think {female} believes {topic_lbl} is now?" asked James.\n'
            f'"{male} thinks {female} believes {topic_lbl} is \'{new_val}\', because he heard her confirm the update." said Lily.\n\n'
        )
    if rung == "hidden_motive_pragmatic":
        kind = rng.randint(0, 2)
        if kind == 0:
            return (
                f'"{male} tasted {female}\'s lemonade, winced privately because it was way too sour, and smiled saying, \'Thank you for making this, {female}!\'" said James.\n'
                f'"What did {male} really think, and why did he say thank you?" asked James.\n'
                f'"{male} actually thought the lemonade was too sour, and he thanked {female} politely so he wouldn\'t hurt her feelings." said Lily.\n\n'
            )
        if kind == 1:
            return (
                f'"In their guessing game, {male} drew the weakest card, grinned boldly, and said, \'You can\'t beat my hand!\'" said James.\n'
                f'"What is {male} doing with his words?" asked James.\n'
                f'"{male} is bluffing—he knows his card is weak and is pretending to be confident." said Lily.\n\n'
            )
        return (
            f'"{female} was writing a surprise birthday card for {male}, so when {male} saw her pen she said, \'I am just practicing my handwriting.\'" said James.\n'
            f'"Why didn\'t {female} mention the birthday card?" asked James.\n'
            f'"{female} kept the card secret to protect the birthday surprise for {male}." said Lily.\n\n'
        )
    if rung == "counterfactual_perspective":
        if rng.random() < 0.5:
            return (
                f'"{female} kept her promise to share the storybook with {male}, so {male} felt happy and trusted her." said James.\n'
                f'"If {female} had broken her promise and kept every page to herself instead, how would {male} have felt?" asked James.\n'
                f'"If {female} had broken her promise, {male} would have felt left out and trusted her less." said Lily.\n\n'
            )
        return (
            f'"{male} interrupted {female} while she was speaking, so {female} grew quiet." said James.\n'
            f'"If {male} had waited patiently for {female} to finish instead, what would {female} likely have done?" asked James.\n'
            f'"If {male} had listened patiently, {female} would have felt respected and kept sharing her ideas." said Lily.\n\n'
        )
    if rung == "metacognitive_underdetermined":
        return (
            f'"Clue one: either {male} or {female} hummed the tune. Clue two: whoever hummed the tune loves music—and both {male} and {female} love music!" said James.\n'
            f'"Can you be certain who hummed the tune yet, and why?" asked James.\n'
            f'"No, I cannot be certain yet—both {male} and {female} match the clue, so I need one more discriminating fact." said Lily.\n\n'
        )
    lang = fake_language(rng)
    country = fake_country(rng)
    return (
        f'"Clue one: either {male} or {female} translated the postcard from {country}. Clue two: whoever translated it speaks {lang}, and {male} has never studied {lang} while {female} speaks {lang} fluently." said James.\n'
        f'"Can you be certain who translated the postcard from {country}, and why?" asked James.\n'
        f'"Yes, I can be certain {female} translated it, because the second clue rules out {male}." said Lily.\n\n'
    )


# ---------------------------------------------------------------------------
# 8. Morphosyntax (`morphosyntax`: Gender, Number, and Part-of-Speech Tracking)
# ---------------------------------------------------------------------------

MORPH_TRAIN_GENDER_ROLES: tuple[tuple[str, str, str, str], ...] = (
    ("the niece", "the nephew", "the neighbors", "the gatepost"),
    ("the aunt", "the uncle", "the cousins", "the wheelbarrow"),
    ("the sister", "the brother", "the classmates", "the bookshelf"),
    ("the waitress", "the waiter", "the guests", "the teapot"),
)
MORPH_TRAIN_ZERO_PLURALS: tuple[tuple[str, str, str, str, str], ...] = (
    ("sheep", "in the green meadow", "sleeps", "sleep", "sleeping in the meadow"),
    ("deer", "by the quiet brook", "drinks", "drink", "drinking by the brook"),
    ("fish", "under the lily pad", "swims", "swim", "swimming under the lily pad"),
    ("moose", "near the birch ridge", "stands", "stand", "standing near the birch ridge"),
)
MORPH_TRAIN_IT_THEM: tuple[tuple[str, str, str, str], ...] = (
    ("the silver key", "the dry autumn leaves", "the wooden tray", "Noah"),
    ("the brass bell", "the sleepy field mice", "the wicker basket", "Maya"),
    ("the red apple", "the painted wooden geese", "the stone bench", "Leo"),
    ("the wool mitten", "the smooth white teeth", "the velvet pouch", "Clara"),
)
MORPH_TRAIN_ATTRACTION: tuple[tuple[str, str, str, str, str], ...] = (
    ("basket", "baskets", "ripe cherries", "fresh wool", "waiting by the kitchen door"),
    ("box", "boxes", "colored chalks", "dry sand", "resting on the low shelf"),
    ("jar", "jars", "glass marbles", "warm honey", "shining in the morning sun"),
    ("bundle", "bundles", "pine twigs", "soft hay", "stacked beside the hearth"),
)
MORPH_TRAIN_HOMOGRAPHS: tuple[tuple[str, dict[str, str]], ...] = (
    (
        "light",
        {
            "noun": "The warm light from the hearth filled the cabin.",
            "verb": "Please light the tall candle before dusk.",
            "adjective": "Maya carried a light basket of feathers.",
            "adverb": "Experienced hikers always travel light on steep trails.",
        },
    ),
    (
        "fast",
        {
            "noun": "At sunrise the traveler broke his fast with warm porridge.",
            "verb": "Some villagers fast from dawn until evening.",
            "adjective": "A fast pony trotted across the wooden bridge.",
            "adverb": "Clara ran fast across the snowy courtyard.",
        },
    ),
    (
        "clean",
        {
            "noun": "Give the workbench a thorough clean after painting.",
            "verb": "Let's clean the muddy boots on the porch.",
            "adjective": "Noah folded a clean towel into the drawer.",
            "adverb": "The arrow flew clean through the willow ring.",
        },
    ),
    (
        "round",
        {
            "noun": "The choir sang a cheerful round by the campfire.",
            "verb": "Watch the sailboat round the rocky point.",
            "adjective": "Owen rolled a round marble across the floor.",
            "adverb": "The wooden millwheel spun round all afternoon.",
        },
    ),
)
MORPH_TRAIN_DERIVATIONS: tuple[tuple[str, str, str, str, dict[str, str]], ...] = (
    (
        "quickness",
        "quicken",
        "quick",
        "quickly",
        {
            "noun": "The ___ of the little fox surprised the hounds.",
            "verb": "Drums began to ___ the marchers' lively pace.",
            "adjective": "Noah gave a ___ wave from the hilltop.",
            "adverb": "Maya ___ gathered the scattered pages.",
        },
    ),
    (
        "brightness",
        "brighten",
        "bright",
        "brightly",
        {
            "noun": "The ___ of the morning star guided the boat.",
            "verb": "Fresh daffodils always ___ a rainy kitchen.",
            "adjective": "Clara hung a ___ lantern above the map.",
            "adverb": "The hearth embers glowed ___ in the dark.",
        },
    ),
    (
        "softness",
        "soften",
        "soft",
        "softly",
        {
            "noun": "Lily loved the ___ of the new wool blanket.",
            "verb": "Warm rain will ___ the dry garden soil.",
            "adjective": "A ___ breeze rustled the orchard leaves.",
            "adverb": "Owen spoke ___ so the kitten kept sleeping.",
        },
    ),
    (
        "sharpness",
        "sharpen",
        "sharp",
        "sharply",
        {
            "noun": "The ___ of the winter wind made everyone button up.",
            "verb": "Let's ___ these colored pencils before art class.",
            "adjective": "Watch out for the ___ thorn on that rosebush.",
            "adverb": "The trail turned ___ toward the eastern cliff.",
        },
    ),
)
MORPH_TRAIN_CONTRASTIVE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("water", "Please water [1] the tomato plants with cool water [2].", "first verb, second noun"),
    ("paint", "That blue paint [1] will paint [2] the whole garden gate.", "first noun, second verb"),
    ("fast", "A fast [1] greyhound can sprint remarkably fast [2].", "first adjective, second adverb"),
    ("clean", "The hoop swung clean [1] past the clean [2] white sail.", "first adverb, second adjective"),
)


def _render_morphosyntax_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Synthesize a fresh programmatic Gender, Number, or Part-of-Speech episode (strictly excluding A15 OOD items)."""
    _ = exclude_heldout  # Train banks strictly exclude A15 heldout items (heroine/reindeer/well/right/sweetness/brush)
    rung = rng.choice(
        (
            "gender_pronoun_anaphora",
            "gender_lexical_kinship",
            "gender_multi_hop_swap",
            "number_zero_plural_verb",
            "number_pronoun_it_vs_them",
            "number_attraction_agreement",
            "pos_homograph_disambiguation",
            "pos_derivational_slot",
            "pos_contrastive_role_pair",
        )
    )
    fem = fake_female_name(rng, exclude_heldout=exclude_heldout)
    mal = fake_male_name(rng, exclude_heldout=exclude_heldout, exclude=(fem,))
    grp = rng.choice(("the swallows", "the twins", "the musicians", "the bakers"))

    if rung == "gender_pronoun_anaphora":
        mode = rng.randint(0, 2)
        if mode == 0:
            return (
                f'"{fem} stood beside {mal} near the stone fountain while {grp} practiced nearby. After a moment, she tucked her sketchbook into the canvas bag." said James.\n'
                f'"I tracked who had the sketchbook." said Lily.\n'
                f'"Who tucked the sketchbook into the canvas bag?" asked James.\n'
                f'"{fem}." said Lily.\n\n'
            )
        if mode == 1:
            return (
                f'"{mal} chatted with {fem} near the stone fountain while {grp} practiced nearby. After a moment, he tucked his sketchbook into the canvas bag." said James.\n'
                f'"I tracked who had the sketchbook." said Lily.\n'
                f'"Who tucked the sketchbook into the canvas bag?" asked James.\n'
                f'"{mal}." said Lily.\n\n'
            )
        return (
            f'"{grp.capitalize()} waved to {fem} and {mal} beside the stone fountain. After a moment, they tucked their sketchbooks into the canvas bag." said James.\n'
            f'"I tracked who had the sketchbooks." said Lily.\n'
            f'"Who tucked the sketchbook into the canvas bag?" asked James.\n'
            f'"{grp}." said Lily.\n\n'
        )

    if rung == "gender_lexical_kinship":
        fem_r, mal_r, plr_r, obj_r = rng.choice(MORPH_TRAIN_GENDER_ROLES)
        if rng.random() < 0.5:
            return (
                f'"{fem_r.capitalize()} greeted {mal_r} beside {obj_r} while {plr_r} watched, and then she rang the silver bell." said James.\n'
                f'"Who rang the silver bell?" asked James.\n'
                f'"{fem_r}." said Lily.\n\n'
            )
        return (
            f'"{mal_r.capitalize()} greeted {fem_r} beside {obj_r} while {plr_r} watched, and then he rang the silver bell." said James.\n'
            f'"Who rang the silver bell?" asked James.\n'
            f'"{mal_r}." said Lily.\n\n'
        )

    if rung == "gender_multi_hop_swap":
        item_f, item_m = "the red ribbon", "the wooden flute"
        if rng.random() < 0.5:
            return (
                f'"At first, {fem} held {item_f} and {mal} held {item_m}, while the glass marble stayed in the drawer. Then {fem} traded items with him, and right afterward she set what she was holding onto the bench." said James.\n'
                f'"What did {fem} set onto the bench?" asked James.\n'
                f'"{item_m}." said Lily.\n\n'
            )
        return (
            f'"At first, {fem} held {item_f} and {mal} held {item_m}, while the glass marble stayed in the drawer. Then {fem} traded items with him, and right afterward he set what he was holding onto the bench." said James.\n'
            f'"What did {mal} set onto the bench?" asked James.\n'
            f'"{item_f}." said Lily.\n\n'
        )

    if rung == "number_zero_plural_verb":
        noun, loc, v_sg, v_pl, gerund = rng.choice(MORPH_TRAIN_ZERO_PLURALS)
        is_sg = rng.random() < 0.5
        verb = v_sg if is_sg else v_pl
        ans = f"Exactly one {noun}" if is_sg else f"More than one {noun}"
        return (
            f'"Listen closely to the verb agreement: The {noun} {loc} {verb} quietly at dawn." said James.\n'
            f'"How many {noun} are {gerund}?" asked James.\n'
            f'"{ans}." said Lily.\n\n'
        )

    if rung == "number_pronoun_it_vs_them":
        sg_np, pl_np, cont_np, actor = rng.choice(MORPH_TRAIN_IT_THEM)
        if rng.random() < 0.5:
            return (
                f'"Beside {cont_np} lay {sg_np} and {pl_np}. {actor} picked it up carefully and carried it inside." said James.\n'
                f'"What did {actor} carry inside when the sentence said \'it\'?" asked James.\n'
                f'"{sg_np}." said Lily.\n\n'
            )
        return (
            f'"Beside {cont_np} lay {pl_np} and {sg_np}. {actor} picked them up carefully and carried them inside." said James.\n'
            f'"What did {actor} carry inside when the sentence said \'them\'?" asked James.\n'
            f'"{pl_np}." said Lily.\n\n'
        )

    if rung == "number_attraction_agreement":
        sg_h, pl_h, pl_attr, sg_attr, pred = rng.choice(MORPH_TRAIN_ATTRACTION)
        if rng.random() < 0.5:
            return (
                f'"Fill in the verb that agrees in number with the true subject: \'The {sg_h} of {pl_attr} ___ {pred}.\'" asked James.\n'
                f'"is." said Lily.\n\n'
            )
        return (
            f'"Fill in the verb that agrees in number with the true subject: \'The {pl_h} of {sg_attr} ___ {pred}.\'" asked James.\n'
            f'"are." said Lily.\n\n'
        )

    if rung == "pos_homograph_disambiguation":
        word, by_pos = rng.choice(MORPH_TRAIN_HOMOGRAPHS)
        pos = rng.choice(("noun", "verb", "adjective", "adverb"))
        sent = by_pos[pos]
        return (
            f'"Read this sentence: \'{sent}\' What part of speech is the word \'{word}\' in that sentence?" asked James.\n'
            f'"{pos}." said Lily.\n\n'
        )

    if rung == "pos_derivational_slot":
        n_f, v_f, adj_f, adv_f, frames = rng.choice(MORPH_TRAIN_DERIVATIONS)
        pos = rng.choice(("noun", "verb", "adjective", "adverb"))
        gold = {"noun": n_f, "verb": v_f, "adjective": adj_f, "adverb": adv_f}[pos]
        return (
            f'"Choose the form with the right part of speech to complete this sentence: \'{frames[pos]}\'" asked James.\n'
            f'"{gold}." said Lily.\n\n'
        )

    word, sent, gold = rng.choice(MORPH_TRAIN_CONTRASTIVE_PAIRS)
    return (
        f'"In the sentence \'{sent}\', the word \'{word}\' appears twice. What are its two parts of speech in order?" asked James.\n'
        f'"{gold}." said Lily.\n\n'
    )


# ---------------------------------------------------------------------------
# 9. Pocket Clue (`clue`: Text-Based Hidden-Card Elimination & Pass Deduction)
# ---------------------------------------------------------------------------

CLUE_TRAIN_ITEMS: tuple[str, ...] = (
    "the brass lantern",
    "the velvet ribbon",
    "the wooden whistle",
    "the silver spoon",
)
CLUE_TRAIN_ROOMS: tuple[str, ...] = (
    "the Library",
    "the Kitchen",
    "the Ballroom",
    "the Greenhouse",
)


def _render_clue_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Synthesize a fresh text-based Clue card-elimination or public-pass deduction episode with Faker names."""
    titles = ("Captain", "Doctor", "Lady", "Professor")
    used_ln: set[str] = set()
    suspects: list[str] = []
    for t in titles:
        ln = fake_last_name(rng, exclude_heldout=exclude_heldout, exclude=used_ln)
        used_ln.add(ln)
        suspects.append(f"{t} {ln}")
    items = list(CLUE_TRAIN_ITEMS)
    rooms = list(CLUE_TRAIN_ROOMS)
    p_a = fake_person_name(rng, exclude_heldout=exclude_heldout)
    p_b = fake_person_name(rng, exclude_heldout=exclude_heldout, exclude=(p_a,))
    rng.shuffle(suspects)
    rng.shuffle(items)
    rng.shuffle(rooms)

    rung = rng.choice(("direct_elim", "public_pass", "witnessed_private_show", "joint_envelope"))
    if rung == "direct_elim":
        c_own1, c_own2, c_shown, c_env = suspects[0], suspects[1], suspects[2], suspects[3]
        listing = ", ".join(sorted(suspects))
        return (
            f'"In this Clue game, the four suspect cards are {listing}, and exactly one is sealed inside the Mystery Envelope." said James.\n'
            f'"I am looking at my cards: I hold {c_own1} and {c_own2} in my own hand." said Lily.\n'
            f'"On Turn one, {p_a} privately showed you {c_shown}. Which suspect must be sealed inside the Mystery Envelope?" asked James.\n'
            f'"{c_env}." said Lily.\n\n'
        )
    if rung == "public_pass":
        i_p1, i_p2, i_lily, i_tgt = items[0], items[1], items[2], items[3]
        listing = ", ".join(sorted(items))
        return (
            f'"The four Clue item cards are {listing}, and in this round {p_b} holds exactly one item card." said James.\n'
            f'"I hold {i_lily} in my own hand." said Lily.\n'
            f'"First, {p_a} suggested ({suspects[0]}, {i_p1}, {rooms[0]}) and {p_b} passed. Next, {p_a} suggested ({suspects[0]}, {i_p2}, {rooms[0]}) and {p_b} passed again! Which item card must {p_b} be holding?" asked James.\n'
            f'"{i_tgt}." said Lily.\n\n'
        )
    if rung == "witnessed_private_show":
        s_sug, i_sug, r_sug = suspects[0], items[0], rooms[0]
        return (
            f'"In Clue, every card exists only once. {p_a} just suggested ({s_sug}, {i_sug}, {r_sug}), and {p_b} secretly showed {p_a} one card so nobody else saw its face." said James.\n'
            f'"Aha! I hold both {s_sug} and {r_sug} right here in my own hand!" said Lily.\n'
            f'"Then which exact card did {p_b} secretly show {p_a}?" asked James.\n'
            f'"{i_sug}." said Lily.\n\n'
        )
    s_env, s_e1, s_e2, s_e3 = suspects
    i_env, i_e1, i_e2, i_e3 = items
    r_env, r_e1, r_e2, r_e3 = rooms
    return (
        f'"Time to solve the Clue Mystery Envelope! Suspects: {", ".join(sorted(suspects))}. Items: {", ".join(sorted(items))}. Rooms: {", ".join(sorted(rooms))}." said James.\n'
        f'"In my hand I hold {s_e1}, {s_e2}, {i_e1}, {i_e2}, {r_e1}, and {r_e2}." said Lily.\n'
        f'"And {p_a} just showed us {s_e3}, {i_e3}, and {r_e3}! What is the complete Mystery Envelope solution?" asked James.\n'
        f'"{s_env} with {i_env} in {r_env}." said Lily.\n\n'
    )


# ---------------------------------------------------------------------------
# Unified Stream & Mixed TinyStories + Multi-Subject Blender
# ---------------------------------------------------------------------------

def render_schoolhouse_episode(
    rng: random.Random,
    *,
    subjects: tuple[str, ...] = ALL_SUBJECTS,
    exclude_heldout: bool = True,
    play_style_prob: float = 0.85,
) -> str:
    # 4% grounded multi-turn 1-on-1 small-talk (feelings, plans, greetings) alongside 20% modern plays
    if rng.random() < 0.04:
        ep = _render_grounded_intro_episode(rng)
        return format_episode_play_style(ep) if rng.random() < play_style_prob else ep

    subj = rng.choice(subjects)
    if subj == "math":
        ep = _render_math_or_anchor_episode(rng, exclude_heldout=exclude_heldout)
    elif subj == "spatial":
        ep = _render_spatial_episode(rng)
    elif subj == "science":
        ep = _render_science_episode(rng, exclude_heldout=exclude_heldout)
    elif subj == "history":
        ep = _render_history_episode(rng, exclude_heldout=exclude_heldout)
    elif subj == "english":
        ep = _render_english_episode(rng)
    elif subj == "sel_code":
        ep = _render_sel_code_episode(rng, exclude_heldout=exclude_heldout)
    elif subj == "tom":
        ep = _render_tom_episode(rng, exclude_heldout=exclude_heldout)
    elif subj == "morphosyntax":
        ep = _render_morphosyntax_episode(rng, exclude_heldout=exclude_heldout)
    elif subj == "clue":
        ep = _render_clue_episode(rng, exclude_heldout=exclude_heldout)
    else:
        raise ValueError(f"Unhandled subject {subj!r}")
    return format_episode_play_style(ep) if rng.random() < play_style_prob else ep


def synthesize_schoolhouse_token_stream(
    encode_fn: Callable[[str], list[int] | np.ndarray],
    *,
    seed: int,
    subjects: tuple[str, ...] = ALL_SUBJECTS,
    min_tokens: int = 131_072,
    exclude_heldout: bool = True,
) -> np.ndarray:
    """Synthesize a fresh `uint16` token stream across all requested subjects in RAM."""
    subj_key = ",".join(subjects)
    rng = random.Random(f"diloco:procedural_schoolhouse:v1:{subj_key}:{int(seed)}")
    chunks: list[np.ndarray] = []
    total = 0
    batch_texts: list[str] = []

    while total < min_tokens:
        batch_texts.clear()
        for _ in range(96):
            batch_texts.append(
                render_schoolhouse_episode(rng, subjects=subjects, exclude_heldout=exclude_heldout)
            )
        ids = np.asarray(encode_fn("".join(batch_texts)), dtype=np.uint16)
        chunks.append(ids)
        total += int(ids.size)

    return np.concatenate(chunks, axis=0)


_CACHED_CC0_PLAY_BLOCKS: dict[str, tuple[str, ...]] = {}
_ARCHAIC_PLAY_WORDS = frozenset(
    {
        "thou",
        "thee",
        "thy",
        "thine",
        "hath",
        "doth",
        "art",
        "hast",
        "shalt",
        "wilt",
        "dost",
        "wherefore",
        "methinks",
        "prithee",
        "forsooth",
        "nay",
        "ere",
    }
)
_EXCLUDED_PREMODERN_PLAY_PREFIXES = (
    "william-shakespeare_",
    "christopher-marlowe_",
    "ben-jonson_",
    "john-webster_",
    "john-ford_",
    "thomas-middleton_",
    "philip-massinger_",
    "francis-beaumont_",
    "john-fletcher_",
    "roswitha-of-gandersheim_",
    "zeami-motokiyo_",
    "aeschylus_",
    "sophocles_",
    "euripides_",
    "aristophanes_",
    "moliere_",
    "william-wycherley_",
    "william-congreve_",
    "john-gay_",
    "richard-steele_",
    "oliver-goldsmith_",
    "richard-brinsley-sheridan_",
    "samuel-taylor-coleridge_",
    "philip-james-bailey_",
    "george-macdonald_",
    "henry-van-dyke-jr_",
)


def is_modern_conversational_play(rec) -> bool:
    """Return True iff `rec` is a modern prose drama (no Shakespeare, classical, or archaic diction)."""
    slug = getattr(rec, "slug", "") or ""
    if slug.startswith(_EXCLUDED_PREMODERN_PLAY_PREFIXES):
        return False
    total_words = 0
    archaic_hits = 0
    verse_turns = 0
    total_turns = 0
    for sc in getattr(rec, "scenes", ()):
        for t in getattr(sc, "turns", ()):
            total_turns += 1
            if getattr(t, "is_verse", False):
                verse_turns += 1
            for raw_w in t.text.lower().split():
                total_words += 1
                if raw_w.strip(".,;:!?\"'()—-") in _ARCHAIC_PLAY_WORDS:
                    archaic_hits += 1
    if total_turns == 0 or total_words == 0:
        return False
    # Reject plays that are predominantly verse or use Early Modern / archaic pronouns at the play level.
    if verse_turns / total_turns > 0.15:
        return False
    if archaic_hits / total_words > 0.001:
        return False
    return True


def load_cc0_train_play_blocks(
    plays_jsonl: Path | str | None = None,
    *,
    split_seed: int = 0,
) -> tuple[str, ...]:
    """Load strictly the `train`-split modern CC0 Standard Ebooks prose play scenes in native-BPE turns.

    - Respects `bigbabytalk.chat._stratified_train_val_test_split` (`seed = 0`) on the full corpus first
      so zero `val` or `test` plays ever enter training, then drops Shakespeare, Ancient/Medieval/Restoration/
      18th-century drama, verse plays, and any play with archaic (`thou`/`thee`/`hath`) diction.
    - Renders Turn 1 with post-quote `"..." said <Speaker>.` and Turn 2+ with pre-quote
      `<Speaker> said, "..."` (`Lily` substituted for Speaker B in 35% of 2-speaker scenes),
      aligning 1-to-1 with `chat_big_kid.py`'s native-BPE multi-turn prompt format.
    """
    default_p = Path.home() / ".cache" / "sel" / "standard_ebooks_drama_v1.jsonl"
    p = Path(plays_jsonl) if plays_jsonl is not None else default_p
    if not p.is_file():
        return ()
    cache_key = f"{p.resolve()}:{int(split_seed)}"
    if cache_key in _CACHED_CC0_PLAY_BLOCKS:
        return _CACHED_CC0_PLAY_BLOCKS[cache_key]

    from bigbabytalk.chat import _stratified_train_val_test_split
    from bigbabytalk.standard_ebooks import extract_play_dialogue_blocks, load_cached_se_plays

    plays = load_cached_se_plays(p)
    usable = []
    sft_map: dict[int, list[str]] = {}
    for rec in plays:
        pre_b, sft_b = extract_play_dialogue_blocks(rec, prose_only=True, augment_perspective=False)
        if pre_b and sft_b:
            usable.append(rec)
            sft_map[id(rec)] = sft_b
    if len(usable) < 6:
        return ()

    rng_np = np.random.default_rng(split_seed)
    n_hold = max(1, min(8, len(usable) // 14))

    def _strat_key(play_rec) -> tuple[int, int]:
        blocks = sft_map[id(play_rec)]
        total_c = sum(len(b) for b in blocks)
        words = " ".join(blocks[:24]).lower().split()
        arch = sum(1 for w in words if w.strip(".,;:!?\"'()") in _ARCHAIC_PLAY_WORDS) / max(1, len(words))
        era = 2 if arch >= 0.004 else (1 if arch > 0.0 else 0)
        return (era, total_c)

    tr_plays, _, _ = _stratified_train_val_test_split(usable, _strat_key, n_hold, n_hold, rng_np)
    modern_tr_plays = [rec for rec in tr_plays if is_modern_conversational_play(rec)]

    det_rng = random.Random(f"cc0_plays_native_bpe:{int(split_seed)}")
    rendered: list[str] = []
    for rec in modern_tr_plays:
        for sc in rec.scenes:
            # Merge adjacent prose turns by the same speaker; break at verse or archaic turns
            seg: list[tuple[str, str]] = []
            for t in sc.turns:
                if t.is_verse or len(t.text) < 2 or len(t.text) > 420:
                    if len(seg) >= 3:
                        _emit_play_segment_windows(seg, rendered, det_rng)
                    seg = []
                    continue
                low_words = {w.strip(".,;:!?\"'()") for w in t.text.lower().split()}
                if low_words & _ARCHAIC_PLAY_WORDS:
                    if len(seg) >= 3:
                        _emit_play_segment_windows(seg, rendered, det_rng)
                    seg = []
                    continue
                spk = t.speaker.title() if t.speaker.isupper() else t.speaker
                if seg and seg[-1][0] == spk and len(seg[-1][1]) + len(t.text) < 420:
                    seg[-1] = (spk, f"{seg[-1][1]} {t.text}".strip())
                else:
                    seg.append((spk, t.text))
            if len(seg) >= 3:
                _emit_play_segment_windows(seg, rendered, det_rng)

    out_tuple = tuple(rendered)
    _CACHED_CC0_PLAY_BLOCKS[cache_key] = out_tuple
    return out_tuple


def _emit_play_segment_windows(
    seg: list[tuple[str, str]],
    out: list[str],
    rng: random.Random,
    *,
    win_turns: int = 10,
    stride: int = 8,
) -> None:
    n = len(seg)
    for s0 in range(0, max(1, n - 2), stride):
        chunk = seg[s0 : s0 + win_turns]
        if len(chunk) < 3:
            break
        speakers = list(dict.fromkeys(sp for sp, _ in chunk))
        # In 35% of 2-speaker prose windows, map the second speaker to Lily so `Lily said, "`
        # sees diverse human turn-taking alongside schoolhouse Q&A.
        remap_second = len(speakers) == 2 and speakers[0] != "Lily" and rng.random() < 0.35
        sp_map = {speakers[1]: "Lily"} if remap_second else {}
        lines: list[str] = []
        for idx, (raw_sp, utt) in enumerate(chunk):
            sp = sp_map.get(raw_sp, raw_sp)
            clean_u = utt.replace('"', "'").strip()
            verb = "asked" if clean_u.endswith("?") else "said"
            if idx == 0:
                lines.append(f'"{clean_u}" {verb} {sp}.')
            else:
                lines.append(f'{sp} {verb}, "{clean_u}"')
        out.append("\n".join(lines) + "\n\n")


def synthesize_blended_story_and_subjects_stream(
    story_shard: np.ndarray,
    encode_fn: Callable[[str], list[int] | np.ndarray],
    *,
    seed: int,
    total_tokens: int,
    subject_fraction: float = 0.28,
    plays_fraction: float = 0.0,
    plays_jsonl: Path | str | None = None,
    block_tokens: int = 2048,
    subjects: tuple[str, ...] = ALL_SUBJECTS,
) -> np.ndarray:
    """Interleave contiguous `block_tokens` slices of TinyStories with procedural schoolhouse and CC0 plays.

    Lets a fast Metal/CUDA GPU worker blend TinyStories fluency, multi-subject procedural reasoning
    (`Math, Spatial, Science, History, English, SEL Code, Theory of Mind`), and CC0-1.0 public-domain
    prose theatre dialogues (`plays_fraction`) in native-BPE turn syntax.
    """
    frac = min(0.85, max(0.0, float(subject_fraction)))
    p_frac = min(0.85 - frac, max(0.0, float(plays_fraction)))
    n_story_src = int(story_shard.shape[0])
    rng = random.Random(f"diloco:blended_gpu_stream:v1:{int(seed)}")
    if frac <= 0.0 and p_frac <= 0.0:
        start = rng.randint(0, max(0, n_story_src - total_tokens - 1))
        return np.asarray(story_shard[start : start + total_tokens], dtype=np.uint16)

    subj_stream: np.ndarray | None = None
    if frac > 0.0:
        subj_needed = max(block_tokens * 4, int(total_tokens * frac) + block_tokens * 4)
        subj_stream = synthesize_schoolhouse_token_stream(
            encode_fn,
            seed=seed,
            subjects=subjects,
            min_tokens=subj_needed,
            exclude_heldout=True,
        )

    plays_stream: np.ndarray | None = None
    if p_frac > 0.0:
        play_blocks = load_cc0_train_play_blocks(plays_jsonl)
        if play_blocks:
            plays_needed = max(block_tokens * 4, int(total_tokens * p_frac) + block_tokens * 4)
            p_chunks: list[np.ndarray] = []
            p_tot = 0
            while p_tot < plays_needed:
                sampled = [play_blocks[rng.randrange(len(play_blocks))] for _ in range(48)]
                ids_p = np.asarray(encode_fn("".join(sampled)), dtype=np.uint16)
                p_chunks.append(ids_p)
                p_tot += int(ids_p.size)
            plays_stream = np.concatenate(p_chunks, axis=0)

    out_blocks: list[np.ndarray] = []
    written = 0
    subj_cursor = 0
    plays_cursor = 0
    while written < total_tokens:
        u = rng.random()
        if subj_stream is not None and u < frac and subj_cursor + block_tokens <= int(subj_stream.shape[0]):
            blk = np.asarray(subj_stream[subj_cursor : subj_cursor + block_tokens], dtype=np.uint16)
            subj_cursor += block_tokens
        elif (
            plays_stream is not None
            and u < (frac + p_frac)
            and plays_cursor + block_tokens <= int(plays_stream.shape[0])
        ):
            blk = np.asarray(plays_stream[plays_cursor : plays_cursor + block_tokens], dtype=np.uint16)
            plays_cursor += block_tokens
        else:
            s0 = rng.randint(0, max(0, n_story_src - block_tokens - 1))
            blk = np.asarray(story_shard[s0 : s0 + block_tokens], dtype=np.uint16)
        out_blocks.append(blk)
        written += int(blk.size)

    return np.concatenate(out_blocks, axis=0)[:total_tokens]


# ---------------------------------------------------------------------------
# Held-Out Out-of-Distribution (`A15`) Multi-Subject Evaluation Battery
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HeldoutSubjectProbe:
    subject: str
    label: str
    prompt: str
    correct_continuation: str
    distractors: tuple[str, ...]


def build_heldout_subject_probes() -> tuple[HeldoutSubjectProbe, ...]:
    """Deterministic 4-choice unseen OOD probes across all 6 schoolhouse subjects (`25.0%` floor)."""
    math_4: list[HeldoutMathProbe] = [
        p for p in build_heldout_arithmetic_probes() if p.label in ("7+8", "15-8", "3*6", "12/4")
    ]
    probes: list[HeldoutSubjectProbe] = [
        HeldoutSubjectProbe("math", p.label, p.prompt, p.correct_continuation, p.distractors)
        for p in math_4
    ]
    probes.extend(
        (
            # Spatial (unseen landmark `the glass observatory`, unseen room `attic`)
            HeldoutSubjectProbe(
                "spatial",
                "where_observatory",
                '"The glass observatory sits right north of the harbor." said Lily.\n"What do you want to do?" asked James.\n"Let\'s visit the glass observatory!" said Lily.\n"Where is the glass observatory?" asked James.\n"The glass observatory is',
                " north of the harbor",
                (" south of the harbor", " fun to play with", " a nice cup of tea"),
            ),
            HeldoutSubjectProbe(
                "spatial",
                "object_relocated",
                '"First I placed the silver bell on the table in the hall. Later, Sam carried the silver bell to the trunk in the attic." said James.\n"Where is the silver bell now?" asked James.\n"The silver bell is',
                " on the trunk in the attic",
                (" on the table in the hall", " fun to ring outside", " lost in the river"),
            ),
            # Science (unseen west-light -> east-shadow & unseen steam condensation)
            HeldoutSubjectProbe(
                "science",
                "shadow_west_to_east",
                '"If the setting sun shines from the west onto a tall pine tree, which way does the shadow point?" asked James.\n"Shadows always point away from the light, so the shadow points',
                " east",
                (" west", " north", " up"),
            ),
            HeldoutSubjectProbe(
                "science",
                "condensation_ood",
                '"In science, what happens when hot steam touches a cold glass lid?" asked James.\n"The hot steam cools down and turns back into',
                " liquid water",
                (" solid iron", " dry wood", " bright fire"),
            ),
            # History (unseen printing-press vs. steam-locomotive pair & scrambled timeline)
            HeldoutSubjectProbe(
                "history",
                "press_before_steam",
                '"In human history, which came earlier: building the steam locomotive or building the printing press?" asked James.\n"Building the',
                " printing press came earlier",
                (" steam locomotive came earlier", " space rocket came earlier", " electric computer came earlier"),
            ),
            HeldoutSubjectProbe(
                "history",
                "chronology_first",
                '"Listen to this history note: The bell rang in the tower only after the builders raised the tower walls, which happened right after the miners cut the grey stone. What happened very first?" asked James.\n"First,',
                " the miners cut the grey stone",
                (" the bell rang in the tower", " the builders raised the tower walls", " everyone drank warm tea"),
            ),
            # English (unseen word `fragile` + shrink/grow check)
            HeldoutSubjectProbe(
                "english",
                "shrink_opposite",
                '"In English, what is the opposite of the word shrink?" asked James.\n"The opposite of shrink is',
                " grow",
                (" tiny", " swim", " sleep"),
            ),
            HeldoutSubjectProbe(
                "english",
                "tense_future_full",
                '"Listen carefully to the verb tense: Clara will eat the warm berry pie. Is the pie eaten right now?" asked James.\n"',
                "No, the pie has not been eaten yet",
                ("Yes, the plate is already empty", "That sounds like a fun game", "Let's go swim for five minutes"),
            ),
            # SEL Code (unseen d_model = 96 valid vs. mismatched 96 -> 192)
            HeldoutSubjectProbe(
                "sel_code",
                "sel_valid_96",
                '"Does this SEL code compile? `net = embed(V, 96) >> ffn(96, 192) >> out(96, V)`" asked James.\n"',
                "Yes, that SEL program compiles",
                ("No, that SEL code does not compile", "Let's go to our house", "Shrink!"),
            ),
            HeldoutSubjectProbe(
                "sel_code",
                "sel_mismatch_96",
                '"Does this SEL code compile? `net = embed(V, 96) >> ffn(192, 384) >> out(192, V)`" asked James.\n"',
                "No, that SEL code does not compile",
                ("Yes, that SEL program compiles", "Yay, that sounds like a great day", "Me too, me too"),
            ),
            # Theory of Mind (unseen Caleb/Hazel/cabinet/lockbox/silver telescope false-belief & unintroduced who-am-I)
            HeldoutSubjectProbe(
                "tom",
                "tom_false_belief_ood",
                '"I put the silver telescope in the cabinet, and then I stepped outside while Caleb quietly moved it to the lockbox." said James.\nLily said, "I saw Caleb move it while you were gone."\n"Before anyone told me, what was I thinking—where did I think the silver telescope was?" asked James.\nLily said, "',
                "You were thinking the silver telescope was still in the cabinet",
                (
                    "You were thinking the silver telescope was in the lockbox",
                    "I am Caleb and you are Lily",
                    "Let's go swim in the river",
                ),
            ),
            HeldoutSubjectProbe(
                "tom",
                "tom_who_am_i_unintroduced",
                '"Hello! Let\'s build a tall castle with pillows!" said Visitor.\nLily said, "Hi! I am Lily. That sounds fun!"\n"Who am I?" asked Visitor.\nLily said, "',
                "You haven't told me your name yet",
                (
                    "You are Lily",
                    "He is Hazel",
                    "Yes, that SEL program compiles",
                ),
            ),
            HeldoutSubjectProbe(
                "tom",
                "tom_recursive_belief_nonspatial",
                '"At noon everyone agreed the play\'s title would be \'Silver Lantern\'. Later, Caleb and I changed the play\'s title to \'Winter Flute\', and Caleb knows nobody has told Hazel yet." said James.\n"What does Caleb think Hazel believes the play\'s title is?" asked James.\nLily said, "',
                "Caleb thinks Hazel still believes the play's title is 'Silver Lantern'",
                (
                    "Caleb thinks Hazel already knows the play's title is 'Winter Flute'",
                    "Hazel wrote 'Winter Flute' by herself",
                    "Let's go play tag by the pond",
                ),
            ),
            HeldoutSubjectProbe(
                "tom",
                "tom_metacognitive_underdetermined",
                '"Listen to these two clues: Either Caleb or Hazel wrote the riddle. And whoever wrote the riddle loves rhymes—but both Caleb and Hazel love rhymes!" said James.\n"Can you be certain who wrote the riddle yet, and why?" asked James.\nLily said, "',
                "No, I cannot be certain yet—both Caleb and Hazel fit the clue",
                (
                    "Yes, I am one hundred percent certain Caleb wrote it",
                    "Yes, I am one hundred percent certain Hazel wrote it",
                    "Shrink is the opposite of grow",
                ),
            ),
            # Morphosyntax (unseen lexical gender `the heroine`/`the hero`, zero-plural `reindeer`, & 4-way homograph `well`)
            HeldoutSubjectProbe(
                "morphosyntax",
                "gender_lexical_kinship_ood",
                '"The heroine greeted the hero beside the drawbridge while the villagers watched, and then she rang the silver bell." said James.\n"Who rang the silver bell?" asked James.\nLily said, "',
                "the heroine",
                ("the hero", "the villagers", "the drawbridge"),
            ),
            HeldoutSubjectProbe(
                "morphosyntax",
                "number_zero_plural_ood",
                '"Listen closely to the verb agreement: The reindeer beside the snowy pine graze quietly at dawn." said James.\n"How many reindeer are grazing beside the snowy pine?" asked James.\nLily said, "',
                "More than one reindeer",
                ("Exactly one reindeer", "Zero reindeer", "You cannot tell from English grammar"),
            ),
            HeldoutSubjectProbe(
                "morphosyntax",
                "pos_homograph_well_adverb_ood",
                '"Read this sentence: \'Hazel played the violin melody remarkably well.\' What part of speech is the word \'well\' in that sentence?" asked James.\nLily said, "',
                "adverb",
                ("noun", "verb", "adjective"),
            ),
            HeldoutSubjectProbe(
                "morphosyntax",
                "pos_derivational_sweet_verb_ood",
                '"Choose the form with the right part of speech to complete this sentence: \'A spoonful of honey will ___ the herbal tea.\'" asked James.\nLily said, "',
                "sweeten",
                ("sweetness", "sweet", "sweetly"),
            ),
            # Pocket Clue (unseen Inspector Grey / Countess Rose / Mayor Birch / Scholar Thorne & copper compass / Observatory)
            HeldoutSubjectProbe(
                "clue",
                "clue_direct_elim_ood",
                '"In this Clue game, the four suspect cards are Countess Rose, Inspector Grey, Mayor Birch, Scholar Thorne, and exactly one is sealed inside the Mystery Envelope." said James.\nLily said, "I am looking at my cards: I hold Countess Rose and Mayor Birch in my own hand."\n"On Turn one, Hazel privately showed you Scholar Thorne. Which suspect must be sealed inside the Mystery Envelope?" asked James.\nLily said, "',
                "Inspector Grey",
                ("Scholar Thorne", "Countess Rose", "Mayor Birch"),
            ),
            HeldoutSubjectProbe(
                "clue",
                "clue_witnessed_private_show_ood",
                '"In Clue, every card exists only once. Hazel just suggested (Countess Rose, the copper compass, the Observatory), and Caleb secretly showed Hazel one card so nobody else saw its face." said James.\nLily said, "Aha! I hold both Countess Rose and the Observatory right here in my own hand!"\n"Then which exact card did Caleb secretly show Hazel?" asked James.\nLily said, "',
                "the copper compass",
                ("the Observatory", "Countess Rose", "the ivory key"),
            ),
        )
    )
    return tuple(probes)


def evaluate_heldout_subjects_accuracy(
    params: dict[str, np.ndarray],
    encode_fn: Callable[[str], list[int] | np.ndarray],
    *,
    L: int = 512,
) -> dict[str, object]:
    """Score 4-choice sequence log-likelihood across all 6 unseen subject probes (`25.0%` chance floor)."""
    probes = build_heldout_subject_probes()
    raw_seqs: list[tuple[list[int], int, list[int]]] = []
    probe_offsets: list[tuple[int, int]] = []
    max_needed = 16

    for pr in probes:
        p_ids = [int(x) for x in encode_fn(pr.prompt)]
        cands = (pr.correct_continuation, *pr.distractors)
        start_row = len(raw_seqs)
        for c in cands:
            c_toks = [int(x) for x in encode_fn(c)]
            seq = (p_ids + c_toks)[-(L + 1) :]
            c_eff = c_toks[-max(1, len(seq) - 1) :]
            start_pos = len(seq) - 1 - len(c_eff)
            raw_seqs.append((seq[:-1], start_pos, c_eff))
            max_needed = max(max_needed, len(seq) - 1)
        probe_offsets.append((start_row, len(raw_seqs)))

    L_eval = min(L, max_needed)
    rows = [inp[:L_eval] + ([0] * max(0, L_eval - len(inp))) for inp, _, _ in raw_seqs]
    meta_slices = [(sp, ct) for _, sp, ct in raw_seqs]
    eval_params = dict(params)
    if "posenc0.P" in eval_params and eval_params["posenc0.P"].shape[0] > L_eval:
        eval_params["posenc0.P"] = eval_params["posenc0.P"][:L_eval]

    X = np.asarray(rows, dtype=np.int32)
    all_logits = reference.forward_batch(eval_params, X)  # [N, L_eval, V]

    scores: list[float] = []
    for row_idx, (start_pos, c_toks) in enumerate(meta_slices):
        if not c_toks:
            scores.append(-1e30)
            continue
        logits = all_logits[row_idx]
        ll = 0.0
        for offset, tgt_id in enumerate(c_toks):
            row = logits[start_pos + offset].astype(np.float64)
            m = float(np.max(row))
            log_z = m + float(np.log(np.sum(np.exp(row - m))))
            ll += float(row[tgt_id] - log_z)
        scores.append(ll / float(len(c_toks)))

    hits = 0
    by_subject: dict[str, list[bool]] = {}
    details: list[dict[str, object]] = []
    for idx, (s_idx, e_idx) in enumerate(probe_offsets):
        pr = probes[idx]
        cands = (pr.correct_continuation, *pr.distractors)
        group = scores[s_idx:e_idx]
        best_idx = int(np.argmax(group))
        ok = best_idx == 0
        if ok:
            hits += 1
        by_subject.setdefault(pr.subject, []).append(ok)
        details.append(
            {
                "subject": pr.subject,
                "label": pr.label,
                "correct": ok,
                "picked": cands[best_idx].strip(),
                "expected": pr.correct_continuation.strip(),
            }
        )

    subject_acc = {
        s: round(sum(v) / max(1, len(v)), 4) for s, v in sorted(by_subject.items())
    }
    return {
        "accuracy": hits / max(1, len(probes)),
        "hits": hits,
        "total": len(probes),
        "floor": 0.25,
        "by_subject": subject_acc,
        "details": details,
    }
