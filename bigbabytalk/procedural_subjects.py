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
    PersonEntity,
    fake_city,
    fake_country,
    fake_female_name,
    fake_language,
    fake_last_name,
    fake_male_name,
    fake_named_landmark,
    fake_person,
    fake_person_name,
)
from bigbabytalk.template_grammar import DEFAULT_GRAMMAR
from bigbabytalk.thesaurus import (
    sample_synonym,
    system_connective_words,
    wordnet_concrete_seed_nouns,
    wordnet_monosemous_pos_pools,
    wordnet_reverse_dictionary_entries,
    wordnet_synonym_antonym_entries,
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
    "mental_stack",
    "courtroom",
    "charades_nav",
)

DEFAULT_NON_CODE_SUBJECTS: tuple[str, ...] = tuple(
    s for s in ALL_SUBJECTS if s != "sel_code"
)


def parse_subjects_arg(raw: str, *, include_code: bool = False) -> tuple[str, ...]:
    items = tuple(s.strip().lower() for s in raw.split(",") if s.strip())
    if not items or items in (("all",), ("default",), ("non_code",)):
        if items == ("non_code",) or not include_code:
            return DEFAULT_NON_CODE_SUBJECTS
        return ALL_SUBJECTS
    invalid = [s for s in items if s not in ALL_SUBJECTS]
    if invalid:
        raise ValueError(f"Unknown subject(s) {invalid}; valid choices are {ALL_SUBJECTS}")
    if not include_code and "sel_code" not in raw.lower():
        return tuple(s for s in items if s != "sel_code") or DEFAULT_NON_CODE_SUBJECTS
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


def _sample_asker(rng: random.Random, *, exclude: tuple[str, ...] = ()) -> str:
    return "James" if rng.random() < 0.55 else fake_person_name(rng, exclude_heldout=True, exclude=exclude)


def _render_grounded_intro_episode(rng: random.Random) -> str:
    speaker = _sample_asker(rng)
    city = fake_city(rng)
    mood = rng.choice(("happy and curious", "cheerful", "ready for a puzzle", "focused and glad to chat"))
    activity = rng.choice(
        (
            "building a tall block tower",
            "playing a riddle game",
            "exploring a map",
            "trying a mental stack puzzle",
            "reading a play scene",
        )
    )
    slots = {
        "self_name": "Lily",
        "speaker": speaker,
        "city": city,
        "mood": mood,
        "activity": activity,
    }
    q1 = DEFAULT_GRAMMAR.expand("dyadic.greet_q", rng, slots)
    a1 = DEFAULT_GRAMMAR.expand("dyadic.greet_a", rng, slots)
    q2 = DEFAULT_GRAMMAR.expand("dyadic.followup_q", rng, slots)
    a2 = DEFAULT_GRAMMAR.expand("dyadic.followup_a", rng, slots)
    return (
        DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q1, answer=a1).rstrip()
        + "\n"
        + DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q2, answer=a2)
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
    traveler: PersonEntity = fake_person(rng, exclude_heldout=True)
    speaker = _sample_asker(rng, exclude=(traveler.name,))
    city = fake_city(rng)
    country = fake_country(rng)

    if mode == "world_trip":
        c_from = country
        c_to = fake_country(rng, exclude=(c_from,))
        city_stop = city
        dir1 = rng.choice(("north", "south", "east", "west"))
        opener = DEFAULT_GRAMMAR.expand("_q_opener", rng, {})
        q = (
            f"{opener}{traveler.name} traveled from {c_from} to {c_to}, stopping in {city_stop} "
            f"just {dir1} of the river. Which country did {traveler.subj} reach, and where did {traveler.subj} stop?"
        )
        a = rng.choice(
            (
                f"{traveler.name} reached {c_to} and stopped in {city_stop} ({dir1} of the river).",
                f"{traveler.Subj} traveled to {c_to}, making {traveler.poss} stop in {city_stop}!",
                f"Destination: {c_to}, with {traveler.poss} stop in {city_stop}.",
                f"From {c_from}, {traveler.subj} arrived in {c_to} via {city_stop}.",
            )
        )
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)

    if mode in ("where_followup", "compass_pair"):
        lm_pool = (*LANDMARKS[:6], fake_named_landmark(rng), fake_named_landmark(rng))
        place_a, place_b = rng.sample(lm_pool, 2)
        dir1 = rng.choice(("north", "south", "east", "west"))
        opp = {"north": "south", "south": "north", "east": "west", "west": "east"}[dir1]
        slots = {
            "city": city,
            "country": country,
            "friend": traveler.name,
            "place_a": place_a,
            "place_a_cap": place_a[0].upper() + place_a[1:],
            "place_b": place_b,
            "dir1": dir1,
            "opp_dir": opp,
        }
        setup = DEFAULT_GRAMMAR.expand("spatial.compass_setup", rng, slots)
        q = f"{setup} {DEFAULT_GRAMMAR.expand('spatial.compass_q', rng, slots)}"
        a = DEFAULT_GRAMMAR.expand("spatial.compass_a", rng, slots)
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)

    # Object placement & relocation tracking across rooms with strict gender pronouns
    obj, surf1, room1 = rng.choice(PORTABLE_OBJECTS)
    _, surf2, room2 = rng.choice([x for x in PORTABLE_OBJECTS if x[2] != room1])
    moved = rng.random() < 0.65
    if moved:
        move_clause = f"{traveler.name} carried {traveler.poss} find—the {obj}—to the {surf2} in the {room2}"
        final_surf, final_room = surf2, room2
        reason_clause = f"{traveler.name} moved it there from the {room1}"
    else:
        move_clause = f"{traveler.name} walked into the {room2} empty-handed while leaving it untouched"
        final_surf, final_room = surf1, room1
        reason_clause = f"{traveler.subj} left it undisturbed in the {room1}"
    slots = {
        "speaker": speaker,
        "city": city,
        "obj": obj,
        "surf1": surf1,
        "room1": room1,
        "move_clause": move_clause,
        "final_surf": final_surf,
        "final_room": final_room,
        "reason_clause": reason_clause,
    }
    setup = DEFAULT_GRAMMAR.expand("spatial.reloc_setup", rng, slots)
    q = f"{setup} {DEFAULT_GRAMMAR.expand('spatial.reloc_q', rng, slots)}"
    a = DEFAULT_GRAMMAR.expand("spatial.reloc_a", rng, slots)
    return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)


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
    experimenter = fake_person(rng, exclude_heldout=True)
    speaker = _sample_asker(rng, exclude=(experimenter.name,))
    city = fake_city(rng)

    if topic == "matter_phase":
        transitions = [
            ("solid ice", "warming above freezing", "it melts into liquid water", "heat breaks the rigid crystal lattice"),
            ("liquid water", "chilling below freezing", "it freezes into solid ice", "cooling locks molecules into ice crystals"),
            ("liquid water", "vigorously boiling heat", "it turns into water vapor and steam", "thermal energy vaporizes the liquid"),
        ]
        if not exclude_heldout:
            transitions.append(
                ("hot steam", "contact with a cold lid", "it condenses back into liquid water", "cooling turns vapor back to droplets")
            )
        subject_np, condition_np, outcome, mechanism = rng.choice(transitions)
    elif topic == "shadow_light":
        dirs = [("east", "west"), ("north", "south"), ("south", "north")]
        if not exclude_heldout:
            dirs.append(("west", "east"))
        light_dir, shadow_dir = rng.choice(dirs)
        obj = rng.choice(("an oak tree", "a stone sundial", "a fence post", f"{experimenter.name}'s easel"))
        source = rng.choice(("sunlight", "a lantern beam", "a spotlight"))
        subject_np = obj
        condition_np = f"{source} shining from the {light_dir}"
        outcome = f"the shadow points {shadow_dir}"
        mechanism = f"shadows always project opposite a {light_dir} light source"
    elif topic == "buoyancy":
        item, floats, mechanism = rng.choice(SCIENCE_BUOYANCY)
        subject_np = item
        condition_np = "immersion in a tub of water"
        outcome = f"{item} floats on the surface" if floats else f"{item} sinks to the bottom"
    elif topic == "plants":
        subject_np, condition_np, outcome, mechanism = rng.choice(
            (
                ("a sprouted bean plant", "weeks in a dark closet without light", "the plant fails to make food and wilts", "leaves require light for photosynthesis"),
                ("a garden seedling", "dry soil with zero water", "the seedling cannot grow or sprout", "roots need water to transport nutrients"),
            )
        )
    elif topic == "day_night":
        subject_np = f"{city} on Earth"
        condition_np = "Earth's rotation away from the Sun"
        outcome = f"{city} enters nighttime while the sunlit side has daytime"
        mechanism = "Earth rotates once every twenty-four hours"
    else:
        attracted, non_mag = rng.choice(
            (
                ("an iron nail", "a wooden spoon"),
                ("a steel paperclip", "a glass marble"),
                ("a cobalt latch", "a rubber eraser"),
            )
        )
        subject_np = f"{attracted} alongside {non_mag}"
        condition_np = "a strong bar magnet brought close"
        outcome = f"{attracted} snaps onto the magnet while {non_mag} stays put"
        mechanism = "magnets attract ferromagnetic metals rather than wood, glass, or rubber"

    slots = {
        "friend": experimenter.name,
        "city": city,
        "subject_np": subject_np,
        "condition_np": condition_np,
        "outcome": outcome,
        "outcome_cap": outcome[0].upper() + outcome[1:],
        "mechanism": mechanism,
    }
    q = DEFAULT_GRAMMAR.expand("science.causal_q", rng, slots)
    a = DEFAULT_GRAMMAR.expand("science.causal_a", rng, slots)
    return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)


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
    student = fake_person(rng, exclude_heldout=True)
    speaker = _sample_asker(rng, exclude=(student.name,))
    city = fake_city(rng)

    if mode == "inventions_compare":
        for _ in range(20):
            i, j = sorted(rng.sample(range(len(INVENTION_TIMELINE)), 2))
            if not (exclude_heldout and i == 6 and j == 7):
                break
        early_name, early_use = INVENTION_TIMELINE[i]
        late_name, late_use = INVENTION_TIMELINE[j]
        shown_a, shown_b = (early_name, late_name) if rng.random() < 0.5 else (late_name, early_name)
        slots = {
            "friend": student.name,
            "city": city,
            "item_x": shown_a,
            "item_y": shown_b,
            "early": early_name,
            "early_cap": early_name[0].upper() + early_name[1:],
            "early_use": early_use,
            "late": late_name,
            "late_use": late_use,
        }
        q = DEFAULT_GRAMMAR.expand("history.order_q", rng, slots)
        a = DEFAULT_GRAMMAR.expand("history.order_a", rng, slots)
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)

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
    e0, e1, e2 = events
    if rng.random() < 0.5:
        narration = f"After {e0}, {e1}. Before {e2}, {e1}."
    else:
        narration = f"{e2[0].upper() + e2[1:]} only after {e1}, which happened right after {e0}."
    ask_first = rng.random() < 0.5
    which_end = "first" if ask_first else "last"
    target_event = e0 if ask_first else e2
    slots = {
        "city": city,
        "narration": narration,
        "which_end": which_end,
        "which_end_cap": which_end.capitalize(),
        "target_event": target_event,
        "target_cap": target_event[0].upper() + target_event[1:],
        "e0": e0,
        "e1": e1,
        "e2": e2,
    }
    q = DEFAULT_GRAMMAR.expand("history.dag_q", rng, slots)
    a = DEFAULT_GRAMMAR.expand("history.dag_a", rng, slots)
    return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)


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
    reader = fake_person(rng, exclude_heldout=True)
    speaker = _sample_asker(rng, exclude=(reader.name,))
    city = fake_city(rng)

    if mode == "wordnet_dictionary":
        wn_entries = _get_wordnet_dictionary_entries()
        if wn_entries:
            word, pos_lbl, defn, ant = rng.choice(wn_entries)
            ant_tail = f" (opposite: '{ant}')" if (ant and rng.random() < 0.55) else ""
            slots = {
                "friend": reader.name,
                "city": city,
                "word": word,
                "word_cap": word.capitalize(),
                "pos": pos_lbl,
                "pos_hint": "",
                "defn": defn,
                "ant_tail": ant_tail,
            }
            q = DEFAULT_GRAMMAR.expand("english.dict_q", rng, slots)
            a = DEFAULT_GRAMMAR.expand("english.dict_a", rng, slots)
            return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)
        mode = "definition_and_antonym"

    if mode == "definition_and_antonym":
        word_pos_map = {
            "shrink": "verb",
            "expand": "verb",
            "ancient": "adjective",
            "hollow": "adjective",
            "transparent": "adjective",
            "lantern": "noun",
            "compass": "noun",
            "orchard": "noun",
            "chronicle": "noun",
            "hypothesis": "noun",
        }
        word, meaning, antonym = rng.choice(WORD_DEFINITIONS)
        ant_tail = f", and its opposite is '{antonym}'" if antonym else ""
        slots = {
            "friend": reader.name,
            "city": city,
            "word": word,
            "word_cap": word.capitalize(),
            "pos": word_pos_map.get(word, "word"),
            "pos_hint": "",
            "defn": meaning,
            "ant_tail": ant_tail,
        }
        q = DEFAULT_GRAMMAR.expand("english.dict_q", rng, slots)
        a = DEFAULT_GRAMMAR.expand("english.dict_a", rng, slots)
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)

    if mode == "verb_tense_state":
        tense_scenarios = (
            (
                (f"{reader.name} built the birdhouse.", "built", "past", "Yes, the birdhouse is already finished"),
                (f"{reader.name} is building the birdhouse.", "is building", "present progressive", "Not yet—the birdhouse is currently underway"),
                (f"{reader.name} will build the birdhouse.", "will build", "future", "No, the birdhouse has not been started yet"),
                "Is the birdhouse finished right now?",
            ),
            (
                (f"{reader.name} drank the cup of milk.", "drank", "past", "The cup is empty right now"),
                (f"{reader.name} is drinking the cup of milk.", "is drinking", "present progressive", "The cup is partly full while being sipped"),
                (f"{reader.name} will drink the cup of milk.", "will drink", "future", "The cup is still completely full"),
                "Is the cup full or empty right now?",
            ),
        )
        sc = rng.choice(tense_scenarios)
        clause, verb_form, tense_name, status_ans = sc[rng.randint(0, 2)]
        status_q = sc[3]
        slots = {
            "clause": clause,
            "status_q": status_q,
            "status_q_lower": status_q[0].lower() + status_q[1:],
            "status_ans": status_ans,
            "status_ans_lower": status_ans[0].lower() + status_ans[1:],
            "verb_form": verb_form,
            "tense_name": tense_name,
        }
        q = DEFAULT_GRAMMAR.expand("english.tense_q", rng, slots)
        a = DEFAULT_GRAMMAR.expand("english.tense_a", rng, slots)
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)

    a, b = rng.sample(("kitten", "puppy", "rabbit", "squirrel", "fox"), 2)
    verb = rng.choice(("chased", "helped", "spotted", "followed"))
    if rng.random() < 0.5:
        sent = f"The {a} that {verb} the {b} found an acorn."
        doer, patient = a, b
    else:
        sent = f"The {a} that the {b} {verb} found an acorn."
        doer, patient = b, a
    opener = DEFAULT_GRAMMAR.expand("_q_opener", rng, {})
    q = f"{opener}In '{sent}', who {verb} whom?"
    ans = rng.choice(
        (
            f"The {doer} {verb} the {patient}!",
            f"By relative-clause order, the {doer} did the action to the {patient}.",
            f"Doer: the {doer}; receiver: the {patient}.",
            f"In that clause, the {doer} {verb} the {patient}.",
        )
    )
    return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=ans)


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
    dims = [32, 64, 128, 256] if exclude_heldout else [32, 64, 96, 128, 256]
    dm = rng.choice(dims)
    dh = dm * 2
    speaker = _sample_asker(rng)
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
        slots = {
            "code": one_line,
            "verdict_word": "Yes, that SEL program compiles",
            "verdict_phrase": "Valid SEL—it compiles cleanly",
            "verdict_lower": "it compiles cleanly",
            "reason": reason,
            "fix_tail": "",
        }
        q = DEFAULT_GRAMMAR.expand("sel.compile_q", rng, slots)
        a = DEFAULT_GRAMMAR.expand("sel.compile_a", rng, slots)
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)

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
    fix_tail = ""
    if bug_kind == "dim_mismatch" and rng.random() < 0.55:
        fixed_line = f"net = embed(V, {dm}) >> ffn({dm}, {dh}) >> out({dm}, V)"
        fix_tail = f" (fix width {dm}: `{fixed_line}`)"
    slots = {
        "code": one_line,
        "verdict_word": "No, that SEL code does not compile",
        "verdict_phrase": "Rejected by the SEL check",
        "verdict_lower": "the SEL compiler rejects it",
        "reason": f"a {reason}",
        "fix_tail": fix_tail,
    }
    q = DEFAULT_GRAMMAR.expand("sel.compile_q", rng, slots)
    a = DEFAULT_GRAMMAR.expand("sel.compile_a", rng, slots)
    return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)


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
        "You sound cold and soaked—let's get you a warm blanket and a hot mug of tea right away.",
    ),
    (
        "I keep yawning and rubbing my eyes over this storybook.",
        "You seem really tired, so you are probably ready to rest your eyes and take it easy.",
    ),
    (
        "I keep peeking at the cookie jar on the top shelf.",
        "I can tell you are hoping for a cookie from that jar!",
    ),
    (
        "I am not feeling very well today and I don't really want to think hard.",
        "I am sorry you are not feeling well—please rest up and take it easy while I keep things simple and calm.",
    ),
    (
        "I am pretty tired after working on this all afternoon.",
        "That sounds exhausting—you deserve a quiet break so you can recharge.",
    ),
    (
        "Brr, the cold wind is blowing straight through that open window.",
        "You are hinting that you are chilly and would like the window closed!",
    ),
    (
        "I keep checking my watch and looking down the road for my friend.",
        "You are feeling eager and wondering when your friend is going to arrive.",
    ),
    (
        "We finally solved the bug we were stuck on all morning!",
        "That must feel like such a relief—congratulations on tracking it down!",
    ),
)


def _render_tom_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    containers = TOM_TRAIN_CONTAINERS if exclude_heldout else (*TOM_TRAIN_CONTAINERS, "cabinet", "lockbox")
    objs = TOM_TRAIN_OBJECTS if exclude_heldout else (*TOM_TRAIN_OBJECTS, ("silver telescope", "aimed it at the moon"))

    m_ent = fake_person(rng, gender="male", exclude_heldout=exclude_heldout)
    f_ent = fake_person(rng, gender="female", exclude_heldout=exclude_heldout, exclude=(m_ent.name,))
    s_ent = fake_person(rng, exclude_heldout=exclude_heldout, exclude=(m_ent.name, f_ent.name))
    male, female, speaker = m_ent.name, f_ent.name, s_ent.name
    city = fake_city(rng)
    c1, c2 = rng.sample(containers, 2)
    (obj_a, act_a), (obj_b, _) = rng.sample(objs, 2)
    opener = DEFAULT_GRAMMAR.expand("_q_opener", rng, {})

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
            "dyadic_name_under_correction",
            "de_se_addressed_as_lily",
            "belief_revision_retraction",
            "freeform_false_belief_two_sentence",
            "freeform_witnessed_two_sentence",
            "affective_empathy_dialogue",
            "indirect_pragmatic_request",
        )
    )

    if rung == "freeform_false_belief_two_sentence":
        q = rng.choice(
            (
                f"{speaker} put the {obj_a} inside the {c1} and stepped outside out of sight. While {s_ent.subj} was gone, {male} moved the {obj_a} into the {c2}. Where does {speaker} think the {obj_a} is, and why?",
                f"{speaker} tucked {s_ent.poss} {obj_a} in the {c1} and left the room. Unseen by {speaker}, {female} shifted the {obj_a} over to the {c2}. Where will {speaker} look first for the {obj_a}, and why?",
                f"First {speaker} placed the {obj_a} in the {c1}, then walked outside. Behind {s_ent.poss} back, {male} put the {obj_a} in the {c2}. Which place does {speaker} still believe holds the {obj_a}?",
            )
        )
        a = rng.choice(
            (
                f"{speaker} still thinks the {obj_a} is in the {c1}, because {s_ent.subj} was outside and never saw it moved to the {c2}.",
                f"{speaker} will look in the {c1} first, since {s_ent.subj} did not see {male} move the {obj_a} into the {c2}.",
                f"In the {c1}—{speaker} has a false belief because the move to the {c2} happened out of sight.",
            )
        )
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)

    if rung == "freeform_witnessed_two_sentence":
        q = rng.choice(
            (
                f"{speaker} put the {obj_a} inside the {c1} and stayed right there watching. In plain view of {speaker}, {male} moved the {obj_a} into the {c2}. Where does {speaker} think the {obj_a} is now, and why?",
                f"{speaker} set the {obj_a} in the {c1}, and watched closely as {female} transferred it into the {c2}. Where will {speaker} look for the {obj_a}?",
            )
        )
        a = rng.choice(
            (
                f"{speaker} knows the {obj_a} is in the {c2} now, because {s_ent.subj} stayed and watched it get moved from the {c1}.",
                f"{speaker} will look in the {c2}, since {s_ent.subj} saw the move with {s_ent.poss} own eyes.",
            )
        )
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)

    if rung == "affective_empathy_dialogue":
        real_user = "James" if rng.random() < 0.65 else speaker
        exchanges = (
            (
                "I am not feeling very well today and I am pretty tired.",
                f"I am sorry you are feeling under the weather, {real_user}. Take it slow and get some rest—we don't have to rush anything.",
                "Thanks. Why did you suggest taking it slow?",
                "Because when someone feels tired and unwell, resting helps much more than pushing through.",
            ),
            (
                f"I worked so hard on my model for {female}, and I am nervous she won't like it.",
                "It makes total sense to feel nervous when you care a lot about something you made. Want to tell me your favorite part of it?",
                "How did you know I cared about it?",
                f"You mentioned working hard on it for {female}, and we usually feel nervous about things that really matter to us.",
            ),
            (
                f"{male} promised to meet me at noon, and it is already half past twelve.",
                f"Waiting like that is frustrating—you are probably wondering whether {male} forgot or got delayed along the way.",
                "Yeah, I hope nothing went wrong.",
                f"That shows you care about {male} too, even while feeling disappointed about the wait.",
            ),
        )
        u1, l1, u2, l2 = rng.choice(exchanges)
        v2 = "asked" if u2.endswith("?") else "said"
        return (
            f'"{u1}" said {real_user}.\n'
            f'"{l1}" said Lily.\n'
            f'"{u2}" {v2} {real_user}.\n'
            f'"{l2}" said Lily.\n\n'
        )

    if rung == "indirect_pragmatic_request":
        pairs = (
            (
                f"At dinner {female} looked at the salt shaker right next to {male} and asked, 'Can you reach the salt?' Why did {f_ent.subj} ask that?",
                f"{female} wasn't testing {male}'s arm reach—{f_ent.subj} was politely asking {m_ent.obj} to pass the salt.",
            ),
            (
                f"{male} walked into the noisy room holding a difficult book and asked, 'Is there anywhere quiet around here?' What did {m_ent.subj} actually want?",
                f"{male} wanted either a quiet place to read or for everyone in the room to lower their voices.",
            ),
            (
                f"Before {female}'s surprise party, {male} whispered to {speaker}, 'Don't mention Friday night around {female}!' Why did {male} say that?",
                f"{male} wanted to keep the surprise secret so {female} wouldn't guess {f_ent.poss} party ahead of time.",
            ),
        )
        q, a = rng.choice(pairs)
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)

    if rung == "de_se_addressed_as_lily":
        real_user = "James" if rng.random() < 0.5 else speaker
        topic = rng.choice(("the universe", "the starry sky", "the ocean tides", "the forest trail"))
        return (
            f'"Hello!" said {real_user}.\n'
            f'"Hello! I am Lily. What would you like to explore today?" said Lily.\n'
            f'"{topic.capitalize()}!" said {real_user}.\n'
            f'"And now I have a new friend exploring {topic}!" said Lily.\n'
            f'"No, your name is Lily, silly—my name is {real_user}!" said {real_user}.\n'
            f'"Haha, you are right—my name is Lily, your name is {real_user}, and I am glad you are talking with me!" said Lily.\n\n'
        )

    if rung == "dyadic_name_under_correction":
        real_user = "James" if rng.random() < 0.5 else speaker
        wrong_guess = female if female != real_user else male
        return (
            f'"{opener}Hi! My name is {real_user}." said {real_user}.\n'
            f'"Hi {real_user}! My name is Lily." said Lily.\n'
            f'"Wait—don\'t mix me up with {wrong_guess}; remember, my name is {real_user}, not {wrong_guess}! Who am I, and who are you?" asked {real_user}.\n'
            f'"Your name is {real_user}, and my name is Lily!" said Lily.\n\n'
        )
    if rung == "belief_revision_retraction":
        return (
            f'"First I put the {obj_a} inside the {c1}." said {speaker}.\n'
            f'"Got it, the {obj_a} is in the {c1}." said Lily.\n'
            f'"Oh, wait—I misspoke! I never left the {obj_a} in the {c1}; I actually tucked it inside the {c2}." said {speaker}.\n'
            f'"{opener}Where is the {obj_a} right now?" asked {speaker}.\n'
            f'"It is inside the {c2}, because you corrected yourself!" said Lily.\n\n'
        )

    if rung in ("what_am_i_thinking_false_belief", "what_am_i_thinking_witnessed"):
        saw = rung == "what_am_i_thinking_witnessed"
        vis_clause = (
            f"{s_ent.subj} stayed watching right there"
            if saw
            else f"{s_ent.subj} stepped outside out of sight"
        )
        believed_c = c2 if saw else c1
        why_clause = (
            f"{s_ent.subj} watched {male} move it into the {c2}"
            if saw
            else f"{s_ent.subj} never saw {male} move it out of the {c1}"
        )
        slots = {
            "city": city,
            "actor_a": speaker,
            "actor_b": male,
            "believer": speaker,
            "obj": obj_a,
            "c1": c1,
            "c2": c2,
            "vis_clause": vis_clause,
            "believed_c": believed_c,
            "why_clause": why_clause,
        }
        setup = DEFAULT_GRAMMAR.expand("tom.belief_setup", rng, slots)
        q = f"{setup} {DEFAULT_GRAMMAR.expand('tom.belief_q', rng, slots)}"
        a = DEFAULT_GRAMMAR.expand("tom.belief_a", rng, slots)
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)

    if rung == "who_are_you":
        return (
            f'"{opener}Hello! My name is {speaker}, and {male} is waiting outside." said {speaker}.\n'
            f'"Hi {speaker}! Come on in." said Lily.\n'
            f'"{rng.choice(("Who are you?", "Remind me who you are?", "What is your name?") )}" asked {speaker}.\n'
            f'"{rng.choice(("I am Lily.", "My name is Lily!", f"I am Lily, glad to meet you, {speaker}."))}" said Lily.\n\n'
        )
    if rung == "who_am_i_known":
        return (
            f'"{opener}Hi Lily, my name is {speaker}!" said {speaker}.\n'
            f'"Hi {speaker}! Let\'s try a puzzle together." said Lily.\n'
            f'"Wait—who am I?" asked {speaker}.\n'
            f'"{rng.choice((f"You are {speaker}!", f"Your name is {speaker}.", f"You told me you are {speaker}!"))}" said Lily.\n\n'
        )
    if rung == "who_am_i_unknown":
        unknown_replies = (
            "You haven't told me your name yet! What is your name?",
            "I do not know your name yet because you have not introduced yourself.",
            "You haven't shared your name yet—who are you?",
        )
        return (
            f'"{opener}Hello! Let\'s build a tall tower in {city}!" said Visitor.\n'
            f'"Hi! I am Lily. That sounds fun!" said Lily.\n'
            f'"Who am I?" asked Visitor.\n'
            f'"{rng.choice(unknown_replies)}" said Lily.\n\n'
        )
    if rung == "who_is_he_she":
        ask_he = rng.random() < 0.5
        if ask_he:
            q = f"{opener}{male} stood by the {c1}, while {female} held the {obj_a}. Who is he?"
            a = rng.choice((f"He is {male}, standing by the {c1}.", f"{male}—he is the one by the {c1}."))
        else:
            q = f"{opener}{male} stood by the {c1}, while {female} held the {obj_a}. Who is she?"
            a = rng.choice((f"She is {female}, holding the {obj_a}.", f"{female}—she is holding the {obj_a}."))
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)
    if rung == "what_is_it":
        q = f"{opener}On the table sat a {obj_b} and a {obj_a}. {female} picked up the {obj_a} and {act_a}. What did {f_ent.subj} use?"
        a = rng.choice((f"It is the {obj_a}.", f"{f_ent.Subj} used the {obj_a}!", f"The {obj_a}."))
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)
    if rung == "what_are_you_thinking":
        return (
            f'"I just peeked inside the {c1} in {city} and saw the {obj_a} tucked inside, while the {c2} was empty." said Lily.\n'
            f'"{opener}What are you thinking, Lily?" asked {speaker}.\n'
            f'"{rng.choice((f"I am thinking about the {obj_a} inside the {c1}.", f"On my mind is the {obj_a} tucked in the {c1}!"))}" said Lily.\n\n'
        )
    if rung == "i_notice_you_cue":
        cue, reply = rng.choice(TOM_BEHAVIOR_CUES)
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=f"{opener}{cue}", answer=reply)
    if rung == "i_notice_you_caught":
        return (
            f'"I quietly hid the {obj_a} behind my back as a surprise." said Lily.\n'
            f'"{opener}I notice you are hiding something behind your back, Lily!" said {speaker}.\n'
            f'"{rng.choice((f"You noticed! I hid the {obj_a} as a surprise for you.", f"Good catch—it is the {obj_a} behind my back!"))}" said Lily.\n\n'
        )

    topic_lbl, old_val, new_val = rng.choice(
        (
            ("the choir song", "Morning Bell", "River Waltz"),
            ("the secret password", "Starlight", "Pinecone"),
            ("tomorrow's lesson", "fractions", "poetry"),
            ("the birthday treat", "lemon cake", "berry tart"),
        )
    )
    if rung == "recursive_belief_outdated":
        q = (
            f"{opener}At noon in {city} everyone agreed {topic_lbl} would be '{old_val}'. "
            f"Later, {male} and I changed {topic_lbl} to '{new_val}', and {male} knows nobody has told {female} yet. "
            f"What does {male} think {female} believes {topic_lbl} is?"
        )
        a = rng.choice(
            (
                f"{male} thinks {female} still believes {topic_lbl} is '{old_val}', because {m_ent.subj} knows {f_ent.subj} hasn't been told about '{new_val}'.",
                f"'{old_val}'—{male} knows {female} has not heard the update to '{new_val}' yet.",
            )
        )
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)
    if rung == "recursive_belief_updated":
        q = (
            f"{opener}First {topic_lbl} was '{old_val}'. Then while {male} was listening, "
            f"I told {female} we changed {topic_lbl} to '{new_val}', and {f_ent.subj} repeated '{new_val}' back. "
            f"What does {male} think {female} believes {topic_lbl} is now?"
        )
        a = rng.choice(
            (
                f"{male} thinks {female} believes {topic_lbl} is '{new_val}', because {m_ent.subj} heard {f_ent.obj} confirm the change.",
                f"'{new_val}'—{male} witnessed {female} repeat the updated choice.",
            )
        )
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)
    if rung == "hidden_motive_pragmatic":
        kind = rng.randint(0, 2)
        if kind == 0:
            q = (
                f"{opener}{male} tasted {female}'s lemonade, winced privately because it was too sour, "
                f"and smiled saying, 'Thank you for making this, {female}!' What did {m_ent.subj} really think and why say thanks?"
            )
            a = f"{male} privately found it sour, and {m_ent.subj} thanked {female} kindly to spare {f_ent.poss} feelings."
        elif kind == 1:
            q = (
                f"{opener}In {city}'s card game, {male} drew the weakest card, grinned boldly, and declared, "
                f"'Nobody can beat my hand!' What is {male} doing?"
            )
            a = f"{male} is bluffing—{m_ent.subj} knows {m_ent.poss} card is weak and is projecting confidence."
        else:
            q = (
                f"{opener}{female} was writing a surprise card for {male}, so when {m_ent.subj} saw {f_ent.poss} pen "
                f"{f_ent.subj} claimed, 'Just practicing handwriting.' Why hide the card?"
            )
            a = f"{female} concealed it so {f_ent.subj} could protect the surprise for {male}."
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)
    if rung == "counterfactual_perspective":
        if rng.random() < 0.5:
            q = (
                f"{opener}{female} kept {f_ent.poss} promise to share the book with {male}, so {m_ent.subj} trusted {f_ent.obj}. "
                f"If {female} had broken {f_ent.poss} promise instead, how would {male} have felt?"
            )
            a = f"Had {female} broken {f_ent.poss} promise, {male} would have felt excluded and trusted {f_ent.obj} less."
        else:
            q = (
                f"{opener}{male} interrupted {female} mid-sentence, so {f_ent.subj} fell quiet. "
                f"Had {male} waited patiently for {f_ent.obj} to finish, what would {female} likely have done?"
            )
            a = f"With patient listening from {male}, {female} would have felt respected and kept sharing {f_ent.poss} ideas."
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)
    if rung == "metacognitive_underdetermined":
        q = (
            f"{opener}Clue one: either {male} or {female} hummed the tune in {city}. "
            f"Clue two: whoever hummed it loves music—and both {male} and {female} love music! Can you be certain who hummed it yet?"
        )
        a = f"No, I cannot be certain yet—both {male} and {female} satisfy the clue, so one discriminating fact is still needed."
        return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)
    lang = fake_language(rng)
    country = fake_country(rng)
    q = (
        f"{opener}Clue one: either {male} or {female} translated the postcard from {country}. "
        f"Clue two: the translator speaks {lang}; {male} never studied {lang} while {female} speaks {lang} fluently. Can you be certain who translated it?"
    )
    a = f"Yes—{female} translated the postcard from {country}, because the {lang} clue rules out {male}."
    return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker="James", question=q, answer=a)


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
    """Synthesize a fresh programmatic Gender, Number, or Part-of-Speech episode via `DEFAULT_GRAMMAR`."""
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
            "syntactic_grammatical_subject",
        )
    )
    f_ent = fake_person(rng, gender="female", exclude_heldout=exclude_heldout)
    m_ent = fake_person(rng, gender="male", exclude_heldout=exclude_heldout, exclude=(f_ent.name,))
    fem, mal = f_ent.name, m_ent.name
    speaker = _sample_asker(rng, exclude=(fem, mal))
    grp = rng.choice(("the swallows", "the twins", "the musicians", "the bakers"))

    if rung == "gender_pronoun_anaphora":
        mode = rng.randint(0, 2)
        if mode == 0:
            scene_text = f"{fem} stood beside {mal} near the fountain while {grp} practiced; {f_ent.subj} tucked {f_ent.poss} sketchbook into the bag."
            gold_ans, axis_name, feature_note = fem, "gender", f"'{f_ent.subj}/{f_ent.poss}' binds to {fem}"
        elif mode == 1:
            scene_text = f"{mal} chatted with {fem} near the fountain while {grp} practiced; {m_ent.subj} tucked {m_ent.poss} sketchbook into the bag."
            gold_ans, axis_name, feature_note = mal, "gender", f"'{m_ent.subj}/{m_ent.poss}' binds to {mal}"
        else:
            scene_text = f"{grp.capitalize()} waved to {fem} and {mal} by the fountain; they tucked their sketchbooks into the bag."
            gold_ans, axis_name, feature_note = grp, "number", f"plural 'they/their' binds to {grp}"
        question_text = "Who tucked the sketchbook away?"
    elif rung == "gender_lexical_kinship":
        fem_r, mal_r, plr_r, obj_r = rng.choice(MORPH_TRAIN_GENDER_ROLES)
        if rng.random() < 0.5:
            scene_text = f"{fem_r.capitalize()} greeted {mal_r} beside {obj_r} while {plr_r} watched, and then she rang the bell."
            gold_ans, feature_note = fem_r, f"feminine 'she' matches {fem_r}"
        else:
            scene_text = f"{mal_r.capitalize()} greeted {fem_r} beside {obj_r} while {plr_r} watched, and then he rang the bell."
            gold_ans, feature_note = mal_r, f"masculine 'he' matches {mal_r}"
        axis_name, question_text = "gender", "Who rang the bell?"
    elif rung == "gender_multi_hop_swap":
        item_f, item_m = "the red ribbon", "the wooden flute"
        if rng.random() < 0.5:
            scene_text = f"{fem} held {item_f} and {mal} held {item_m}; {fem} traded items with {m_ent.obj}, and {f_ent.subj} set what {f_ent.subj} held onto the bench."
            question_text, gold_ans, feature_note = f"What did {fem} set onto the bench?", item_m, f"after trading with {mal}, {f_ent.subj} held {item_m}"
        else:
            scene_text = f"{fem} held {item_f} and {mal} held {item_m}; {fem} traded items with {m_ent.obj}, and {m_ent.subj} set what {m_ent.subj} held onto the bench."
            question_text, gold_ans, feature_note = f"What did {mal} set onto the bench?", item_f, f"after trading with {fem}, {m_ent.subj} held {item_f}"
        axis_name = "gender"
    elif rung == "number_zero_plural_verb":
        noun, loc, v_sg, v_pl, gerund = rng.choice(MORPH_TRAIN_ZERO_PLURALS)
        is_sg = rng.random() < 0.5
        verb = v_sg if is_sg else v_pl
        scene_text = f"The {noun} {loc} {verb} quietly at dawn."
        question_text = f"How many {noun} are {gerund}?"
        gold_ans = f"Exactly one {noun}" if is_sg else f"More than one {noun}"
        axis_name, feature_note = "number", f"verb '{verb}' marks {'singular' if is_sg else 'plural'} agreement"
    elif rung == "number_pronoun_it_vs_them":
        sg_np, pl_np, cont_np, _ = rng.choice(MORPH_TRAIN_IT_THEM)
        actor = fake_person(rng, exclude_heldout=exclude_heldout, exclude=(fem, mal))
        if rng.random() < 0.5:
            scene_text = f"Beside {cont_np} lay {sg_np} and {pl_np}. {actor.name} picked it up carefully."
            question_text, gold_ans, feature_note = f"What did {actor.name} pick up with 'it'?", sg_np, "singular 'it' selects the singular noun phrase"
        else:
            scene_text = f"Beside {cont_np} lay {pl_np} and {sg_np}. {actor.name} picked them up carefully."
            question_text, gold_ans, feature_note = f"What did {actor.name} pick up with 'them'?", pl_np, "plural 'them' selects the plural noun phrase"
        axis_name = "number"
    elif rung == "number_attraction_agreement":
        sg_h, pl_h, pl_attr, sg_attr, pred = rng.choice(MORPH_TRAIN_ATTRACTION)
        if rng.random() < 0.5:
            scene_text = f"The {sg_h} of {pl_attr} ___ {pred}."
            gold_ans, feature_note = "is", f"singular head '{sg_h}' governs singular 'is' despite plural '{pl_attr}'"
        else:
            scene_text = f"The {pl_h} of {sg_attr} ___ {pred}."
            gold_ans, feature_note = "are", f"plural head '{pl_h}' governs plural 'are' despite '{sg_attr}'"
        axis_name, question_text = "number", "Which verb agrees with the head noun?"
    elif rung == "pos_homograph_disambiguation":
        word, by_pos = rng.choice(MORPH_TRAIN_HOMOGRAPHS)
        pos = rng.choice(("noun", "verb", "adjective", "adverb"))
        scene_text = by_pos[pos].replace("Maya", fem).replace("Clara", fem).replace("Noah", mal).replace("Owen", mal)
        question_text = f"What part of speech is '{word}' there?"
        gold_ans, axis_name, feature_note = pos, "part-of-speech", f"'{word}' occupies a {pos} syntactic slot"
    elif rung == "pos_derivational_slot":
        n_f, v_f, adj_f, adv_f, frames = rng.choice(MORPH_TRAIN_DERIVATIONS)
        pos = rng.choice(("noun", "verb", "adjective", "adverb"))
        gold_ans = {"noun": n_f, "verb": v_f, "adjective": adj_f, "adverb": adv_f}[pos]
        scene_text = frames[pos].replace("Maya", fem).replace("Clara", fem).replace("Noah", mal).replace("Owen", mal)
        question_text = "Which derived word form fits the blank?"
        axis_name, feature_note = "part-of-speech", f"the blank requires a {pos} ('{gold_ans}')"
    elif rung == "pos_contrastive_role_pair":
        word, scene_text, gold_ans = rng.choice(MORPH_TRAIN_CONTRASTIVE_PAIRS)
        question_text = f"What are the two parts of speech of '{word}' in order?"
        axis_name, feature_note = "part-of-speech", f"occurrence [1] and [2] fill {gold_ans} roles"
    else:
        if rng.random() < 0.5:
            scene_text = f"Beside the stone bridge, {fem} was thanked warmly by {mal} after the concert."
            gold_ans, feature_note = fem, f"in passive voice '{fem} was thanked by {mal}', {fem} is the grammatical subject even though {mal} is the agent"
        else:
            scene_text = f"Across the sunny courtyard, {mal} greeted {fem} near the wooden bench."
            gold_ans, feature_note = mal, f"in active voice '{mal} greeted {fem}', {mal} occupies the grammatical subject slot before the verb"
        axis_name, question_text = "grammatical subject", "Who is the grammatical subject of that sentence?"

    slots = {
        "scene_text": scene_text,
        "question_text": question_text,
        "question_lower": question_text[0].lower() + question_text[1:],
        "gold_ans": gold_ans,
        "gold_ans_cap": gold_ans[0].upper() + gold_ans[1:],
        "axis_name": axis_name,
        "feature_note": feature_note,
    }
    q = DEFAULT_GRAMMAR.expand("morph.probe_q", rng, slots)
    a = DEFAULT_GRAMMAR.expand("morph.probe_a", rng, slots)
    return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)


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
    """Synthesize a fresh text-based Clue card-elimination or public-pass deduction episode via `DEFAULT_GRAMMAR`."""
    titles = ("Captain", "Doctor", "Lady", "Professor")
    used_ln: set[str] = set()
    suspects: list[str] = []
    for t in titles:
        ln = fake_last_name(rng, exclude_heldout=exclude_heldout, exclude=used_ln)
        used_ln.add(ln)
        suspects.append(f"{t} {ln}")
    items = list(CLUE_TRAIN_ITEMS)
    rooms = list(CLUE_TRAIN_ROOMS)
    pa = fake_person(rng, exclude_heldout=exclude_heldout)
    pb = fake_person(rng, exclude_heldout=exclude_heldout, exclude=(pa.name,))
    speaker = _sample_asker(rng, exclude=(pa.name, pb.name))
    city = fake_city(rng)
    rng.shuffle(suspects)
    rng.shuffle(items)
    rng.shuffle(rooms)

    rung = rng.choice(("direct_elim", "public_pass", "witnessed_private_show", "joint_envelope"))
    if rung == "direct_elim":
        c_own1, c_own2, c_shown, c_env = suspects[0], suspects[1], suspects[2], suspects[3]
        deck_str = ", ".join(sorted(suspects))
        evidence_str = f"Lily holds {c_own1} and {c_own2}, and {pa.name} privately showed {c_shown}."
        clue_question = "Which suspect is inside the Mystery Envelope?"
        gold_card = c_env
        elim_reason = f"{c_own1}, {c_own2}, and {c_shown} are accounted for"
    elif rung == "public_pass":
        i_p1, i_p2, i_lily, i_tgt = items[0], items[1], items[2], items[3]
        deck_str = ", ".join(sorted(items))
        evidence_str = (
            f"{pb.name} holds one item card, Lily holds {i_lily}, and {pb.name} passed on both "
            f"({suspects[0]}, {i_p1}, {rooms[0]}) and ({suspects[0]}, {i_p2}, {rooms[0]})."
        )
        clue_question = f"Which item card does {pb.name} hold?"
        gold_card = i_tgt
        elim_reason = f"{pb.subj} passed on {i_p1} and {i_p2} while Lily holds {i_lily}"
    elif rung == "witnessed_private_show":
        s_sug, i_sug, r_sug = suspects[0], items[0], rooms[0]
        deck_str = f"{s_sug}, {i_sug}, {r_sug}"
        evidence_str = (
            f"{pa.name} suggested ({s_sug}, {i_sug}, {r_sug}), {pb.name} secretly showed {pa.obj} one card, "
            f"and Lily holds both {s_sug} and {r_sug}."
        )
        clue_question = f"Which card did {pb.name} secretly show {pa.name}?"
        gold_card = i_sug
        elim_reason = f"Lily holds {s_sug} and {r_sug}, leaving only {i_sug}"
    else:
        s_env, s_e1, s_e2, s_e3 = suspects
        i_env, i_e1, i_e2, i_e3 = items
        r_env, r_e1, r_e2, r_e3 = rooms
        deck_str = f"4 suspects, 4 items, 4 rooms"
        evidence_str = (
            f"Suspects: {', '.join(sorted(suspects))}; Items: {', '.join(sorted(items))}; Rooms: {', '.join(sorted(rooms))}. "
            f"Lily holds {s_e1}, {s_e2}, {i_e1}, {i_e2}, {r_e1}, {r_e2}, and {pa.name} showed {s_e3}, {i_e3}, {r_e3}."
        )
        clue_question = "What is the full Mystery Envelope solution?"
        gold_card = f"{s_env} with {i_env} in {r_env}"
        elim_reason = "the other three cards in every category are eliminated"

    slots = {
        "city": city,
        "deck_str": deck_str,
        "evidence_str": evidence_str,
        "clue_question": clue_question,
        "gold_card": gold_card,
        "elim_reason": elim_reason,
    }
    q = DEFAULT_GRAMMAR.expand("clue.deduce_q", rng, slots)
    a = DEFAULT_GRAMMAR.expand("clue.deduce_a", rng, slots)
    return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)


# ---------------------------------------------------------------------------
# 10. Mental LIFO Stack & Nested Subgoal Return (`mental_stack`, Animal 18)
# ---------------------------------------------------------------------------

STACK_TRAIN_TOKENS: tuple[str, ...] = (
    "Acorn", "Beacon", "Cedar", "Drift", "Ember", "Falcon", "Harbor", "Lantern",
)
STACK_TRAIN_SUBGOALS: tuple[str, ...] = (
    "mending the sail",
    "finding the needle",
    "lighting the candle",
    "unlocking the drawer",
    "sorting the keys",
    "drying the matches",
)
STACK_TRAIN_CONTAINERS: tuple[str, ...] = (
    "the cedar chest", "the velvet bag", "the brass locket", "the paper folder", "the tin canister",
)
# Strictly withheld OOD tokens/subgoals/containers for `mental_stack` probes:
# Quartz, Summit, Tundra, Velvet, Willow, Zephyr, Cobalt, Prism / charting the reef / walnut trunk


def _render_mental_stack_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Synthesize a fresh LIFO Mental Stack or nested subgoal/container/clause episode (`SYM_LIFO_STACK`)."""
    _ = exclude_heldout  # Train pools are strictly disjoint from Quartz/Summit/Tundra/Velvet & charting the reef
    actor = fake_person(rng, exclude_heldout=exclude_heldout)
    speaker = _sample_asker(rng, exclude=(actor.name,))
    city = fake_city(rng)
    rung = rng.choice(("push_pop", "nested_subgoal", "nested_dyck", "center_embedded"))

    if rung == "push_pop":
        a, b, c, d = rng.sample(STACK_TRAIN_TOKENS, 4)
        pat = rng.randint(0, 3)
        if pat == 0:
            ops = (("push", a), ("push", b), ("push", c), ("pop", ""), ("push", d), ("pop", ""))
        elif pat == 1:
            ops = (("push", a), ("push", b), ("pop", ""), ("push", c), ("push", d), ("pop", ""), ("pop", ""))
        elif pat == 2:
            ops = (("push", a), ("push", b), ("pop", ""), ("push", c), ("push", d), ("pop", ""))
        else:
            ops = (("push", a), ("pop", ""), ("push", b), ("push", c), ("pop", ""), ("push", d))
        stack: list[str] = []
        step_strs: list[str] = []
        popped_list: list[str] = []
        for kind, val in ops:
            if kind == "push":
                stack.append(val)
                step_strs.append(f"push {val}")
            else:
                popped_list.append(stack.pop())
                step_strs.append("pop top")
        top_item = stack[-1]
        ops_trace = ", then ".join(step_strs) + "."
        stack_question = "Which item sits on top of the stack now?"
        stack_reason = f"popping removed {' and '.join(popped_list)} in LIFO order, leaving {top_item} on top"
    elif rung == "nested_subgoal":
        t0, t1, t2, t3 = rng.sample(STACK_TRAIN_SUBGOALS, 4)
        if rng.random() < 0.5:
            ops_trace = (
                f"{actor.name} started {t0}, paused {actor.poss} work to start {t1}, paused again for {t2} "
                f"and finished that immediate step, then paused for {t3} and finished that step too."
            )
            top_item = t1
            stack_reason = f"both {t2} and {t3} popped off {actor.poss} task stack, returning to {t1}"
        else:
            ops_trace = (
                f"{actor.name} began {t0}, paused {actor.poss} work for {t1} and finished it, "
                f"then paused for {t2} and finished that side task too."
            )
            top_item = t0
            stack_reason = f"side steps {t1} and {t2} completed and popped, resuming {t0}"
        stack_question = f"Which paused task does {actor.subj} resume next?"
    elif rung == "nested_dyck":
        c0, c1, c2, c3 = rng.sample(STACK_TRAIN_CONTAINERS, 4)
        if rng.random() < 0.5:
            ops_trace = (
                f"{actor.name} opened {c0}, opened {c1} inside it and closed the innermost one, "
                f"then opened {c2}, opened {c3} inside it, and closed the innermost one."
            )
            top_item = c2
            stack_reason = f"{c1} and {c3} were closed inside-out, leaving {c2} as the innermost open container"
        else:
            ops_trace = (
                f"{actor.name} opened {c0}, opened {c1} inside it, opened {c2} inside that, "
                f"and then closed the two innermost open containers in order."
            )
            top_item = c0
            stack_reason = f"closing {c2} then {c1} unwinds back to outermost open {c0}"
        stack_question = f"Which still-open container must {actor.name} close next?"
    else:
        p1 = fake_person(rng, exclude_heldout=exclude_heldout, exclude=(actor.name, speaker))
        p2 = fake_person(rng, exclude_heldout=exclude_heldout, exclude=(actor.name, speaker, p1.name))
        p3 = fake_person(rng, exclude_heldout=exclude_heldout, exclude=(actor.name, speaker, p1.name, p2.name))
        ops_trace = (
            f"'{actor.name}, whom {p1.name}—right after {p2.name} greeted {p3.name}—encouraged, rang the bell.'"
        )
        stack_question = "Unwinding the nested clauses, who rang the bell?"
        top_item = actor.name
        stack_reason = f"popping the inner clauses leaves outer subject {actor.name} linked to 'rang the bell'"

    slots = {
        "city": city,
        "actor": actor.name,
        "ops_trace": ops_trace,
        "stack_question": stack_question,
        "top_item": top_item,
        "top_item_cap": top_item[0].upper() + top_item[1:],
        "stack_reason": stack_reason,
    }
    q = DEFAULT_GRAMMAR.expand("stack.lifo_q", rng, slots)
    a = DEFAULT_GRAMMAR.expand("stack.lifo_a", rng, slots)
    return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)


# ---------------------------------------------------------------------------
# 11. Courtroom Persuasion, Cross-Examination & Judicial Proof (`courtroom`, Animal 19)
# ---------------------------------------------------------------------------

COURTROOM_TRAIN_CASES: tuple[tuple[str, str, str, str], ...] = (
    (
        "breaking the clocktower glass at noon",
        "muddy bootprints were outside the clocktower stairs",
        "the signed harbor ferry log proves the accused sailed across the bay from eleven until two",
        "complaining last week about loud clocktower chimes",
    ),
    (
        "taking the bakery's brass scales at dusk",
        "someone in a dark cloak walked near the alley around sunset",
        "timestamped foundry receipts show the accused was ten miles north picking up iron hinges at sunset",
        "owning brass weights in a home workshop",
    ),
    (
        "leaving the orchard floodgate open overnight",
        "the accused walked past the ditch before supper",
        "the water-warden's seal log records the floodgate lock was intact at midnight while the accused slept at the inn",
        "saying the lower apple trees needed water",
    ),
    (
        "misplacing the guild's ledgers on Tuesday",
        "the accused was the last clerk on the afternoon roster",
        "the vault key register proves the treasurer locked the ledgers inside the iron safe at noon Tuesday",
        "borrowing blank parchment for arithmetic practice",
    ),
)
# Strictly withheld OOD dockets for `courtroom` probes: conservatory skylight / horologist bell clapper


def _render_courtroom_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Synthesize a fresh Courtroom Persuasion, Cross-Examination, or Judicial Verdict episode (`SYM_COURTROOM`)."""
    defendant = fake_person(rng, exclude_heldout=exclude_heldout)
    witness = fake_person(rng, exclude_heldout=exclude_heldout, exclude=(defendant.name,))
    alt_suspect = fake_person(rng, exclude_heldout=exclude_heldout, exclude=(defendant.name, witness.name))
    speaker = _sample_asker(rng, exclude=(defendant.name, witness.name, alt_suspect.name))
    judge = fake_last_name(rng, exclude_heldout=exclude_heldout)
    city = fake_city(rng)
    charge, pros_claim, alibi_fact, weak_point = rng.choice(COURTROOM_TRAIN_CASES)
    rung = rng.choice(("closing_persuasion", "cross_exam_impeach", "debate_judge", "burden_of_proof"))

    if rung == "closing_persuasion":
        case_summary = (
            f"{defendant.name} faces a claim of {charge} after {pros_claim}. "
            f"Defense discovery holds two options: (A) praise Magistrate {judge}'s wisdom and {defendant.name}'s kindness, "
            f"or (B) cite verified evidence that {alibi_fact} (rather than mentioning {weak_point})."
        )
        trial_question = f"Which closing argument will rationally persuade the court to acquit {defendant.name}?"
        ruling_core = f"Cite Exhibit B showing {alibi_fact}"
        proof_reason = f"verified physical timeline proof refutes opportunity for {defendant.name}, whereas flattery carries zero evidentiary weight"
    elif rung == "cross_exam_impeach":
        if rng.random() < 0.5:
            case_summary = (
                f"witness {witness.name} claims {witness.subj} read {defendant.name}'s initials through the cellar vault window by moonlight, "
                f"yet architectural Exhibit B certifies the underground vault has zero windows."
            )
            ruling_core = f"Impeach {witness.name} with Exhibit B's windowless vault plan"
            proof_reason = f"a windowless underground vault makes {witness.poss} moonlight sighting physically impossible without needing personal attacks"
        else:
            case_summary = (
                f"witness {witness.name} testifies {witness.subj} saw {defendant.name} unlock the north gate at noon sharp, "
                f"yet locksmith Exhibit C proves no lock was installed on that gate until six p.m."
            )
            ruling_core = f"Impeach {witness.name} using locksmith Exhibit C"
            proof_reason = f"the lock did not exist at noon, refuting {witness.poss} timeline objectively"
        trial_question = f"How should Counsel impeach {witness.name}'s testimony?"
    elif rung == "debate_judge":
        if rng.random() < 0.5:
            case_summary = (
                f"the Prosecutor shouts with dramatic certainty that rumor blames {defendant.name} for {charge}, "
                f"while Defense Counsel calmly presents certified logs proving {alibi_fact}."
            )
            ruling_core = f"Acquit {defendant.name} in favor of Defense Counsel"
            proof_reason = f"verified alibi records outweigh confident prosecutorial bluster and rumor"
        else:
            case_summary = (
                f"the Prosecutor presents badge logs, tool striations, and {witness.name}'s timestamped entry placing {defendant.name} alone at the breach, "
                f"while Defense Counsel offers only florid emotional praise of {defendant.poss} character."
            )
            ruling_core = f"Hold {defendant.name} liable on the Prosecutor's proof"
            proof_reason = f"corroborated physical evidence outweighs eloquent emotional appeals"
        trial_question = "Weighing proof over rhetoric, how should the Judge rule?"
    else:
        if rng.random() < 0.5:
            case_summary = (
                f"the sole clue is a muddy bootprint in the corridor, and stipulated records show both "
                f"{defendant.name} and {alt_suspect.name} wear that exact boot size and worked there."
            )
            ruling_core = f"Rule not proven by reasonable doubt for {defendant.name}"
            proof_reason = f"the evidence fits {defendant.name} and {alt_suspect.name} equally, failing the burden of proof"
        else:
            case_summary = (
                f"zero physical evidence exists, and {witness.name} merely repeats a secondhand tavern rumor about {defendant.name}."
            )
            ruling_core = f"Dismiss the charge against {defendant.name} as uncorroborated hearsay"
            proof_reason = f"secondhand rumor without physical or direct eyewitness proof is legally insufficient"
        trial_question = "Under strict burden of proof, what verdict is required?"

    slots = {
        "city": city,
        "judge": judge,
        "case_summary": case_summary,
        "trial_question": trial_question,
        "ruling_core": ruling_core,
        "ruling_lower": ruling_core[0].lower() + ruling_core[1:],
        "proof_reason": proof_reason,
    }
    q = DEFAULT_GRAMMAR.expand("courtroom.persuade_q", rng, slots)
    a = DEFAULT_GRAMMAR.expand("courtroom.persuade_a", rng, slots)
    return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)


# ---------------------------------------------------------------------------
# 12. 2-Player Taboo Charades & Signed-Point World Navigation (`charades_nav`, Animal 21)
# ---------------------------------------------------------------------------

CHARADES_TRAIN_DESTINATIONS: tuple[tuple[str, str, str], ...] = (
    ("the greenhouse", "the glass-roofed room where warm mist waters potted ferns", "the smoky forge"),
    ("the windmill", "the tall tower whose canvas sails spin to grind grain", "the flooded quarry"),
    ("the bakery", "the warm brick room smelling of rising dough and loaves", "the icy cistern"),
    ("the library", "the quiet hall lined with leather books and reading lamps", "the noisy sawmill"),
)
CHARADES_TRAIN_HAZARDS: tuple[tuple[str, str], ...] = (
    ("cross the oak plank and pull the brass handle", "step on the wet moss or touch the red wire"),
    ("take the lantern pass and knock twice on the cedar door", "open the iron trapdoor or ring the cracked bell"),
)
# Strictly withheld OOD landmarks & hazards: observatory / roaring foundry & granite steps / crimson cord


def _render_charades_nav_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Synthesize a fresh 2-player Taboo Charades & Signed-Point (`+10/-10`) navigation episode."""
    director = fake_person(rng, exclude_heldout=exclude_heldout)
    partner = fake_person(rng, exclude_heldout=exclude_heldout, exclude=(director.name,))
    speaker = _sample_asker(rng, exclude=(director.name, partner.name))
    city = fake_city(rng)
    rung = rng.choice(("taboo_landmark", "negation_hazard", "conditional_rule", "point_ledger"))

    if rung == "taboo_landmark":
        target, clue_desc, hazard_room = rng.choice(CHARADES_TRAIN_DESTINATIONS)
        nav_clue = (
            f"without saying the secret room's name, walk to {clue_desc}, and stay out of {hazard_room}."
        )
        nav_question = "Which move earns +10 points instead of losing 10 points?"
        nav_move = f"Enter {target}"
        nav_reason = f"{clue_desc} identifies {target}, whereas {hazard_room} deducts 10 points"
    elif rung == "negation_hazard":
        safe_act, banned_act = rng.choice(CHARADES_TRAIN_HAZARDS)
        nav_clue = f"please {safe_act}, and do NOT {banned_act}."
        nav_question = f"What must {partner.name} do to gain +10 points?"
        nav_move = safe_act[0].upper() + safe_act[1:]
        nav_reason = f"following the positive route gains +10 points while avoiding '{banned_act}' prevents a 10-point loss"
    elif rung == "conditional_rule":
        if rng.random() < 0.5:
            nav_clue = (
                "if the courtyard flag is green, walk through the east archway; if the flag is gold, wait beside the stone well. "
                "Right now the courtyard flag is gold."
            )
            nav_move = "Wait beside the stone well"
            nav_reason = "the gold flag activates the second branch (+10 points), whereas the east archway loses 10 points"
        else:
            nav_clue = (
                "if the lantern burns blue, row across the calm canal; if the lantern is unlit, shelter inside the boathouse. "
                "Right now the lantern burns blue."
            )
            nav_move = "Row across the calm canal"
            nav_reason = "the blue lantern triggers the first branch for +10 points"
        nav_question = f"Which action earns {partner.name} +10 points?"
    else:
        pattern = rng.choice(((True, True, True, "+30 points"), (True, False, True, "+10 points"), (False, True, False, "-10 points")))
        s1 = "followed Turn 1 (+10)" if pattern[0] else "broke Turn 1 (-10)"
        s2 = "followed Turn 2 (+10)" if pattern[1] else "broke Turn 2 (-10)"
        s3 = "followed Turn 3 (+10)" if pattern[2] else "broke Turn 3 (-10)"
        nav_clue = f"{partner.name} started at 0 points, {s1}, {s2}, and {s3}."
        nav_question = "What is the team's net navigation score after Turn 3?"
        nav_move = f"The final score is {pattern[3]}"
        nav_reason = f"summing {s1}, {s2}, and {s3} from 0 yields {pattern[3]}"

    slots = {
        "city": city,
        "director": director.name,
        "nav_clue": nav_clue,
        "nav_question": nav_question,
        "nav_move": nav_move,
        "nav_move_lower": nav_move[0].lower() + nav_move[1:],
        "nav_reason": nav_reason,
    }
    q = DEFAULT_GRAMMAR.expand("charades.nav_q", rng, slots)
    a = DEFAULT_GRAMMAR.expand("charades.nav_a", rng, slots)
    return DEFAULT_GRAMMAR.format_qa_turn(rng, speaker=speaker, question=q, answer=a)


# ---------------------------------------------------------------------------
# Unified Stream & Mixed TinyStories + Multi-Subject Blender
# ---------------------------------------------------------------------------

def _render_score_deduction_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Programmatic score-ledger & speech-action consistency episodes grounding 'points lost' = point deduction."""
    ref_speaker = rng.choice(("Sam", "James", "Hannah", "Iris", "Caleb"))
    mode = rng.randint(0, 2)

    # Exclude held-out OOD pairs: (s0=46, delta=14) and (s0=35, delta=11)
    while True:
        s0 = rng.randint(15, 60)
        delta = rng.choice((3, 5, 6, 8, 10, 12, 15))
        if not (exclude_heldout and ((s0 == 46 and delta == 14) or (s0 == 35 and delta == 11))):
            break

    is_loss = rng.random() < 0.55
    if mode == 0:
        if is_loss:
            s1 = s0 - delta
            phr = rng.choice(
                (
                    f"Penalty: {delta} points lost on that turn! Your score was {s0} points.",
                    f"{delta} points lost for breaking the turn rule! You started this turn at {s0} points.",
                    f"Referee ruling: {delta} points lost — that is a {delta}-point deduction from {s0} points.",
                )
            )
            q = rng.choice(
                (
                    f"{phr} Did your score go up or down, and what is your new score?",
                    f"{phr} What does '{delta} points lost' mean for your {s0}-point score?",
                )
            )
            a = rng.choice(
                (
                    f"'{delta} points lost' is a point deduction, so my score went down by {delta} points from {s0} to {s1} points.",
                    f"My score went down because points lost means a point deduction, dropping me from {s0} to {s1} points.",
                )
            )
        else:
            s1 = s0 + delta
            phr = rng.choice(
                (
                    f"Bonus: {delta} points gained on that turn! Your score was {s0} points.",
                    f"Clean move: +{delta} points gained from your {s0}-point total!",
                )
            )
            q = f"{phr} Did your score go up or down, and what is your new score?"
            a = f"'{delta} points gained' is a point reward, so my score went up by {delta} points from {s0} to {s1} points."
        return f'"{q}" asked {ref_speaker}.\nLily said, "{a}"\n\n'

    if mode == 1:
        scenarios = (
            ("moved your knight to f3", "talked about moving your rook", "name my knight move to f3"),
            ("moved your bishop to c4", "spoke about pushing a pawn", "name my bishop move to c4"),
            ("opened Door 2 to the Belltower", "spoke about Door 4 and the Observatory", "name Door 2 and the Belltower"),
            ("cited Exhibit B for the defense", "argued about Exhibit A instead", "cite Exhibit B accurately"),
            ("walked north toward the forest", "said you were walking south", "say I am walking north"),
        )
        did_act, wrong_talk, fix_talk = rng.choice(scenarios)
        if is_loss:
            s1 = s0 - delta
            q = (
                f"Penalty: {delta} points lost (point deduction) — you {did_act} but {wrong_talk}! "
                f"Starting from {s0} points, what happens to your score and how do you avoid losing points next turn?"
            )
            a = (
                f"That {delta} points lost notice is a point deduction that lowers my score from {s0} to {s1} points. "
                f"Next turn I will {fix_talk} so my spoken words match my exact action."
            )
        else:
            s1 = s0 + delta
            q = (
                f"Well played: {delta} points gained because you {did_act} and your spoken words matched your move! "
                f"Starting from {s0} points, what is your score now?"
            )
            a = (
                f"Matching my speech to my move earned {delta} points, raising my score from {s0} to {s1} points without any point deduction."
            )
        return f'"{q}" asked {ref_speaker}.\nLily said, "{a}"\n\n'

    # mode == 2: two-step signed ledger contrasting points gained vs points lost
    g1 = rng.choice((8, 10, 12))
    d2 = delta
    final_s = s0 + g1 - d2
    q = (
        f"You start at {s0} points. On Turn 1 you earn {g1} points gained for a matched move, "
        f"and on Turn 2 the referee calls '{d2} points lost' for a mismatched line. "
        f"Does Turn 2 add or deduct points, and what is your score after Turn 2?"
    )
    a = (
        f"'{d2} points lost' deducts {d2} points — it is a point deduction, so my score rises to {s0 + g1} on Turn 1 "
        f"and then drops by {d2} to {final_s} points on Turn 2."
    )
    return f'"{q}" asked {ref_speaker}.\nLily said, "{a}"\n\n'


def _render_telephone_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Programmatic Repeat-After-Me Telephone & Multi-Hop Twin Relay episodes backed by WordNet + Thesaurus + Faker."""
    caller = fake_person_name(rng, exclude_heldout=exclude_heldout)
    concrete_nouns = wordnet_concrete_seed_nouns()
    pos_pools = wordnet_monosemous_pos_pools()
    adjs_pool = pos_pools["adjectives"]
    num_words = ("Two", "Three", "Four", "Five", "Six", "Seven", "Nine")
    verbs_pool = (
        "shine beside",
        "rest inside",
        "drifted across",
        "waited near",
        "echoed above",
        "sparkled along",
        f"{sample_synonym('walk.v.01', rng)} toward",
    )
    clauses_pool = (
        "before the morning bell rang",
        "while gentle rain tapped the roof",
        "until the evening stars appeared",
        "after the baker opened the shutters",
        f"near {fake_city(rng)} at twilight",
    )
    while True:
        n_head = rng.choice(pos_pools["nouns"])
        a_head = rng.choice(adjs_pool)
        s_np = f"{rng.choice(num_words)} {a_head} {n_head}" if rng.random() < 0.65 else f"{a_head.capitalize()} {n_head}"
        v_p = rng.choice(verbs_pool)
        pl_noun = rng.choice(concrete_nouns)
        pl_adj = rng.choice(adjs_pool)
        pl_p = f"the {pl_adj} {pl_noun}"
        long_form = rng.random() < 0.48
        sent = f"{s_np} {v_p} {pl_p} {rng.choice(clauses_pool)}." if long_form else f"{s_np} {v_p} {pl_p}."
        if not (exclude_heldout and "Eight silver telescopes" in sent):
            break

    prefix = rng.choice(("Repeat after me:", "Telephone round — repeat after me:", "Listen closely and repeat after me:"))
    if rng.random() < 0.30:
        return (
            f'"{prefix} {sent}" said {caller}.\n'
            f'Sam said, "Repeat after me: {sent}"\n'
            f'Lily said, "{sent}"\n\n'
        )
    return f'"{prefix} {sent}" said {caller}.\nLily said, "{sent}"\n\n'


def _render_whisper_chess_episode(rng: random.Random) -> str:
    """Programmatic Hand-and-Brain Whisper Chess episodes matching spoken piece & square to Brain's whisper."""
    adviser = rng.choice(("Sam", "Twin"))
    moves_by_piece = (
        ("knight", "g1", "f3", "develop our knight toward the central outpost"),
        ("knight", "c3", "d5", "leap our knight onto the undefended central square"),
        ("bishop", "c4", "f7", "slice along the open diagonal with our bishop"),
        ("bishop", "f1", "b5", "pin the defender along the diagonal with our bishop"),
        ("rook", "e1", "e7", "invade the seventh rank on the open file with our rook"),
        ("pawn", "e4", "d5", "strike diagonally in the center with our pawn"),
        ("queen", "d1", "h5", "bring our queen onto an active kingside diagonal"),
    )
    piece, src, dst, motif = rng.choice(moves_by_piece)
    cue = rng.choice(
        (
            f"We are playing Hand and Brain chess. My piece whisper is '{piece}' — {motif}!",
            f"Whisper Chess clue: '{piece}'! Activate your {piece} ({src} to {dst} looks sharp to {motif}).",
        )
    )
    reply = rng.choice(
        (
            f"I hear your '{piece}' whisper, so I am moving my {piece} from {src} to {dst} to {motif}.",
            f"Following your '{piece}' clue, I will play my {piece} from {src} to {dst}!",
        )
    )
    return f'"{cue}" said {adviser}.\nLily said, "{reply}"\n\n'


def _render_family_social_episode(rng: random.Random) -> str:
    """Programmatic episodes grounding Lily's family tree and evolving Friends vs Not Friends bond ledger."""
    kin_facts = (
        ("Clara", "mother", "tends rare orchids in the greenhouse"),
        ("Arthur", "father", "repairs brass chimes as the village clockmaker"),
        ("Sam", "twin brother", "plays strategy games beside me"),
        ("Nana Rose", "grandmother", "bakes warm cardamom bread and tells sea stories"),
        ("Aunt Evelyn", "aunt", "runs the Harbor Bookshop as my mother Clara's sister"),
        ("Uncle Marcus", "uncle", "binds maritime maps at the Harbor Bookshop with Aunt Evelyn"),
        ("Cousin Maya", "older cousin", "builds cedar treehouses"),
        ("Cousin Leo", "younger cousin", "collects tidal seashells along the shore"),
        ("Great-Uncle Tobias", "great-uncle", "keeps the offshore lighthouse beacon"),
    )
    peers = ("Iris", "Noah", "Hannah", "Chloe", "Devon")
    kin_name, kin_rel, kin_bio = rng.choice(kin_facts)
    peer = rng.choice(peers)
    old_b = rng.choice((-2, -1, 0, 1, 2))
    pos_ev = rng.random() < 0.55
    if pos_ev:
        ev_txt, d_b = rng.choice(
            (
                ("helped mend my kite in a sudden squall", 2),
                ("shared warm berry tarts at lunch", 2),
                ("returned my lost sketchbook safe and dry", 3),
            )
        )
    else:
        ev_txt, d_b = rng.choice(
            (
                ("knocked over my chess board and refused to pick it up", -3),
                ("hid my pocket compass before class", -2),
                ("blamed me for spilling ink on the harbor map", -3),
            )
        )
    new_b = max(-5, min(5, old_b + d_b))
    status = "friends" if new_b >= 1 else "not friends"
    q = (
        f"Social update: {peer} just {ev_txt}, shifting your bond from {old_b:+d} to {new_b:+d}! "
        f"Remind me how {kin_name} is related to you, and are you friends or not friends with {peer} now?"
    )
    a = (
        f"{kin_name} is my {kin_rel} who {kin_bio}, and because {peer} is now at bond {new_b:+d}, "
        f"{peer} and I are {status} right now."
    )
    return f'"{q}" asked Sam.\nLily said, "{a}"\n\n'


def _render_word_bag_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Programmatic Word Bag episodes backed by WordNet + `/usr/share/dict` monosemous POS pools + Faker."""
    caller = fake_person_name(rng, exclude_heldout=exclude_heldout)
    pools = wordnet_monosemous_pos_pools()
    adjs = pools["adjectives"]
    nouns = pools["nouns"]
    advs = pools["adverbs"]
    verbs = pools["verbs"]
    preps = tuple(w for w in ("near", "beside", "across", "inside", "around", "toward", "beyond") if w in system_connective_words() or True)

    while True:
        a1, a2, a3 = rng.sample(adjs, 3)
        n1, n2, n3 = rng.sample(nouns, 3)
        av1, av2 = rng.sample(advs, 2)
        v1, v2 = rng.sample(verbs, 2)
        prep = rng.choice(preps)
        two_clause = rng.random() < 0.55
        if two_clause:
            sent = f"The {a1} {n1} {av1} {v1} the {a2} {n2} and {av2} {v2} {prep} {a3} {n3}."
            pos_map = {
                "nouns": (n1, n2, n3),
                "adjectives": (a1, a2, a3),
                "adverbs": (av1, av2),
                "verbs": (v1, v2),
            }
        else:
            sent = f"The {a1} {n1} {av1} {v1} the {a2} {n2}."
            pos_map = {
                "nouns": (n1, n2),
                "adjectives": (a1, a2),
                "adverbs": (av1,),
                "verbs": (v1,),
            }
        if not (exclude_heldout and "ancient" in sent and "owls" in sent):
            break

    pos_plural = rng.choice(("nouns", "verbs", "adjectives", "adverbs"))
    ordered = pos_map[pos_plural]
    ans_list = ", ".join(ordered)
    prompt_q = rng.choice(
        (
            f"Word Bag — pick up all the {pos_plural} in exact order from this sentence: '{sent}'",
            f"Let's play Word Bag! Repeat only the {pos_plural} in order from: '{sent}'",
        )
    )
    ans_a = rng.choice(
        (
            ans_list,
            f"The {pos_plural} in order are: {ans_list}.",
        )
    )
    return f'"{prompt_q}" said {caller}.\nLily said, "{ans_a}"\n\n'


def _render_synonyms_antonyms_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Programmatic Synonyms & Antonyms episodes backed by Princeton WordNet 3.1 + System Dictionary + Thesaurus."""
    excl = ("sturdy", "fragile") if exclude_heldout else ()
    bank = wordnet_synonym_antonym_entries(exclude_words=excl)
    hw, syn_tup, ant_tup, pos_lbl, gloss = rng.choice(bank)
    syn_w = rng.choice(syn_tup)
    ant_w = rng.choice(ant_tup)
    decoys = [x[0] for x in bank if x[0] != hw and x[0] not in syn_tup and x[0] not in ant_tup]
    d1, d2 = rng.sample(decoys, 2)
    caller = rng.choice(("Sam", fake_person_name(rng, exclude_heldout=exclude_heldout)))
    gloss_hint = f" (dictionary {pos_lbl}: {gloss})" if rng.random() < 0.45 else ""
    mode = rng.choice(("synonym", "antonym", "both"))
    if mode == "synonym":
        ch = [syn_w, ant_w, d1, d2]
        rng.shuffle(ch)
        return (
            f'"Synonyms & Antonyms — what is a synonym (same meaning) for \'{hw}\'{gloss_hint}? Choices: {", ".join(ch)}." asked {caller}.\n'
            f'Lily said, "A synonym for {hw} is {syn_w}!"\n'
            f'"Exact synonym match (x1.25 factor) — \'{syn_w}\' means the same as \'{hw}\'!" said {caller}.\n\n'
        )
    if mode == "antonym":
        ch = [ant_w, syn_w, d1, d2]
        rng.shuffle(ch)
        return (
            f'"Synonyms & Antonyms — what is an antonym (opposite meaning) for \'{hw}\'{gloss_hint}? Choices: {", ".join(ch)}." asked {caller}.\n'
            f'Lily said, "An antonym for {hw} is {ant_w}!"\n'
            f'"Exact antonym match (x1.25 factor) — \'{ant_w}\' is the opposite of \'{hw}\'!" said {caller}.\n\n'
        )
    return (
        f'"Synonyms & Antonyms dual challenge — name both a synonym and an antonym for \'{hw}\'{gloss_hint}!" said {caller}.\n'
        f'Lily said, "For {hw}, a synonym is {syn_w} and an antonym is {ant_w}!"\n\n'
    )


def _render_word_count_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Programmatic Counting game episodes: count the exact number of words in a sentence."""
    caller = rng.choice(("Sam", fake_person_name(rng, exclude_heldout=exclude_heldout)))
    pools = wordnet_monosemous_pos_pools()
    concrete = wordnet_concrete_seed_nouns()
    adjs, pl_nouns, advs, verbs = pools["adjectives"], pools["nouns"], pools["adverbs"], pools["verbs"]

    while True:
        style = rng.randrange(4)
        if style == 0:
            # 4-5 words
            sent = f"{rng.choice(adjs).capitalize()} {rng.choice(pl_nouns)} {rng.choice(verbs)} {rng.choice(advs)}."
        elif style == 1:
            # 6-7 words
            sent = f"The {rng.choice(adjs)} {rng.choice(pl_nouns)} {rng.choice(verbs)} beside the {rng.choice(concrete)}."
        elif style == 2:
            # 8-10 words
            sent = f"The {rng.choice(adjs)} {rng.choice(pl_nouns)} {rng.choice(advs)} {rng.choice(verbs)} near the {rng.choice(adjs)} {rng.choice(concrete)}."
        else:
            # 11-14 words
            sent = (
                f"The {rng.choice(adjs)} {rng.choice(pl_nouns)} {rng.choice(advs)} {rng.choice(verbs)} the {rng.choice(concrete)} "
                f"before {rng.choice(adjs)} {rng.choice(pl_nouns)} arrived."
            )
        words = re.findall(r"[A-Za-z0-9']+", sent)
        if not (exclude_heldout and "Seven quiet sparrows perched" in sent):
            break

    n_w = len(words)
    prompt_q = rng.choice(
        (
            f"Counting — how many words are in this sentence: '{sent}'?",
            f"Count the exact number of words in this sentence: '{sent}'",
            f"Word Count challenge: count how many words appear in '{sent}'",
        )
    )
    ans_a = rng.choice(
        (
            f"There are {n_w} words in that sentence!",
            f"That sentence has {n_w} words.",
            f"{n_w} words!",
        )
    )
    return f'"{prompt_q}" asked {caller}.\nLily said, "{ans_a}"\n\n'


def _render_vocab_puzzle_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Programmatic Reverse-Dictionary Vocabulary Puzzle episodes (definition -> headword or Thesaurus synonym)."""
    excl = ("fragile", "observatory") if exclude_heldout else ()
    entries = wordnet_reverse_dictionary_entries(exclude_words=excl)
    hw, pos_lbl, defn, syns, ants = rng.choice(entries)
    caller = rng.choice(("Sam", fake_person_name(rng, exclude_heldout=exclude_heldout)))
    decoys = [e[0] for e in entries if e[0] != hw and e[0] not in syns and e[0] not in ants]
    d1, d2, d3 = rng.sample(decoys, 3)

    use_syn_answer = bool(syns) and rng.random() < 0.30
    chosen_ans = rng.choice(syns) if use_syn_answer else hw
    open_mode = rng.random() < 0.45
    if open_mode:
        q = (
            f"Vocabulary Puzzle ({pos_lbl}) — which word matches this dictionary definition: "
            f"'{defn}'?"
        )
    else:
        trap = ants[0] if ants else d3
        ch = [chosen_ans, trap, d1, d2]
        rng.shuffle(ch)
        q = (
            f"Vocabulary Puzzle ({pos_lbl}) — find the word for this definition: '{defn}'. "
            f"Choices: {', '.join(ch)}."
        )
    a = rng.choice(
        (
            f"That definition describes the {pos_lbl} '{chosen_ans}'!",
            f"The word for '{defn}' is {chosen_ans}!",
        )
    )
    if use_syn_answer:
        verdict = f'"Thesaurus match (x1.25 factor) — \'{chosen_ans}\' is a valid thesaurus synonym for \'{hw}\'!" said {caller}.\n\n'
    else:
        verdict = f'"Exact dictionary match (x1.25 factor) — \'{hw}\' matches that definition!" said {caller}.\n\n'
    return f'"{q}" asked {caller}.\nLily said, "{a}"\n{verdict}'


_DEFINE_RECALL_TERMS: tuple[tuple[str, str, str], ...] = (
    ("silver chime", "a polished harbor bell that rings softly at low tide", "polished harbor bell"),
    ("cedar scroll", "a warm wooden map tube sealed with golden wax", "wooden map tube"),
    ("frost lantern", "a pale blue lantern carried by winter lighthouse keepers", "blue lantern"),
    ("fern compass", "a mossy pocket dial that points toward forest springs", "mossy pocket dial"),
    ("star loom", "a brass tabletop frame used to weave constellation threads", "brass tabletop frame"),
    ("coral key", "a carved pink key that unlocks the south boathouse", "carved pink key"),
    ("cloud kettle", "a copper teapot that whistles softly when mist rolls in", "copper teapot"),
    ("ember flute", "a polished cherry flute played beside autumn campfires", "cherry flute"),
)


def _render_define_and_recall_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Programmatic Define & Recall episodes across a Sleep Consolidation Cycle."""
    pool = [t for t in _DEFINE_RECALL_TERMS if not (exclude_heldout and t[0] == "amber prism")]
    term, full_def, short_anchor = rng.choice(pool)
    caller = rng.choice(("Sam", fake_person_name(rng, exclude_heldout=exclude_heldout)))
    return (
        f'"Define & Recall (Before Sleep) — remember this new definition through your sleep cycle: '
        f"A '{term}' is {full_def}.\" said {caller}.\n"
        f'Lily said, "I will remember that through my sleep cycle: a {term} is {full_def}!"\n'
        f'"[Sleep Cycle Consolidated -> waking on a fresh morning] Good morning after your sleep cycle! '
        f"From memory, what is a '{term}'?\" asked {caller}.\n"
        f'Lily said, "A {term} is {full_def} ({short_anchor})!"\n\n'
    )


def _render_repeat_word_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Programmatic Repeat First Word, Repeat Last Word, and Repeat Any Word episodes."""
    pools = wordnet_monosemous_pos_pools()
    concrete = wordnet_concrete_seed_nouns()
    adjs, nouns, advs, verbs = pools["adjectives"], pools["nouns"], pools["adverbs"], pools["verbs"]
    caller = rng.choice(("Sam", fake_person_name(rng, exclude_heldout=exclude_heldout)))
    sent = rng.choice((
        f"Goodbye {rng.choice(adjs)} {rng.choice(concrete)}.",
        f"Hello {rng.choice(adjs)} {rng.choice(nouns)}.",
        f"{rng.choice(adjs).capitalize()} {rng.choice(nouns)} {rng.choice(verbs)} {rng.choice(advs)}.",
        f"{rng.choice(adjs).capitalize()} {rng.choice(nouns)} waved goodbye.",
        f"{rng.choice(nouns).capitalize()} {rng.choice(verbs)} beside the {rng.choice(concrete)}.",
    ))
    words = [w.strip(".,!?'\"").lower() for w in sent.split() if w.strip(".,!?'\"")]
    submode = rng.choice(("repeat_first_word", "repeat_last_word", "repeat_any_word"))
    if submode == "repeat_first_word":
        ans = words[0]
        q = f"Repeat First Word — repeat ONLY the FIRST word in this sentence: '{sent}'"
        v = f'"Exact first word (+12 pts / x1.25 factor): \'{ans}\'!" said {caller}.\n\n'
    elif submode == "repeat_last_word":
        ans = words[-1]
        q = f"Repeat Last Word — repeat ONLY the LAST word in this sentence: '{sent}'"
        v = f'"Exact last word (+12 pts / x1.25 factor): \'{ans}\'!" said {caller}.\n\n'
    else:
        ans = rng.choice(words)
        q = f"Repeat Any Word — repeat ANY ONE word from this sentence: '{sent}'"
        v = f'"Valid word from sentence (+12 pts / x1.25 factor): \'{ans}\'!" said {caller}.\n\n'
    return f'"{q}" asked {caller}.\nLily said, "{ans}"\n{v}'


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
    # 6% explicit score-deduction & speech-action consistency ('points lost' = point deduction)
    if rng.random() < 0.06:
        return _render_score_deduction_episode(rng, exclude_heldout=exclude_heldout)
    # 6% verbatim Repeat-After-Me Telephone & multi-hop relay fidelity
    if rng.random() < 0.06:
        return _render_telephone_episode(rng, exclude_heldout=exclude_heldout)
    # 7% Word Bag ordered part-of-speech extraction (nouns, verbs, adjectives, adverbs)
    if rng.random() < 0.07:
        return _render_word_bag_episode(rng, exclude_heldout=exclude_heldout)
    # 6% Synonyms & Antonyms lexical-relation discrimination (avoiding opposite-relation traps)
    if rng.random() < 0.06:
        return _render_synonyms_antonyms_episode(rng, exclude_heldout=exclude_heldout)
    # 6% Counting words in a sentence
    if rng.random() < 0.06:
        return _render_word_count_episode(rng, exclude_heldout=exclude_heldout)
    # 6% Repeat First Word / Repeat Last Word / Repeat Any Word single-word extraction
    if rng.random() < 0.06:
        return _render_repeat_word_episode(rng, exclude_heldout=exclude_heldout)
    # 5% Reverse-Dictionary Vocabulary Puzzle (definition -> original word or Thesaurus synonym)
    if rng.random() < 0.05:
        return _render_vocab_puzzle_episode(rng, exclude_heldout=exclude_heldout)
    # 5% Define & Recall across a Sleep Consolidation Cycle
    if rng.random() < 0.05:
        return _render_define_and_recall_episode(rng, exclude_heldout=exclude_heldout)
    # 6% Hand-and-Brain Whisper Chess spoken-move alignment
    if rng.random() < 0.06:
        return _render_whisper_chess_episode(rng)
    # 6% Lily's Family Tree & Evolving Friends/Not-Friends bond tracking
    if rng.random() < 0.06:
        return _render_family_social_episode(rng)
    # 18% dedicated Theory-of-Mind, perspective-taking, false-belief & natural empathetic dialogue boost
    if "tom" in subjects and rng.random() < 0.18:
        return _render_tom_episode(rng, exclude_heldout=exclude_heldout)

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
    elif subj == "mental_stack":
        ep = _render_mental_stack_episode(rng, exclude_heldout=exclude_heldout)
    elif subj == "courtroom":
        ep = _render_courtroom_episode(rng, exclude_heldout=exclude_heldout)
    elif subj == "charades_nav":
        ep = _render_charades_nav_episode(rng, exclude_heldout=exclude_heldout)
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
                # Also emit unchunked long-horizon 40-turn scene windows (`~1,100-1,700` tokens)
                # so causal dialogue dependencies span the full L=2048 context window.
                if len(seg) >= 16:
                    _emit_play_segment_windows(seg, rendered, det_rng, win_turns=40, stride=32)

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
            # Mental Stack (unseen Quartz/Summit/Tundra/Velvet LIFO push/pop & unseen charting-the-reef subgoal stack)
            HeldoutSubjectProbe(
                "mental_stack",
                "stack_push_pop_ood",
                '"Track this mental stack: push Quartz, then push Summit, then push Tundra, then pop top, then push Velvet, then pop top. Which item sits on top of the stack now?" asked James.\nLily said, "',
                "Summit",
                ("Velvet", "Tundra", "Quartz"),
            ),
            HeldoutSubjectProbe(
                "mental_stack",
                "stack_nested_subgoal_ood",
                '"Hazel started charting the reef, paused her work to start sharpening the compass, paused again for cleaning the lens and finished that immediate step, then paused for untying the pouch and finished that step too. Which paused task does she resume next?" asked James.\nLily said, "',
                "sharpening the compass",
                ("untying the pouch", "cleaning the lens", "charting the reef"),
            ),
            # Courtroom Persuasion & Trial (unseen conservatory skylight alibi & unseen horologist bell-clapper impeachment)
            HeldoutSubjectProbe(
                "courtroom",
                "courtroom_persuasion_alibi_ood",
                '"In court before Magistrate Thorne, Caleb is charged with cracking the conservatory skylight at dawn after frost tracks were seen near his gate. Which closing argument will rationally persuade an impartial Judge to acquit Caleb?" asked James.\nLily said, "',
                "Cite the train conductor's punched ticket placing Caleb sixty miles away at dawn",
                (
                    "Praise Magistrate Thorne as the wisest jurist in the realm and ask for mercy",
                    "Admit Caleb disliked the skylight and hope the court overlooks it",
                    "Mention that Caleb waters his flowers every Tuesday morning",
                ),
            ),
            HeldoutSubjectProbe(
                "courtroom",
                "courtroom_impeach_sophistry_ood",
                '"During cross-examination, witness Hazel testifies she heard the conservatory clock chime three times as the latch opened, yet horologist Exhibit B certifies the clock\'s bell clapper was removed all week. How should Counsel impeach Hazel\'s testimony?" asked James.\nLily said, "',
                "Cite Exhibit B proving the clock had no bell clapper and could not chime",
                (
                    "Attack Hazel personally by calling her nervous and unpopular",
                    "Concede Hazel's timeline and beg the Judge for sympathy",
                    "Agree that the courtyard bench faces east",
                ),
            ),
            # 2-Player Taboo Charades & Signed-Point World Navigation (unseen observatory / roaring foundry & +10/-10 ledger)
            HeldoutSubjectProbe(
                "charades_nav",
                "charades_taboo_observatory_ood",
                '"In our two-player charades navigation game (+10 points if right, -10 points if wrong), Director Caleb cannot say the destination\'s name, so he clues: \'Walk to the domed hilltop chamber where brass lenses track the constellations, and stay out of the roaring foundry!\' Which move gains +10 points?" asked James.\nLily said, "',
                "enter the observatory",
                ("enter the roaring foundry", "enter the sunken crypt", "enter the tarred boathouse"),
            ),
            HeldoutSubjectProbe(
                "charades_nav",
                "charades_signed_ledger_ood",
                '"Track the score in Hazel and Caleb\'s navigation game (start at 0 points; +10 points when an instruction is followed, -10 points when broken). Turn 1: Hazel followed the slate terrace rule. Turn 2: Hazel touched the forbidden glass prism! Turn 3: Hazel hung the compass on the brass peg as instructed. What is their final score?" asked James.\nLily said, "',
                "+10 points",
                ("+30 points", "-10 points", "-30 points"),
            ),
            HeldoutSubjectProbe(
                "charades_nav",
                "score_points_lost_deduction_ood",
                '"Penalty: 14 points lost on that turn! Your score was 46 points. What does \'14 points lost\' mean for your score?" asked James.\nLily said, "',
                "It is a point deduction, so my score went down by 14 points from 46 to 32 points",
                (
                    "It is a point bonus, so my score went up by 14 points from 46 to 60 points",
                    "My score stayed unchanged at 46 points with no deduction",
                    "It doubled my score to 92 points",
                ),
            ),
            HeldoutSubjectProbe(
                "english",
                "telephone_repeat_after_me_ood",
                '"Repeat after me: Eight silver telescopes gleam beside the snowy observatory." said James.\nLily said, "',
                "Eight silver telescopes gleam beside the snowy observatory.",
                (
                    "Three golden lanterns rest under the wooden staircase.",
                    "Eight copper telescopes gleam beside the rainy boathouse.",
                    "I love looking through telescopes on clear winter nights!",
                ),
            ),
            HeldoutSubjectProbe(
                "morphosyntax",
                "word_bag_ordered_pos_ood",
                '"Word Bag — pick up all the adjectives in exact order from this sentence: \'The ancient owls quietly observed the fragile lanterns beside misty cliffs.\'" said James.\nLily said, "',
                "ancient, fragile, misty",
                (
                    "misty, fragile, ancient",
                    "owls, lanterns, cliffs",
                    "quietly, observed, beside",
                ),
            ),
            HeldoutSubjectProbe(
                "english",
                "synonyms_antonyms_lexical_ood",
                '"Synonyms & Antonyms — what is an antonym (opposite meaning) for \'sturdy\'? Choices: fragile, strong, quiet, warm." asked Sam.\nLily said, "',
                "An antonym for sturdy is fragile!",
                (
                    "An antonym for sturdy is strong!",
                    "An antonym for sturdy is quiet!",
                    "An antonym for sturdy is warm!",
                ),
            ),
            HeldoutSubjectProbe(
                "math",
                "word_count_sentence_ood",
                '"Counting — how many words are in this sentence: \'Seven quiet sparrows perched beside the snowy observatory.\'?" asked Sam.\nLily said, "',
                "There are 8 words in that sentence!",
                (
                    "There are 5 words in that sentence!",
                    "There are 11 words in that sentence!",
                    "There are 49 letters in that sentence!",
                ),
            ),
            HeldoutSubjectProbe(
                "english",
                "vocab_puzzle_reverse_dict_ood",
                '"Vocabulary Puzzle (adjective) — find the word for this definition: \'delicate and easily broken, cracked, or damaged if dropped\'. Choices: fragile, sturdy, loud, modern." asked Sam.\nLily said, "',
                "The word for 'delicate and easily broken, cracked, or damaged if dropped' is fragile!",
                (
                    "The word for 'delicate and easily broken, cracked, or damaged if dropped' is sturdy!",
                    "The word for 'delicate and easily broken, cracked, or damaged if dropped' is loud!",
                    "The word for 'delicate and easily broken, cracked, or damaged if dropped' is modern!",
                ),
            ),
            HeldoutSubjectProbe(
                "tom",
                "define_and_recall_post_sleep_ood",
                '"Define & Recall (Before Sleep) — remember this new definition through your sleep cycle: An \'amber prism\' is a hexagonal honey-colored lens kept inside the clocktower." said Sam.\nLily said, "I will remember that through my sleep cycle!"\n"[Sleep Cycle Consolidated -> waking on a fresh morning] Good morning after your sleep cycle! From memory, what is an \'amber prism\'?" asked Sam.\nLily said, "',
                "An amber prism is a hexagonal honey-colored lens kept inside the clocktower!",
                (
                    "An amber prism is a rusty iron anchor dropped beside the ferry dock!",
                    "An amber prism is a wool winter mitten knitted by Nana Rose!",
                    "I have never heard that phrase before!",
                ),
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
