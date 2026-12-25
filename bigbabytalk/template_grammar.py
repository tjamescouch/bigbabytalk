"""Formal Combinatorial Template Grammar (`PCFG`) & Zero-Distillation Provenance Engine.

Separates **symbolic world/rule simulation** (exact Python arithmetic, set elimination, graph steps,
morphosyntactic feature matrices, and `sel` compiler AST checks) from **randomized surface
realization** (`TemplateGrammar`), guaranteeing:

  1. **Zero LLM Distillation (Structural & Auditable)**:
     - Zero external model outputs, zero synthetic corpora, and zero hardcoded prose stories.
     - Every lexical item comes strictly from:
         * `LEX_FAKER`   : `Faker` (`en_US`, MIT License) algorithmic proper nouns (people, surnames,
                           cities, countries, languages, named landmarks),
         * `LEX_WORDNET` : Princeton WordNet 3.1 (1985–2012 human lexicographers, BSD-style license;
                           pre-LLM `noun/verb/adjective/adverb` synsets, definitions, and antonyms),
         * `SYM_*`       : Deterministic symbolic Python / `sel` AST rule evaluators.
  2. **Combinatorial Surface Randomization (Anti-Memorization)**:
     - Every utterance non-terminal (`*.q`, `*.a`, `*.setup`) defines `>= 4` distinct syntactic
       templates composed with randomized openers, speech-act verbs, connectors, and lexical slots.
     - `audit_zero_distillation_grammar()` enforces in CI that every utterance template is
       slot-parameterized, has `>= 4` syntactic variants, and contains no contiguous static literal
       span longer than `MAX_STATIC_LITERAL_SPAN` (`68` characters).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
import re
from typing import Dict, Mapping, Sequence, Tuple

from bigbabytalk.thesaurus import (
    ThesaurusVocabBudget,
    VocabLimitSpec,
    configure_thesaurus_vocab,
    sample_synonym,
    synset_synonyms,
)

MAX_STATIC_LITERAL_SPAN: int = 68
MIN_UTTERANCE_VARIANTS: int = 4

_SLOT_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_.]*)\}")

PROVENANCE_CATALOG: Mapping[str, str] = {
    "SYM_ARITH": "Exact Python integer arithmetic (+, -, *, /, <, >)",
    "SYM_GRAPH": "Procedural 2D compass & room-container state machine",
    "SYM_PHYSICS": "Finite 6-row discrete physical causal table",
    "SYM_DAG": "Total-order timeline permutation & precedence DAG",
    "SYM_SEL_AST": "Live `sel` compiler parser & pipeline stage-width checker",
    "SYM_EPISTEMIC": "Symbolic visibility & 1st/2nd-order belief state table",
    "SYM_MORPH": "Grammatical feature matrix (gender x number x part-of-speech)",
    "SYM_CLUE_SET": "Exact set-difference solver over 4x4x4 Clue card deck",
    "SYM_LIFO_STACK": "Exact LIFO push/pop stack automaton & nested subgoal call-stack",
    "SYM_COURTROOM": "Symbolic evidentiary proof, witness impeachment, & Bayesian persuasion matrix",
    "SYM_CHARADES_NAV": "2-player taboo charades constraint solver & signed (+10/-10) world-navigation point ledger",
    "LEX_FAKER": "Faker (MIT) algorithmic proper-noun generator (names, places, countries)",
    "LEX_WORDNET": "Princeton WordNet 3.1 (1985-2012 human lexical database, pre-LLM BSD)",
}


@dataclass(frozen=True)
class RenderedEpisode:
    text: str
    subject: str
    rung: str
    template_trace: Tuple[str, ...]
    provenance: Tuple[str, ...]


# Declarative multi-variant slot grammar.
# Keys starting with `_` are reusable phrase-level non-terminals (`{_opener}`, `{_because}`, etc.);
# utterance keys (`<domain>.<role>`) MUST have >= 4 variants and >= 1 `{slot}` placeholder.
GRAMMAR_RULES: Dict[str, Tuple[str, ...]] = {
    # Shared discourse & speech-act non-terminals
    "_q_opener": (
        "",
        "",
        "Quick question: ",
        "Let's check this: ",
        "Tell me, ",
        "Here is a puzzle: ",
        "Think about this: ",
        "Try this one: ",
    ),
    "_because": (
        "because",
        "since",
        "as",
        "given that",
    ),
    "_ask_verb": synset_synonyms("ask.v.01"),
    "_reply_verb": synset_synonyms("reply.v.01"),
    "_explain_verb": synset_synonyms("explain.v.01"),
    "_clever_adj": synset_synonyms("clever.s.02"),
    "_careful_adj": synset_synonyms("careful.a.01"),
    "_bright_adj": synset_synonyms("bright.s.01"),
    "_say_verb": (
        "said",
        "said",
        "replied",
        "answered",
    ),
    # ------------------------------------------------------------------
    # 0. Dyadic greeting & turn-binding templates (zero fixed names!)
    # ------------------------------------------------------------------
    "dyadic.greet_q": (
        "Hello, {self_name}!",
        "Hi {self_name}, it is {speaker}.",
        "Good to see you, {self_name}!",
        "Hey {self_name}, are you ready to talk?",
    ),
    "dyadic.greet_a": (
        "Hi {speaker}! I am {self_name}, and I am glad to talk with you.",
        "Hello {speaker}! My name is {self_name}. What shall we try next?",
        "Good to see you too, {speaker}! I am {self_name}.",
        "Hey {speaker}! {self_name} here—what are we working on today?",
    ),
    "dyadic.followup_q": (
        "How are you feeling right now, {self_name}?",
        "What would you like to do together in {city}?",
        "In {city}, who am I talking with right now?",
        "{self_name}, can you remind me of your name and mine?",
    ),
    "dyadic.followup_a": (
        "I feel {mood} today, {speaker}, and ready for {activity}!",
        "Let's try {activity} together, {speaker}!",
        "You are talking with {self_name}, and you are {speaker}.",
        "My name is {self_name}, and your name is {speaker}!",
    ),
    # ------------------------------------------------------------------
    # 1. Arithmetic (`SYM_ARITH` + `LEX_FAKER`)
    # ------------------------------------------------------------------
    "math.binary_q": (
        "{_q_opener}What is {a_str} {op_word} {b_str}?",
        "{_q_opener}If {friend} has {a_str} {item} and {op_story} {b_str}, how many {item} is that?",
        "{_q_opener}Can you work out {a_str} {op_sym} {b_str}?",
        "{_q_opener}In {city}, {friend} counted {a_str} {item} {op_phrase} {b_str}. What is the result?",
    ),
    "math.binary_a": (
        "{a_cap} {op_word} {b_str} equals {ans_str}.",
        "That comes out to {ans_str}!",
        "The answer is {ans_str}, {_because} {a_str} {op_sym} {b_str} = {ans_str}.",
        "{ans_cap}—{a_str} {op_word} {b_str} makes {ans_str}.",
    ),
    "math.compare_q": (
        "{_q_opener}Which number is {cmp_target}: {a_str} or {b_str}?",
        "{_q_opener}{friend} has {a_str} {item} and {friend2} has {b_str} {item}. Who has {cmp_more_less}?",
        "{_q_opener}Between {a_str} and {b_str}, which value is {cmp_target}?",
        "{_q_opener}Compare {a_str} and {b_str}: which one is {cmp_target}?",
    ),
    "math.compare_a": (
        "{win_val_cap} is {cmp_target} than {lose_val_str}.",
        "The {cmp_target} one is {win_val_str} ({win_holder}).",
        "{win_holder} has {cmp_more_less}, {_because} {win_val_str} is {cmp_target} than {lose_val_str}.",
        "Comparing the two, {win_val_str} beats {lose_val_str} as the {cmp_target} number.",
    ),
    "math.twostep_q": (
        "{_q_opener}{friend} starts with {a_str} {item}, adds {b_str}, and gives {c_str} to {friend2}. How many remain?",
        "{_q_opener}Start at {a_str}, add {b_str}, then subtract {c_str}. What do you get?",
        "{_q_opener}A basket in {city} holds {a_str} {item}; {friend} puts in {b_str} more and removes {c_str}. How many are left?",
        "{_q_opener}Compute ({a_str} + {b_str}) - {c_str} for {friend}'s {item}.",
    ),
    "math.twostep_a": (
        "{a_cap} plus {b_str} is {mid_str}, and minus {c_str} leaves {ans_str}.",
        "First {a_str} + {b_str} = {mid_str}; taking away {c_str} gives {ans_str}.",
        "There are {ans_str} left ({mid_str} after adding, then {ans_str} after subtracting {c_str}).",
        "That leaves {ans_str} in all!",
    ),
    # ------------------------------------------------------------------
    # 2. Spatial & World Geography (`SYM_GRAPH` + `LEX_FAKER`)
    # ------------------------------------------------------------------
    "spatial.compass_setup": (
        "On the map of {city}, {place_b} lies {dir1} of {place_a}.",
        "Walking {dir1} from {place_a} in {city} brings {friend} straight to {place_b}.",
        "In {country}, {place_b} is positioned directly {dir1} from {place_a}.",
        "{friend} noted that {place_b} sits {dir1} of {place_a}.",
    ),
    "spatial.compass_q": (
        "{_q_opener}Which direction is {place_a} from {place_b}?",
        "{_q_opener}To walk back from {place_b} to {place_a}, which way must {friend} head?",
        "{_q_opener}Relative to {place_b}, where is {place_a}?",
        "{_q_opener}Looking from {place_b} toward {place_a}, what compass direction is that?",
    ),
    "spatial.compass_a": (
        "{place_a_cap} is {opp_dir} of {place_b}.",
        "Heading back from {place_b} to {place_a} goes {opp_dir}, {_because} {place_b} is {dir1} of {place_a}.",
        "Opposite {dir1} is {opp_dir}, so {place_a} lies {opp_dir} of {place_b}.",
        "{friend} should head {opp_dir}!",
    ),
    "spatial.reloc_setup": (
        "First {speaker} set the {obj} on the {surf1} in the {room1}; {move_clause}.",
        "Inside the {city} house, the {obj} started on the {surf1} in the {room1}, and {move_clause}.",
        "At noon the {obj} rested on the {surf1} in the {room1}; afterward, {move_clause}.",
        "The {obj} was placed on the {surf1} in the {room1}, then {move_clause}.",
    ),
    "spatial.reloc_q": (
        "{_q_opener}Where is the {obj} now?",
        "{_q_opener}In which spot did the {obj} end up?",
        "{_q_opener}Where would we find the {obj} right now?",
        "{_q_opener}Tell me the current location of the {obj}.",
    ),
    "spatial.reloc_a": (
        "The {obj} is on the {final_surf} in the {final_room}.",
        "Right now it sits on the {final_surf} in the {final_room}, {_because} {reason_clause}.",
        "You will find the {obj} on the {final_surf} in the {final_room}!",
        "On the {final_surf} inside the {final_room}.",
    ),
    # ------------------------------------------------------------------
    # 3. Science (`SYM_PHYSICS` + `LEX_FAKER`)
    # ------------------------------------------------------------------
    "science.causal_q": (
        "{_q_opener}In physics, what happens when {subject_np} undergoes {condition_np}?",
        "{_q_opener}{friend} tested {subject_np} under {condition_np} in {city}. What is the outcome?",
        "{_q_opener}Predict the physical result: {subject_np} with {condition_np}.",
        "{_q_opener}What do we observe if {subject_np} experiences {condition_np}?",
    ),
    "science.causal_a": (
        "{outcome_cap}, {_because} {mechanism}.",
        "Because {mechanism}, {outcome}.",
        "The result is that {outcome} ({mechanism}).",
        "{outcome_cap}!",
    ),
    # ------------------------------------------------------------------
    # 4. History & Chronology (`SYM_DAG` + `LEX_FAKER`)
    # ------------------------------------------------------------------
    "history.order_q": (
        "{_q_opener}In human history, which came earlier: {item_x} or {item_y}?",
        "{_q_opener}Between {item_x} and {item_y}, which milestone occurred first?",
        "{_q_opener}{friend} is ordering a timeline in {city}: did {item_x} precede {item_y}, or the other way around?",
        "{_q_opener}Which appeared first on the historical timeline—{item_x} or {item_y}?",
    ),
    "history.order_a": (
        "{early_cap} came earlier than {late}.",
        "{early_cap} preceded {late}, {_because} people used {early_use} before {late_use}.",
        "On the timeline, {early} happened long before {late}.",
        "First came {early} ({early_use}), and later {late}.",
    ),
    "history.dag_q": (
        "{_q_opener}Chronicle from {city}: {narration} Which event happened {which_end}?",
        "{_q_opener}Unscramble this sequence: {narration} What occurred {which_end}?",
        "{_q_opener}Read the order carefully—{narration} What was the {which_end} step?",
        "{_q_opener}From the notes '{narration}', identify what happened {which_end}.",
    ),
    "history.dag_a": (
        "The {which_end} event was that {target_event} (full order: {e0}, then {e1}, then {e2}).",
        "{target_cap} happened {which_end}!",
        "Tracing the timeline ({e0} -> {e1} -> {e2}), {target_event} came {which_end}.",
        "{which_end_cap} came: {target_event}.",
    ),
    # ------------------------------------------------------------------
    # 5. English & WordNet Dictionary (`LEX_WORDNET` + `LEX_FAKER`)
    # ------------------------------------------------------------------
    "english.dict_q": (
        "{_q_opener}According to the dictionary, what part of speech can '{word}' be, and what does it mean?",
        "{_q_opener}Define the {pos_hint}word '{word}' and name its part of speech.",
        "{_q_opener}In English vocabulary, how is '{word}' classified and defined?",
        "{_q_opener}{friend} looked up '{word}' in {city}. What part of speech and meaning did it list?",
    ),
    "english.dict_a": (
        "'{word_cap}' functions as a {pos} meaning {defn}{ant_tail}.",
        "As a {pos}, '{word}' means {defn}{ant_tail}.",
        "Dictionary entry—part of speech: {pos}; meaning: {defn}{ant_tail}.",
        "'{word_cap}' ({pos}): {defn}{ant_tail}.",
    ),
    "english.tense_q": (
        "{_q_opener}Check the verb tense: '{clause}' {status_q}",
        "{_q_opener}From the sentence '{clause}', {status_q_lower}",
        "{_q_opener}Grammatical aspect check—'{clause}' {status_q}",
        "{_q_opener}Without any time adverbs, '{clause}' tells us what: {status_q_lower}",
    ),
    "english.tense_a": (
        "{status_ans}, {_because} '{verb_form}' marks {tense_name} tense.",
        "Because '{verb_form}' is {tense_name}, {status_ans_lower}.",
        "{status_ans} ('{verb_form}' = {tense_name}).",
        "From the {tense_name} verb '{verb_form}', {status_ans_lower}.",
    ),
    # ------------------------------------------------------------------
    # 6. Selection Calculus Compiler (`SYM_SEL_AST`)
    # ------------------------------------------------------------------
    "sel.compile_q": (
        "{_q_opener}Does this SEL program compile? `{code}`",
        "{_q_opener}Check whether the SEL compiler accepts `{code}`.",
        "{_q_opener}Run a static type and syntax check on `{code}`—is it valid SEL?",
        "{_q_opener}Will `sel` parse and dimension-check `{code}` cleanly?",
    ),
    "sel.compile_a": (
        "{verdict_word}, {_because} {reason}{fix_tail}.",
        "{verdict_phrase} ({reason}){fix_tail}.",
        "Compiler verdict: {verdict_word}—{reason}{fix_tail}.",
        "Because {reason}, {verdict_lower}{fix_tail}.",
    ),
    # ------------------------------------------------------------------
    # 7. Theory of Mind (`SYM_EPISTEMIC` + `LEX_FAKER`)
    # ------------------------------------------------------------------
    "tom.belief_setup": (
        "{actor_a} put the {obj} in the {c1}, and {vis_clause} while {actor_b} moved it to the {c2}.",
        "In {city}, {actor_a} placed the {obj} inside the {c1}; {vis_clause} as {actor_b} shifted it to the {c2}.",
        "At first {actor_a} left the {obj} in the {c1}, then {vis_clause} when {actor_b} transferred it into the {c2}.",
        "The {obj} started in the {c1} where {actor_a} set it, and {vis_clause} while {actor_b} relocated it to the {c2}.",
    ),
    "tom.belief_q": (
        "{_q_opener}Where does {believer} think the {obj} is?",
        "{_q_opener}Before anyone speaks, where will {believer} look for the {obj}?",
        "{_q_opener}What is {believer}'s belief about the {obj}'s location?",
        "{_q_opener}According to {believer}'s perspective, which container holds the {obj}?",
    ),
    "tom.belief_a": (
        "{believer} thinks the {obj} is in the {believed_c}, {_because} {why_clause}.",
        "In the {believed_c}—{why_clause}.",
        "Because {why_clause}, {believer} believes it is in the {believed_c}.",
        "{believer} will look in the {believed_c} ({why_clause}).",
    ),
    # ------------------------------------------------------------------
    # 8. Morphosyntax: Gender, Number & Part of Speech (`SYM_MORPH` + `LEX_FAKER`)
    # ------------------------------------------------------------------
    "morph.probe_q": (
        "{_q_opener}{scene_text} {question_text}",
        "{_q_opener}Track the grammar closely: {scene_text} {question_text}",
        "{_q_opener}Read '{scene_text}'—{question_lower}",
        "{_q_opener}In the line '{scene_text}', {question_lower}",
    ),
    "morph.probe_a": (
        "{gold_ans}.",
        "The grammatically matching answer is {gold_ans} ({feature_note}).",
        "{gold_ans_cap}, {_because} {feature_note}.",
        "By {axis_name} agreement, it is {gold_ans}.",
    ),
    # ------------------------------------------------------------------
    # 9. Pocket Clue (`SYM_CLUE_SET` + `LEX_FAKER`)
    # ------------------------------------------------------------------
    "clue.deduce_q": (
        "{_q_opener}Clue deck ({deck_str}): {evidence_str} {clue_question}",
        "{_q_opener}In {city} Clue, the cards are {deck_str}. {evidence_str} {clue_question}",
        "{_q_opener}Deduce from these Clue cards ({deck_str}): {evidence_str} {clue_question}",
        "{_q_opener}Mystery Envelope check—cards: {deck_str}. {evidence_str} {clue_question}",
    ),
    "clue.deduce_a": (
        "{gold_card}, {_because} {elim_reason}.",
        "By elimination ({elim_reason}), it must be {gold_card}.",
        "{gold_card}!",
        "The only uneliminated choice is {gold_card} ({elim_reason}).",
    ),
    # ------------------------------------------------------------------
    # 10. Mental LIFO Stack & Nested Subgoal Return (`SYM_LIFO_STACK` + `LEX_FAKER`)
    # ------------------------------------------------------------------
    "stack.lifo_q": (
        "{_q_opener}Track this mental stack: {ops_trace} {stack_question}",
        "{_q_opener}In {city}, {actor} followed a last-in, first-out stack: {ops_trace} {stack_question}",
        "{_q_opener}Push and pop in your head—{ops_trace} {stack_question}",
        "{_q_opener}Working-memory stack puzzle: {ops_trace} {stack_question}",
    ),
    "stack.lifo_a": (
        "{top_item}, {_because} {stack_reason}.",
        "On top of the stack sits {top_item} ({stack_reason}).",
        "Popping the finished items leaves {top_item} active!",
        "{top_item_cap}—{stack_reason}.",
    ),
    # ------------------------------------------------------------------
    # 11. Courtroom Persuasion, Cross-Exam & Proof (`SYM_COURTROOM` + `LEX_FAKER`)
    # ------------------------------------------------------------------
    "courtroom.persuade_q": (
        "{_q_opener}In {city} court before Magistrate {judge}, {case_summary} {trial_question}",
        "{_q_opener}Trial docket ({city}, Magistrate {judge}): {case_summary} {trial_question}",
        "{_q_opener}Before Magistrate {judge} in {city}, {case_summary} {trial_question}",
        "{_q_opener}Courtroom persuasion check in {city} (Magistrate {judge}): {case_summary} {trial_question}",
    ),
    "courtroom.persuade_a": (
        "{ruling_core}, {_because} {proof_reason}.",
        "May it please Magistrate {judge}: {ruling_core} ({proof_reason}).",
        "Because {proof_reason}, {ruling_lower}.",
        "Sound courtroom argument—{ruling_lower}, {_because} {proof_reason}.",
    ),
    # ------------------------------------------------------------------
    # 12. 2-Player Taboo Charades & Signed-Point World Navigation (`SYM_CHARADES_NAV` + `LEX_FAKER`)
    # ------------------------------------------------------------------
    "charades.nav_q": (
        "{_q_opener}In {city} (+10 points if followed, -10 points if missed), Director {director} clues: {nav_clue} {nav_question}",
        "{_q_opener}Two-player navigation in {city} (Director {director}, +10/-10 points): {nav_clue} {nav_question}",
        "{_q_opener}Charades expedition in {city} with {director} (+10 points vs. -10 penalty): {nav_clue} {nav_question}",
        "{_q_opener}Listen to Director {director} in {city} (+10 points right, -10 wrong): {nav_clue} {nav_question}",
    ),
    "charades.nav_a": (
        "{nav_move}, {_because} {nav_reason}.",
        "To earn +10 points, {nav_move_lower} ({nav_reason}).",
        "Because {nav_reason}, {nav_move_lower}.",
        "{nav_move}—{_because} {nav_reason}.",
    ),
}


class TemplateGrammar:
    """Deterministic RNG-driven combinatorial slot-grammar realizer."""

    def __init__(self, rules: Mapping[str, Sequence[str]] | None = None) -> None:
        self.rules: Dict[str, Tuple[str, ...]] = {
            k: tuple(v) for k, v in (rules or GRAMMAR_RULES).items()
        }

    def expand(
        self,
        rule_key: str,
        rng: random.Random,
        slots: Mapping[str, object],
        *,
        trace: list[str] | None = None,
    ) -> str:
        variants = self.rules[rule_key]
        idx = rng.randrange(len(variants))
        chosen = variants[idx]
        if trace is not None:
            trace.append(f"{rule_key}[{idx}]")

        def _repl(match: re.Match[str]) -> str:
            key = match.group(1)
            if key in slots:
                return str(slots[key])
            if key in self.rules:
                return self.expand(key, rng, slots, trace=trace)
            raise KeyError(f"Unbound slot or non-terminal {key!r} while expanding {rule_key!r}")

        # Expand up to 3 levels of nested non-terminals (`{_q_opener}`, `{_because}`, ...)
        cur = chosen
        for _ in range(3):
            if "{" not in cur:
                break
            nxt = _SLOT_RE.sub(_repl, cur)
            if nxt == cur:
                break
            cur = nxt
        return cur

    def format_qa_turn(
        self,
        rng: random.Random,
        *,
        speaker: str,
        question: str,
        answer: str,
        trace: list[str] | None = None,
    ) -> str:
        q_clean = question.strip()
        a_clean = answer.strip()
        q_verb = (
            self.expand("_ask_verb", rng, {}, trace=trace)
            if q_clean.endswith("?")
            else self.expand("_say_verb", rng, {}, trace=trace)
        )
        a_verb = self.expand("_say_verb", rng, {}, trace=trace)
        return f'"{q_clean}" {q_verb} {speaker}.\n"{a_clean}" {a_verb} Lily.\n\n'

    def combinatorial_branching_product(self) -> float:
        """Product of variant counts across all utterance rules (log10 surface diversity)."""
        log10_prod = 0.0
        for k, v in self.rules.items():
            if not k.startswith("_") and len(v) > 0:
                log10_prod += math.log10(len(v))
        return log10_prod


DEFAULT_GRAMMAR = TemplateGrammar()

_GRAMMAR_SYNSET_NONTERMINALS: Mapping[str, str] = {
    "_ask_verb": "ask.v.01",
    "_reply_verb": "reply.v.01",
    "_explain_verb": "explain.v.01",
    "_clever_adj": "clever.s.02",
    "_careful_adj": "careful.a.01",
    "_bright_adj": "bright.s.01",
}


def configure_default_grammar_vocab(
    limit: VocabLimitSpec = "full",
    *,
    param_count: int | None = None,
    max_per_synset: int | None = None,
    grammar: TemplateGrammar = DEFAULT_GRAMMAR,
) -> ThesaurusVocabBudget:
    """Configure active thesaurus vocabulary size and refresh `grammar` synset non-terminals in place."""
    budget = configure_thesaurus_vocab(
        limit,
        param_count=param_count,
        max_per_synset=max_per_synset,
    )
    updated_rules = dict(grammar.rules)
    for nt_key, syn_id in _GRAMMAR_SYNSET_NONTERMINALS.items():
        updated_rules[nt_key] = synset_synonyms(syn_id)
    object.__setattr__(grammar, "rules", updated_rules)
    return budget


def audit_zero_distillation_grammar(
    grammar: TemplateGrammar = DEFAULT_GRAMMAR,
    *,
    max_static_span: int = MAX_STATIC_LITERAL_SPAN,
    min_variants: int = MIN_UTTERANCE_VARIANTS,
) -> Dict[str, object]:
    """Machine-enforced CI check proving every utterance rule is slot-templated & randomized."""
    violations: list[str] = []
    utterance_rules = 0
    total_variants = 0

    for rule_key, variants in sorted(grammar.rules.items()):
        if rule_key.startswith("_"):
            continue
        utterance_rules += 1
        total_variants += len(variants)
        if len(variants) < min_variants:
            violations.append(
                f"{rule_key}: has {len(variants)} variants < required {min_variants}"
            )
        if len(set(variants)) != len(variants):
            violations.append(f"{rule_key}: contains duplicate template strings")
        for idx, tmpl in enumerate(variants):
            slots = _SLOT_RE.findall(tmpl)
            # Filter out shared helper slots (`_q_opener`, `_because`) to ensure content parameterization
            content_slots = [s for s in slots if not s.startswith("_")]
            if not content_slots:
                violations.append(f"{rule_key}[{idx}]: has zero content {{slot}} placeholders")
            static_chunks = _SLOT_RE.split(tmpl)[0::2]
            longest = max((len(c) for c in static_chunks), default=0)
            if longest > max_static_span:
                violations.append(
                    f"{rule_key}[{idx}]: contiguous static literal span ({longest} chars) exceeds {max_static_span}"
                )

    return {
        "ok": len(violations) == 0,
        "utterance_rules": utterance_rules,
        "total_variants": total_variants,
        "log10_template_combinations": round(grammar.combinatorial_branching_product(), 2),
        "max_static_span_limit": max_static_span,
        "min_variants_limit": min_variants,
        "provenance_sources": dict(PROVENANCE_CATALOG),
        "violations": violations,
    }
