"""On-the-fly procedural basic arithmetic generator via `TemplateGrammar` (`zero corpora, zero distillation`).

Separates exact Python integer arithmetic (`SYM_ARITH`) + `Faker` proper nouns (`LEX_FAKER`)
from randomized multi-variant surface realization (`bigbabytalk.template_grammar.DEFAULT_GRAMMAR`).
Zero static story paragraphs or external LLM outputs exist anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable

import numpy as np

from bigbabytalk.faker_entities import fake_city, fake_person_name
from bigbabytalk.template_grammar import DEFAULT_GRAMMAR
from bigbabytalk.thesaurus import wordnet_monosemous_pos_pools

WORD_NUMS: dict[int, str] = {
    0: "zero",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
    14: "fourteen",
    15: "fifteen",
    16: "sixteen",
    17: "seventeen",
    18: "eighteen",
    19: "nineteen",
    20: "twenty",
    21: "twenty-one",
    22: "twenty-two",
    23: "twenty-three",
    24: "twenty-four",
}

ITEMS: tuple[str, ...] = (
    "apples",
    "berries",
    "marbles",
    "shells",
    "pebbles",
    "cookies",
    "acorns",
    "stars",
    "blocks",
    "flowers",
)

# Backwards-compatible export for legacy callers; new episodes sample `fake_person_name(rng)` dynamically.
FRIENDS: tuple[str, ...] = ("Sam", "Maya", "Leo", "Zoe", "Clara", "Owen", "Milo", "Ruby")

# Strictly withheld (op, a, b) triples never emitted during procedural training
HELDOUT_ARITHMETIC_TRIPLES: frozenset[tuple[str, int, int]] = frozenset(
    {
        ("add", 7, 8),
        ("add", 8, 7),
        ("add", 9, 6),
        ("add", 6, 9),
        ("add", 11, 7),
        ("add", 12, 5),
        ("sub", 15, 8),
        ("sub", 14, 6),
        ("sub", 17, 9),
        ("sub", 13, 5),
        ("mul", 3, 6),
        ("mul", 6, 3),
        ("mul", 4, 5),
        ("mul", 5, 4),
        ("div", 12, 4),
        ("div", 15, 3),
    }
)


def _fmt_n(n: int, use_words: bool) -> str:
    if use_words and n in WORD_NUMS:
        return WORD_NUMS[n]
    return str(n)


def _render_one_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    """Synthesize one symbolic arithmetic episode realized through randomized `DEFAULT_GRAMMAR` templates."""
    g = DEFAULT_GRAMMAR
    speaker = "James" if rng.random() < 0.70 else fake_person_name(rng, exclude_heldout=exclude_heldout)
    friend = fake_person_name(rng, exclude_heldout=exclude_heldout, exclude=(speaker,))
    friend2 = fake_person_name(rng, exclude_heldout=exclude_heldout, exclude=(speaker, friend))
    city = fake_city(rng)
    item = rng.choice(ITEMS)
    use_words = rng.random() < 0.42

    kind = rng.choice(("add", "add", "sub", "sub", "mul", "div", "compare", "twostep"))

    if kind in ("add", "sub", "mul", "div"):
        if kind == "add":
            for _ in range(24):
                a, b = rng.randint(0, 14), rng.randint(0, 12)
                if not (exclude_heldout and ("add", a, b) in HELDOUT_ARITHMETIC_TRIPLES):
                    break
            ans = a + b
            op_sym, op_word, op_story, op_phrase = "+", "plus", "finds", "added to"
        elif kind == "sub":
            for _ in range(24):
                a = rng.randint(2, 20)
                b = rng.randint(1, a)
                if not (exclude_heldout and ("sub", a, b) in HELDOUT_ARITHMETIC_TRIPLES):
                    break
            ans = a - b
            op_sym, op_word, op_story, op_phrase = "-", "minus", "gives away", "minus"
        elif kind == "mul":
            for _ in range(24):
                a, b = rng.randint(2, 6), rng.randint(2, 6)
                if not (exclude_heldout and ("mul", a, b) in HELDOUT_ARITHMETIC_TRIPLES):
                    break
            ans = a * b
            op_sym, op_word, op_story, op_phrase = "*", "times", "packs into groups of", "multiplied by"
        else:
            for _ in range(24):
                b = rng.randint(2, 6)
                ans = rng.randint(2, 6)
                a = b * ans
                if not (exclude_heldout and ("div", a, b) in HELDOUT_ARITHMETIC_TRIPLES):
                    break
            op_sym, op_word, op_story, op_phrase = "/", "divided by", "shares equally among", "divided into groups of"

        a_s = _fmt_n(a, use_words)
        b_s = _fmt_n(b, use_words)
        ans_s = _fmt_n(ans, use_words)
        slots = {
            "a_str": a_s,
            "a_cap": a_s.capitalize(),
            "b_str": b_s,
            "ans_str": ans_s,
            "ans_cap": ans_s.capitalize(),
            "op_sym": op_sym,
            "op_word": op_word,
            "op_story": op_story,
            "op_phrase": op_phrase,
            "friend": friend,
            "city": city,
            "item": item,
        }
        q = g.expand("math.binary_q", rng, slots)
        a_txt = g.expand("math.binary_a", rng, slots)
        return g.format_qa_turn(rng, speaker=speaker, question=q, answer=a_txt)

    if kind == "compare":
        a = rng.randint(1, 22)
        b = rng.choice([x for x in range(1, 23) if x != a])
        ask_larger = rng.random() < 0.5
        win_v = max(a, b) if ask_larger else min(a, b)
        lose_v = min(a, b) if ask_larger else max(a, b)
        win_holder = friend if win_v == a else friend2
        a_s, b_s = _fmt_n(a, use_words), _fmt_n(b, use_words)
        win_s, lose_s = _fmt_n(win_v, use_words), _fmt_n(lose_v, use_words)
        slots = {
            "a_str": a_s,
            "b_str": b_s,
            "win_val_str": win_s,
            "win_val_cap": win_s.capitalize(),
            "lose_val_str": lose_s,
            "win_holder": win_holder,
            "cmp_target": "larger" if ask_larger else "smaller",
            "cmp_more_less": "more" if ask_larger else "fewer",
            "friend": friend,
            "friend2": friend2,
            "item": item,
        }
        q = g.expand("math.compare_q", rng, slots)
        a_txt = g.expand("math.compare_a", rng, slots)
        return g.format_qa_turn(rng, speaker=speaker, question=q, answer=a_txt)

    # Two-step: (a + b) - c (guard intermediate `a + b` against held-out triples!)
    while True:
        a = rng.randint(3, 12)
        b = rng.randint(2, 9)
        if not (exclude_heldout and (("add", a, b) in HELDOUT_ARITHMETIC_TRIPLES or ("add", b, a) in HELDOUT_ARITHMETIC_TRIPLES)):
            break
    if rng.random() < 0.65:
        wn_nouns = wordnet_monosemous_pos_pools().get("nouns", ())
        if wn_nouns:
            item = rng.choice(wn_nouns)
    mid = a + b
    c = rng.randint(1, mid - 1)
    ans = mid - c
    a_s, b_s, c_s = _fmt_n(a, use_words), _fmt_n(b, use_words), _fmt_n(c, use_words)
    mid_s, ans_s = _fmt_n(mid, use_words), _fmt_n(ans, use_words)
    slots = {
        "a_str": a_s,
        "a_cap": a_s.capitalize(),
        "b_str": b_s,
        "c_str": c_s,
        "mid_str": mid_s,
        "ans_str": ans_s,
        "friend": friend,
        "friend2": friend2,
        "city": city,
        "item": item,
    }
    q = g.expand("math.twostep_q", rng, slots)
    a_txt = g.expand("math.twostep_a", rng, slots)
    return g.format_qa_turn(rng, speaker=speaker, question=q, answer=a_txt)


def synthesize_procedural_arithmetic_token_stream(
    encode_fn: Callable[[str], list[int] | np.ndarray],
    *,
    seed: int,
    min_tokens: int = 131_072,
    exclude_heldout: bool = True,
) -> np.ndarray:
    """Synthesize an on-the-fly `uint16` BPE token stream of pure procedural arithmetic in RAM."""
    rng = random.Random(f"diloco:procedural_math:v2:{int(seed)}")
    chunks: list[np.ndarray] = []
    total = 0
    batch_texts: list[str] = []

    while total < min_tokens:
        batch_texts.clear()
        for _ in range(128):
            batch_texts.append(_render_one_episode(rng, exclude_heldout=exclude_heldout))
        ids = np.asarray(encode_fn("".join(batch_texts)), dtype=np.uint16)
        chunks.append(ids)
        total += int(ids.size)

    return np.concatenate(chunks, axis=0)


synthesize_arithmetic_token_stream = synthesize_procedural_arithmetic_token_stream


@dataclass(frozen=True)
class HeldoutMathProbe:
    label: str
    prompt: str
    correct_continuation: str
    distractors: tuple[str, ...]


def build_heldout_arithmetic_probes() -> tuple[HeldoutMathProbe, ...]:
    """Build deterministic unseen OOD arithmetic probes matching `HELDOUT_ARITHMETIC_TRIPLES`."""
    raw = (
        ("7+8", '"What is 7 + 8?" asked James.\n"7 + 8 is', " 15", (" 14", " 16", " 13")),
        ("9+6", '"What is nine plus six?" asked James.\n"Nine plus six is', " fifteen", (" fourteen", " sixteen", " thirteen")),
        ("11+7", '"What is 11 + 7?" asked James.\n"11 + 7 is', " 18", (" 17", " 19", " 16")),
        ("12+5", '"What is 12 + 5?" asked James.\n"12 + 5 is', " 17", (" 16", " 18", " 15")),
        ("15-8", '"What is 15 - 8?" asked James.\n"15 - 8 is', " 7", (" 6", " 8", " 9")),
        ("14-6", '"What is fourteen minus six?" asked James.\n"Fourteen minus six is', " eight", (" seven", " nine", " six")),
        ("17-9", '"What is 17 - 9?" asked James.\n"17 - 9 is', " 8", (" 7", " 9", " 6")),
        ("13-5", '"What is 13 - 5?" asked James.\n"13 - 5 is', " 8", (" 7", " 9", " 6")),
        ("3*6", '"What is 3 times 6?" asked James.\n"3 times 6 is', " 18", (" 15", " 16", " 12")),
        ("4*5", '"What is four times five?" asked James.\n"Four times five is', " twenty", (" sixteen", " eighteen", " fifteen")),
        ("12/4", '"What is 12 divided by 4?" asked James.\n"12 divided by 4 is', " 3", (" 2", " 4", " 6")),
        ("15/3", '"What is 15 divided by 3?" asked James.\n"15 divided by 3 is', " 5", (" 3", " 4", " 6")),
    )
    return tuple(HeldoutMathProbe(*item) for item in raw)


def evaluate_heldout_arithmetic_accuracy(
    params: dict[str, np.ndarray],
    encode_fn: Callable[[str], list[int] | np.ndarray],
    *,
    L: int = 512,
) -> dict[str, float]:
    """Score unseen OOD 4-way multiple-choice arithmetic probes in one batched forward pass."""
    from . import reference

    probes = build_heldout_arithmetic_probes()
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
            lse = m + float(np.log(np.sum(np.exp(row - m))))
            ll += float(row[tgt_id]) - lse
        scores.append(ll)

    correct = 0
    for s0, s1 in probe_offsets:
        group = scores[s0:s1]
        best_idx = int(np.argmax(group))
        if best_idx == 0:
            correct += 1

    total = len(probes)
    return {
        "correct": float(correct),
        "total": float(total),
        "accuracy": float(correct) / float(max(1, total)),
        "chance_floor": 0.25,
    }
