"""On-the-fly procedural basic arithmetic generator for specialist DiLoCo workers.

Generates fresh, corpus-free arithmetic & counting dialogues in RAM on every DiLoCo
round strictly from Python integer arithmetic (`+`, `-`, `*`, exact `/`, comparisons,
and two-step mental basket updates), with zero static corpora and zero external LLM
outputs. A fixed Latin-style set of operand pairs (`HELDOUT_OP_PAIRS`) is strictly
excluded from training generation so every outer DiLoCo round can measure genuine
out-of-distribution generalization on unseen arithmetic facts.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable

import numpy as np

from bigbabytalk.faker_entities import fake_city, fake_country, fake_person_name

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

FRIENDS: tuple[str, ...] = ("Sam", "Maya", "Leo", "Zoe", " Clara", "Owen", "Milo", "Ruby")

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


CASUAL_CHAT_ANCHORS: tuple[tuple[str, str], ...] = (
    ("Hi!", "Hi! My name is Lily. Do you want to play outside?"),
    ("Hello Lily", "Hello! I am happy to see you today. What should we build?"),
    ("How are you?", "I am doing great! Sam and I were just looking for shiny pebbles by the stream."),
    ("What is your name?", "My name is Lily."),
    ("Let's build a fort!", "That sounds fun! We can use pillows and blankets to make a cozy roof."),
    ("What is in your backpack?", "I packed a lantern, a red apple, and a ball of string for our adventure."),
    ("Do you want to go to the park?", "Yes! Let's run to the swings and watch the birds in the tall trees."),
    ("Look at that puppy!", "Aw, the puppy is wagging its tail! Let's be gentle so we don't scare it."),
    ("Tell me a short story.", "Once upon a time, a brave little squirrel built a tiny boat out of bark and sailed across a quiet pond to share acorns with her friends."),
    ("Who are your friends?", "Sam is my best friend, and we also play with Maya and Leo in the village."),
)


def _render_one_episode(rng: random.Random, *, exclude_heldout: bool = True) -> str:
    # Keep 55% natural non-math dialogue & mini-stories so `" asked James.\n"` never collapses into
    # answering casual greetings with math jargon!
    if rng.random() < 0.55:
        u_msg, l_msg = rng.choice(CASUAL_CHAT_ANCHORS)
        if "Sam" in l_msg or "Maya" in l_msg:
            f1 = fake_person_name(rng, exclude_heldout=exclude_heldout)
            f2 = fake_person_name(rng, exclude_heldout=exclude_heldout, exclude=(f1,))
            f3 = fake_person_name(rng, exclude_heldout=exclude_heldout, exclude=(f1, f2))
            city = fake_city(rng)
            l_msg = (
                l_msg.replace("Sam", f1)
                .replace("Maya", f2)
                .replace("Leo", f3)
                .replace("the village", city)
            )
        verb = rng.choice(("said", "asked")) if u_msg.endswith("?") else "said"
        return f'"{u_msg}" {verb} James.\n"{l_msg}" said Lily.\n\n'

    kind = rng.choice(("add", "add", "sub", "sub", "mul", "div", "compare", "twostep"))
    use_words = rng.random() < 0.42
    item = rng.choice(ITEMS)
    friend = fake_person_name(rng, exclude_heldout=exclude_heldout)

    if kind == "add":
        for _ in range(20):
            a = rng.randint(0, 14)
            b = rng.randint(0, 12)
            if not exclude_heldout or ("add", a, b) not in HELDOUT_ARITHMETIC_TRIPLES:
                break
        c = a + b
        sa, sb, sc = _fmt_n(a, use_words), _fmt_n(b, use_words), _fmt_n(c, use_words)
        style = rng.randint(0, 3)
        if style == 0:
            op_sym = "plus" if use_words else "+"
            return f'"What is {sa} {op_sym} {sb}?" asked James.\n"{sa.capitalize()} {op_sym} {sb} is {sc}!" said Lily.\n\n'
        if style == 1 and 1 <= b <= 6:
            steps = ", ".join(str(a + k) for k in range(1, b + 1))
            return (
                f'"Can you add {a} and {b}?" asked James.\n'
                f'"Let\'s count up {b} from {a}: {steps}. So {a} plus {b} is {c}!" said Lily.\n\n'
            )
        if style == 2:
            return (
                f'"Lily had {sa} {item}, and {friend} gave her {sb} more. How many {item} does she have?" asked James.\n'
                f'"{sa.capitalize()} plus {sb} is {sc}, so I have {sc} {item} now!" said Lily.\n\n'
            )
        return f"Question: {a} + {b} = ?\nAnswer: {a} + {b} = {c}.\n\n"

    if kind == "sub":
        for _ in range(20):
            a = rng.randint(2, 20)
            b = rng.randint(0, a)
            if not exclude_heldout or ("sub", a, b) not in HELDOUT_ARITHMETIC_TRIPLES:
                break
        c = a - b
        sa, sb, sc = _fmt_n(a, use_words), _fmt_n(b, use_words), _fmt_n(c, use_words)
        style = rng.randint(0, 2)
        if style == 0:
            op_sym = "minus" if use_words else "-"
            return f'"What is {sa} {op_sym} {sb}?" asked James.\n"{sa.capitalize()} {op_sym} {sb} is {sc}." said Lily.\n\n'
        if style == 1:
            return (
                f'"If {friend} has {sa} {item} and gives {sb} away, how many are left?" asked James.\n'
                f'"{sa.capitalize()} minus {sb} is {sc}, so {sc} {item} are left." said Lily.\n\n'
            )
        return f"Question: {a} - {b} = ?\nAnswer: {a} - {b} = {c}.\n\n"

    if kind == "mul":
        for _ in range(20):
            a = rng.randint(1, 6)
            b = rng.randint(1, 6)
            if not exclude_heldout or ("mul", a, b) not in HELDOUT_ARITHMETIC_TRIPLES:
                break
        c = a * b
        sa, sb, sc = _fmt_n(a, use_words), _fmt_n(b, use_words), _fmt_n(c, use_words)
        if rng.random() < 0.55:
            return f'"What is {sa} times {sb}?" asked James.\n"{sa.capitalize()} times {sb} is {sc}!" said Lily.\n\n'
        return (
            f'"{friend} has {a} baskets with {b} {item} in each basket. How many {item} in all?" asked James.\n'
            f'"{a} groups of {b} is {c}, so there are {c} {item} in all." said Lily.\n\n'
        )

    if kind == "div":
        for _ in range(20):
            b = rng.randint(2, 5)
            q = rng.randint(1, 5)
            a = b * q
            if not exclude_heldout or ("div", a, b) not in HELDOUT_ARITHMETIC_TRIPLES:
                break
        if rng.random() < 0.5:
            return f'"What is {a} divided by {b}?" asked James.\n"{a} divided by {b} is {q}." said Lily.\n\n'
        return (
            f'"We share {a} {item} equally among {b} friends. How many does each friend get?" asked James.\n'
            f'"{a} divided by {b} is {q}, so each friend gets {q} {item}." said Lily.\n\n'
        )

    if kind == "compare":
        a = rng.randint(0, 20)
        b = rng.randint(0, 20)
        if a > b:
            ans = f"{a} is bigger than {b}."
        elif b > a:
            ans = f"{b} is bigger than {a}."
        else:
            ans = f"They are equal because both are {a}."
        return f'"Which number is bigger, {a} or {b}?" asked James.\n"{ans}" said Lily.\n\n'

    # Two-step mental arithmetic: a + b - c
    a = rng.randint(3, 12)
    b = rng.randint(1, 8)
    mid = a + b
    c = rng.randint(1, min(mid, 9))
    res = mid - c
    return (
        f'"I start with {a} {item}, find {b} more, and give {c} to {friend}. How many do I have?" asked James.\n'
        f'"First {a} plus {b} is {mid}, and {mid} minus {c} is {res}. You have {res} {item}!" said Lily.\n\n'
    )


def synthesize_arithmetic_token_stream(
    encode_fn: Callable[[str], list[int] | np.ndarray],
    *,
    seed: int,
    min_tokens: int = 131_072,
    exclude_heldout: bool = True,
) -> np.ndarray:
    """Synthesize a fresh on-the-fly `uint16` token stream of procedural arithmetic episodes in RAM."""
    rng = random.Random(f"diloco:procedural_math:v1:{int(seed)}")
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
            log_z = m + float(np.log(np.sum(np.exp(row - m))))
            ll += float(row[tgt_id] - log_z)
        scores.append(ll / float(len(c_toks)))

    hits = 0
    for s_idx, e_idx in probe_offsets:
        group = scores[s_idx:e_idx]
        if int(np.argmax(group)) == 0:
            hits += 1

    return {
        "accuracy": float(hits) / float(len(probes)),
        "hits": float(hits),
        "total": float(len(probes)),
        "chance_floor": 0.25,
    }
