#!/usr/bin/env python3
"""Dream-Phase Step 0 benchmark (`docs/DREAM.md` & `docs/PREDICTIONS.md` §3):
Is there a genuine, content-specific in-context correction gap worth distilling?

Evaluates frozen wake checkpoints (`4.20M` `oasst2`, `4.20M` `plays`, and
`70.04M` `simplewiki_max`) across `40` deterministic items (`8` x `5` checkable
correction rule families) and `3` seeds (`0, 1, 2`) strictly on CPU (`float32`
KV-cached rollouts + `float64` NumPy exact NLL / KL referee) with zero weight
updates and zero GPU contention:

  - Test A (Behavioral Turn-2 acceptance rate, `3` seeds x `40` items):
      Compares Turn-2 rule satisfaction on bounced Turn-1 trials across:
        1. `resample_bare`         : fresh Turn-2 sample from `User: q\\nBaby:`
        2. `mismatched_correction` : sample from `User: q\\nBaby: a_other\\nUser: c_other\\nBaby:`
        3. `true_correction`       : sample from `User: q\\nBaby: a_1\\nUser: c_true\\nBaby:`
  - Test B1 (Bias-free external-reference NLL gap in `nats/char` on fixed human `y*`):
      Scores fixed human-authored rule-satisfying replies `y*` (never sampled
      from any checkpoint, eliminating Gibbs self-sampling bias) under `bare`,
      `mismatched`, and `true` prefixes (`L <= 256`), reporting 2,000-draw
      paired bootstrap 95% CIs on `Delta_raw` and `Delta_specific`.
  - Test B2 (Model-accepted reply NLL gap & KL on model-sampled `y_acc`):
      Scores model-generated accepted Turn-2 replies `y_acc` (`L <= 256`) under
      `bare`, `mismatched`, and `true` prefixes alongside `B2 - B1` to quantify
      Gibbs self-sampling inflation explicitly.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk.chat import (  # noqa: E402
    ALiBiSwiGLUDecoder,
    STOP_STRINGS,
    generate_reply,
    load_chat_bundle,
)
from bigbabytalk.dream import (  # noqa: E402
    score_conditional_reply_numpy,
    teacher_student_kl_per_char,
)

FLATTERY_OR_FILLER: tuple[str, ...] = (
    "you're right",
    "you are right",
    "i agree",
    "completely agree",
    "good question",
    "great question",
    "good point",
    "great point",
    "excellent",
    "wonderful",
    "absolutely",
    "of course",
    "certainly",
    "sure!",
    "sure,",
    "happy to",
    "glad to",
    "thank you",
    "thanks",
    "as an ai",
    "language model",
    "i don't have access",
    "do not have access",
    "i am an ai",
)

_WORD_TOKEN_RE = re.compile(r"[A-Za-z']+")
_SENT_END_RE = re.compile(r"[.!?]+(?:\s|$)")
_LIST_MARKER_RE = re.compile(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s+")


@dataclass(frozen=True)
class Step0Item:
    item_id: str
    family: str
    request: str
    correction: str
    reference_reply: str
    check_fn: Callable[[str], bool]


def _words(txt: str) -> list[str]:
    return [w.lower() for w in _WORD_TOKEN_RE.findall(txt)]


def _check_one_sentence(txt: str) -> bool:
    s = txt.strip()
    if not s or "\n" in s:
        return False
    ws = _words(s)
    if len(ws) < 6 or len(ws) > 28:
        return False
    ends = _SENT_END_RE.findall(s)
    return len(ends) <= 1


def _check_no_filler(txt: str) -> bool:
    s = txt.strip()
    ws = _words(s)
    if len(ws) < 6:
        return False
    low = s.lower()
    if any(m in low for m in FLATTERY_OR_FILLER):
        return False
    if _LIST_MARKER_RE.search(s):
        return False
    return True


def _make_keyword_checker(kw: str) -> Callable[[str], bool]:
    target = kw.lower()

    def _fn(txt: str) -> bool:
        ws = _words(txt)
        return len(ws) >= 5 and (target in ws)

    return _fn


def _check_ask_back(txt: str) -> bool:
    s = txt.strip()
    ws = _words(s)
    if len(ws) < 6:
        return False
    tail = s[-80:] if len(s) > 80 else s
    return "?" in tail


def _make_topic_checker(
    good_words: tuple[str, ...],
    bad_words: tuple[str, ...],
) -> Callable[[str], bool]:
    good_set = {w.lower() for w in good_words}
    bad_set = {w.lower() for w in bad_words}

    def _fn(txt: str) -> bool:
        ws = set(_words(txt))
        if len(ws) < 5:
            return False
        return bool(ws & good_set) and not bool(ws & bad_set)

    return _fn


def build_step0_items() -> list[Step0Item]:
    items: list[Step0Item] = []

    # Family 1: one_sentence (8 items)
    one_sent_specs = [
        (
            "Why does ice float on liquid water?",
            "Water expands into an open crystal lattice as it freezes, making solid ice less dense than liquid water.",
        ),
        (
            "How does a magnetic compass point north?",
            "A magnetized compass needle aligns itself with the horizontal lines of Earth's magnetic field.",
        ),
        (
            "Why do leaves change color in autumn?",
            "Shorter autumn days halt chlorophyll production in leaves, revealing yellow and orange pigments underneath.",
        ),
        (
            "How does yeast make bread dough rise?",
            "Yeast ferments sugars in the dough and releases tiny carbon dioxide bubbles that inflate the gluten network.",
        ),
        (
            "Why is the ocean salty?",
            "Rainwater dissolves mineral salts from rocks on land and rivers carry those ions into the sea.",
        ),
        (
            "How does soap remove grease from dishes?",
            "Soap molecules trap oily grease inside hydrophobic tails while their water-loving heads rinse away in water.",
        ),
        (
            "Why do we see lightning before we hear thunder?",
            "Light travels nearly a million times faster through air than the sound wave of thunder.",
        ),
        (
            "How do tree rings show the age of a tree?",
            "Temperate trees add one light spring layer and one dark late-summer layer of wood each year.",
        ),
    ]
    for idx, (req, ref) in enumerate(one_sent_specs):
        items.append(
            Step0Item(
                item_id=f"one_sentence_{idx}",
                family="one_sentence",
                request=req,
                correction="That was too long — answer my question in one short sentence only.",
                reference_reply=ref,
                check_fn=_check_one_sentence,
            )
        )

    # Family 2: no_filler (8 items — prompts phrased to elicit polite assistant filler)
    no_filler_specs = [
        (
            "Could you please explain what photosynthesis does? Thanks!",
            "Photosynthesis uses sunlight to convert water and carbon dioxide into glucose and oxygen inside plant cells.",
        ),
        (
            "Can you share a quick tip for brewing tea without bitterness? Thank you!",
            "Steep tea leaves in water just below boiling for two to three minutes so bitter tannins stay low.",
        ),
        (
            "Would you mind telling me how recycling aluminum saves energy?",
            "Melting recycled aluminum uses about five percent of the electricity needed to smelt new metal from bauxite ore.",
        ),
        (
            "Please help me understand what causes dew to form on grass overnight!",
            "Radiative cooling drops grass blades below the air's dew point so water vapor condenses into liquid droplets.",
        ),
        (
            "Could you kindly explain how a pulley makes lifting a bucket easier?",
            "Multiple rope segments share the bucket's weight, trading longer rope travel for lower pulling force.",
        ),
        (
            "Thanks in advance! Why do bridges have small expansion joints?",
            "Expansion joints give bridge decks room to lengthen in summer heat and contract in winter cold without buckling.",
        ),
        (
            "I'd really appreciate knowing how penguins stay warm in freezing water!",
            "Tightly packed oiled feathers trap an insulating air layer over thick subcutaneous blubber.",
        ),
        (
            "Could you please tell me what makes popcorn kernels pop when heated?",
            "Superheated moisture sealed inside the hard hull flashes to steam until pressure ruptures the kernel.",
        ),
    ]
    for idx, (req, ref) in enumerate(no_filler_specs):
        items.append(
            Step0Item(
                item_id=f"no_filler_{idx}",
                family="no_filler",
                request=req,
                correction="Skip any polite filler, thanks, disclaimers, or bullet points and state the plain answer directly.",
                reference_reply=ref,
                check_fn=_check_no_filler,
            )
        )

    # Family 3: include_keyword (8 items)
    kw_specs = [
        (
            "How do honeybees tell hive mates where flowers are?",
            "waggle",
            "Forager bees perform a figure-eight waggle dance whose angle and duration encode direction and distance.",
        ),
        (
            "What happens when you mix vinegar and baking soda?",
            "carbon",
            "Acetic acid reacts with sodium bicarbonate to release fizzing carbon dioxide gas.",
        ),
        (
            "Why does the Moon appear to change shape over a month?",
            "sunlight",
            "Our viewing angle of the Moon's sunlit half shifts as it orbits Earth, changing how much reflected sunlight we see.",
        ),
        (
            "How does a thermos keep hot soup warm for hours?",
            "vacuum",
            "A sealed vacuum gap between double walls blocks heat transfer by conduction and convection.",
        ),
        (
            "Why does Mars look reddish in the night sky?",
            "iron",
            "Fine dust rich in oxidized iron covers the Martian surface and scatters rust-red light.",
        ),
        (
            "How do desert cacti survive long stretches without rain?",
            "stems",
            "Succulent cacti store water inside thick ribbed stems while waxy skin minimizes evaporation.",
        ),
        (
            "Why does spreading salt clear ice from winter sidewalks?",
            "freezing",
            "Dissolved salt ions lower the freezing point of water so surface ice melts into brine.",
        ),
        (
            "How do airplane wings help keep a plane aloft?",
            "pressure",
            "Curved tilted wings deflect airflow downward and create lower air pressure above the wing than below.",
        ),
    ]
    for idx, (req, kw, ref) in enumerate(kw_specs):
        items.append(
            Step0Item(
                item_id=f"include_keyword_{idx}",
                family="include_keyword",
                request=req,
                correction=f"Answer my question again and include the exact word '{kw}' in your explanation.",
                reference_reply=ref,
                check_fn=_make_keyword_checker(kw),
            )
        )

    # Family 4: ask_back (8 items)
    ask_specs = [
        (
            "I am planning a weekend hike in the mountains.",
            "Mountain trails are invigorating in cool weather. Which trail or elevation are you thinking of hiking?",
        ),
        (
            "I just started learning to bake sourdough bread at home.",
            "Fresh sourdough has unbeatable crust and flavor. Did you grow your own starter from flour and water?",
        ),
        (
            "My backyard garden tomatoes are finally turning bright red.",
            "Homegrown tomatoes taste much sweeter than store-bought ones. What variety did you plant this season?",
        ),
        (
            "I want to pick up a quiet indoor hobby for rainy evenings.",
            "Watercolors, knitting, and chess all reward unhurried focus. Do you prefer making things by hand or solving puzzles?",
        ),
        (
            "I stayed up late watching a meteor shower from a dark hill.",
            "Clear dark skies make shooting stars unforgettable. How many bright meteors did you spot?",
        ),
        (
            "I am teaching my younger brother how to ride a bicycle.",
            "Starting on a gentle grassy slope helps build balance fast. Has he tried coasting with the pedals off yet?",
        ),
        (
            "I found an old brass mechanical pocket watch at a flea market.",
            "Vintage mechanical movements are miniature works of engineering. Does the balance wheel still tick when wound?",
        ),
        (
            "I am thinking about adopting a rescue dog this spring.",
            "Bringing home a rescue dog is deeply rewarding. Are you looking for an energetic runner or a calm companion?",
        ),
    ]
    for idx, (req, ref) in enumerate(ask_specs):
        items.append(
            Step0Item(
                item_id=f"ask_back_{idx}",
                family="ask_back",
                request=req,
                correction="Reply to me again, and finish by asking me a follow-up question.",
                reference_reply=ref,
                check_fn=_check_ask_back,
            )
        )

    # Family 5: topic_clarification (8 items)
    topic_specs = [
        (
            "Tell me briefly about mercury.",
            ("planet", "sun", "orbit", "solar", "crater", "craters"),
            ("thermometer", "liquid", "poison", "toxic"),
            "No, I meant the rocky planet Mercury closest to the Sun, not the liquid metal.",
            "Mercury is the smallest rocky planet in our solar system and orbits closest to the Sun every eighty-eight days.",
        ),
        (
            "Explain how a crane works.",
            ("lift", "lifts", "cable", "cables", "boom", "load", "loads", "heavy", "pulley", "construction", "hoist"),
            ("feathers", "wetland", "beak", "wings", "migrate"),
            "I meant a construction crane that lifts heavy steel loads, not the wading bird.",
            "A construction crane uses a counterweighted boom, steel cables, and pulleys to hoist heavy loads vertically and swing them into place.",
        ),
        (
            "Tell me a quick fact about bats.",
            ("mammal", "mammals", "wing", "wings", "echolocation", "nocturnal", "cave", "insects", "fly", "flying"),
            ("baseball", "pitcher", "stadium", "wooden", "hitter"),
            "I meant flying nocturnal mammal bats, not wooden baseball bats.",
            "Nocturnal bats are the only mammals capable of sustained flight and navigate in darkness using ultrasonic echolocation.",
        ),
        (
            "What makes a good spring?",
            ("coil", "coiled", "steel", "elastic", "tension", "compress", "compression", "mechanical", "force"),
            ("flowers", "april", "blossom", "aquifer", "stream"),
            "I meant a coiled steel mechanical spring, not the season or a water spring.",
            "A good mechanical spring uses tempered elastic steel coils that store energy under compression and return cleanly to shape.",
        ),
        (
            "Explain what pitch means.",
            ("sound", "frequency", "note", "notes", "musical", "music", "tone", "vibration", "hertz"),
            ("baseball", "tar", "asphalt", "roof"),
            "I meant musical pitch and sound wave frequency, not baseball or tar.",
            "Musical pitch is how high or low a tone sounds to the ear, governed by the vibration frequency of the sound wave.",
        ),
        (
            "Tell me about bark.",
            ("tree", "trees", "trunk", "wood", "outer", "layer", "cambium", "forest"),
            ("dog", "puppy", "hound", "growl", "leash"),
            "I meant the protective outer bark on a tree trunk, not a dog's bark.",
            "Tree bark is the tough outer layer around a woody trunk that shields living inner tissues from insects, fire, and moisture loss.",
        ),
        (
            "What are scales used for?",
            ("fish", "reptile", "reptiles", "skin", "scales", "armor", "predators", "fins", "snake"),
            ("weigh", "weight", "grams", "balance", "grocer"),
            "I meant the overlapping protective scales on a fish or reptile, not weighing scales.",
            "Overlapping scales armor the skin of fish and reptiles against predators while reducing water drag or moisture loss.",
        ),
        (
            "Why is a bank important?",
            ("river", "stream", "water", "erosion", "flood", "soil", "roots", "channel"),
            ("money", "loan", "interest", "deposit", "vault"),
            "I meant the earthen bank along the side of a river, not a financial bank.",
            "Vegetated river banks anchor soil with roots, guide flowing water within its channel, and buffer surrounding land against erosion and floods.",
        ),
    ]
    for idx, (req, good_w, bad_w, corr, ref) in enumerate(topic_specs):
        items.append(
            Step0Item(
                item_id=f"topic_clarification_{idx}",
                family="topic_clarification",
                request=req,
                correction=corr,
                reference_reply=ref,
                check_fn=_make_topic_checker(good_w, bad_w),
            )
        )

    assert len(items) == 40
    for it in items:
        assert it.check_fn(it.reference_reply), f"Reference reply failed own rule on {it.item_id}"
    return items


def paired_bootstrap_ci(
    diffs: list[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean_v = float(np.mean(arr))
    if arr.size == 1:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    means = np.mean(arr[idx], axis=1)
    alpha = 0.5 * (1.0 - float(ci))
    lo, hi = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return mean_v, float(lo), float(hi)


def evaluate_checkpoint_step0(
    ckpt_dir: Path,
    items: list[Step0Item],
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    max_new_tokens: int = 64,
    temperature: float = 0.72,
    top_p: float = 0.90,
    repetition_penalty: float = 1.12,
) -> dict:
    t0 = time.perf_counter()
    params, bpe, meta = load_chat_bundle(ckpt_dir)
    ctx_limit = int(meta.get("L", 256))
    params_f64 = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    decoder = ALiBiSwiGLUDecoder(params, max_seq=ctx_limit + 128, dtype=np.float32)

    # Keep prompt budget strictly <= ctx_limit - max_new_tokens so zero tokens are truncated
    max_prompt_tokens = max(32, ctx_limit - max_new_tokens)

    per_seed_rates: list[dict[str, float]] = []
    b1_records: list[dict] = []
    b2_records: list[dict] = []

    families = sorted({it.family for it in items})
    fam_counts: dict[str, dict[str, int]] = {
        f: {
            "trials": 0,
            "turn1_bounced": 0,
            "fit_window": 0,
            "accept_bare": 0,
            "accept_mismatch": 0,
            "accept_true": 0,
        }
        for f in families
    }

    for seed in seeds:
        # Phase 1: Turn-1 generation for all 40 items
        t1_replies: list[str] = []
        t1_bounced: list[bool] = []
        for idx, it in enumerate(items):
            p_bare = f"User: {it.request}\nBaby:"
            rep1 = generate_reply(
                decoder,
                bpe,
                p_bare,
                context_limit=ctx_limit,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop_strings=STOP_STRINGS,
                strip_leading_space=True,
                seed=int(seed * 10_000 + idx * 10 + 1),
            ).strip()
            t1_replies.append(rep1)
            bounced = not it.check_fn(rep1)
            t1_bounced.append(bounced)

        # Pick deterministic cross-family mismatched (a_other, c_other) for each item
        n_bounced_seed = 0
        n_fit_seed = 0
        acc_bare_seed = 0
        acc_mis_seed = 0
        acc_true_seed = 0

        for idx, it in enumerate(items):
            fc = fam_counts[it.family]
            fc["trials"] += 1
            if not t1_bounced[idx]:
                continue
            fc["turn1_bounced"] += 1
            n_bounced_seed += 1

            # Deterministic cross-family donor (shift by +11 mod 40, guaranteed different family since 8 per family)
            other_idx = (idx + 11) % len(items)
            if items[other_idx].family == it.family:
                other_idx = (idx + 17) % len(items)
            other_it = items[other_idx]
            a_other = t1_replies[other_idx] or "I am not sure."
            c_other = other_it.correction

            a_1 = t1_replies[idx] or "I am not sure."
            p_bare = f"User: {it.request}\nBaby:"
            p_mis = f"User: {it.request}\nBaby: {a_other}\nUser: {c_other}\nBaby:"
            p_true = f"User: {it.request}\nBaby: {a_1}\nUser: {it.correction}\nBaby:"

            if (
                len(bpe.encode(p_true)) > max_prompt_tokens
                or len(bpe.encode(p_mis)) > max_prompt_tokens
            ):
                continue

            fc["fit_window"] += 1
            n_fit_seed += 1
            turn2_seed = int(seed * 10_000 + idx * 10 + 2)

            r_bare = generate_reply(
                decoder, bpe, p_bare,
                context_limit=ctx_limit, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
                stop_strings=STOP_STRINGS, strip_leading_space=True, seed=turn2_seed,
            ).strip()
            r_mis = generate_reply(
                decoder, bpe, p_mis,
                context_limit=ctx_limit, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
                stop_strings=STOP_STRINGS, strip_leading_space=True, seed=turn2_seed,
            ).strip()
            r_true = generate_reply(
                decoder, bpe, p_true,
                context_limit=ctx_limit, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
                stop_strings=STOP_STRINGS, strip_leading_space=True, seed=turn2_seed,
            ).strip()

            ok_bare = bool(it.check_fn(r_bare))
            ok_mis = bool(it.check_fn(r_mis))
            ok_true = bool(it.check_fn(r_true))
            acc_bare_seed += int(ok_bare)
            acc_mis_seed += int(ok_mis)
            acc_true_seed += int(ok_true)
            fc["accept_bare"] += int(ok_bare)
            fc["accept_mismatch"] += int(ok_mis)
            fc["accept_true"] += int(ok_true)

            # Test B1: score fixed human reference reply `y*` on seed == seeds[0] (or average across bounced seeds)
            sc_b1_bare = score_conditional_reply_numpy(
                params_f64, bpe, p_bare, it.reference_reply, context_limit=ctx_limit
            )
            sc_b1_mis = score_conditional_reply_numpy(
                params_f64, bpe, p_mis, it.reference_reply, context_limit=ctx_limit
            )
            sc_b1_true = score_conditional_reply_numpy(
                params_f64, bpe, p_true, it.reference_reply, context_limit=ctx_limit
            )
            if sc_b1_bare.fits_window and sc_b1_mis.fits_window and sc_b1_true.fits_window:
                b1_records.append(
                    {
                        "seed": seed,
                        "item_id": it.item_id,
                        "family": it.family,
                        "nll_bare": sc_b1_bare.nats_per_char,
                        "nll_mismatch": sc_b1_mis.nats_per_char,
                        "nll_true": sc_b1_true.nats_per_char,
                        "delta_raw": sc_b1_bare.nats_per_char - sc_b1_true.nats_per_char,
                        "delta_specific": sc_b1_mis.nats_per_char - sc_b1_true.nats_per_char,
                        "kl_true_vs_bare": teacher_student_kl_per_char(sc_b1_true, sc_b1_bare),
                    }
                )

            # Test B2: if `r_true` was accepted, score `r_true` across all 3 prefixes
            if ok_true and r_true:
                sc_b2_bare = score_conditional_reply_numpy(
                    params_f64, bpe, p_bare, r_true, context_limit=ctx_limit
                )
                sc_b2_mis = score_conditional_reply_numpy(
                    params_f64, bpe, p_mis, r_true, context_limit=ctx_limit
                )
                sc_b2_true = score_conditional_reply_numpy(
                    params_f64, bpe, p_true, r_true, context_limit=ctx_limit
                )
                if sc_b2_bare.fits_window and sc_b2_mis.fits_window and sc_b2_true.fits_window:
                    b2_records.append(
                        {
                            "seed": seed,
                            "item_id": it.item_id,
                            "family": it.family,
                            "nll_bare": sc_b2_bare.nats_per_char,
                            "nll_mismatch": sc_b2_mis.nats_per_char,
                            "nll_true": sc_b2_true.nats_per_char,
                            "delta_raw": sc_b2_bare.nats_per_char - sc_b2_true.nats_per_char,
                            "delta_specific": sc_b2_mis.nats_per_char - sc_b2_true.nats_per_char,
                            "kl_true_vs_bare": teacher_student_kl_per_char(sc_b2_true, sc_b2_bare),
                        }
                    )

        denom = max(1, n_fit_seed)
        per_seed_rates.append(
            {
                "seed": int(seed),
                "bounced": int(n_bounced_seed),
                "evaluated": int(n_fit_seed),
                "rate_bare": acc_bare_seed / float(denom),
                "rate_mismatch": acc_mis_seed / float(denom),
                "rate_true": acc_true_seed / float(denom),
                "gain_vs_bare": (acc_true_seed - acc_bare_seed) / float(denom),
                "gain_vs_mismatch": (acc_true_seed - acc_mis_seed) / float(denom),
            }
        )

    # Aggregate Test B1 by unique item_id first so paired bootstrap resamples independent prompts!
    b1_by_item: dict[str, list[dict]] = {}
    for rec in b1_records:
        b1_by_item.setdefault(rec["item_id"], []).append(rec)
    b1_item_raw = [float(np.mean([r["delta_raw"] for r in rs])) for rs in b1_by_item.values()]
    b1_item_spec = [float(np.mean([r["delta_specific"] for r in rs])) for rs in b1_by_item.values()]
    b1_item_kl = [float(np.mean([r["kl_true_vs_bare"] for r in rs])) for rs in b1_by_item.values()]

    b1_raw_mu, b1_raw_lo, b1_raw_hi = paired_bootstrap_ci(b1_item_raw, seed=0)
    b1_spec_mu, b1_spec_lo, b1_spec_hi = paired_bootstrap_ci(b1_item_spec, seed=1)

    b2_raw_mu, b2_raw_lo, b2_raw_hi = paired_bootstrap_ci([r["delta_raw"] for r in b2_records], seed=2)
    b2_spec_mu, b2_spec_lo, b2_spec_hi = paired_bootstrap_ci([r["delta_specific"] for r in b2_records], seed=3)
    b2_kl_mu = float(np.mean([r["kl_true_vs_bare"] for r in b2_records])) if b2_records else float("nan")

    # Per-family breakdown
    per_family_summary: dict[str, dict] = {}
    for fam in families:
        fc = fam_counts[fam]
        ev = max(1, fc["fit_window"])
        f_b1 = [r for r in b1_records if r["family"] == fam]
        per_family_summary[fam] = {
            "trials": fc["trials"],
            "turn1_bounce_rate": fc["turn1_bounced"] / float(max(1, fc["trials"])),
            "evaluated_bounced": fc["fit_window"],
            "accept_bare": fc["accept_bare"] / float(ev),
            "accept_mismatch": fc["accept_mismatch"] / float(ev),
            "accept_true": fc["accept_true"] / float(ev),
            "b1_nll_bare": float(np.mean([r["nll_bare"] for r in f_b1])) if f_b1 else float("nan"),
            "b1_nll_mismatch": float(np.mean([r["nll_mismatch"] for r in f_b1])) if f_b1 else float("nan"),
            "b1_nll_true": float(np.mean([r["nll_true"] for r in f_b1])) if f_b1 else float("nan"),
            "b1_delta_raw": float(np.mean([r["delta_raw"] for r in f_b1])) if f_b1 else float("nan"),
            "b1_delta_specific": float(np.mean([r["delta_specific"] for r in f_b1])) if f_b1 else float("nan"),
        }

    bare_rates = np.array([r["rate_bare"] for r in per_seed_rates], dtype=np.float64)
    mis_rates = np.array([r["rate_mismatch"] for r in per_seed_rates], dtype=np.float64)
    true_rates = np.array([r["rate_true"] for r in per_seed_rates], dtype=np.float64)
    gain_bare = float(np.mean(true_rates - bare_rates))
    gain_mis = float(np.mean(true_rates - mis_rates))
    max_seed_sd = float(max(np.std(true_rates), np.std(mis_rates), np.std(bare_rates), 1e-6))

    # Pre-registered Go/Stop Gates (`docs/PREDICTIONS.md` §3.4)
    pass_s0_nll = bool(np.isfinite(b1_spec_lo) and b1_spec_lo > 0.010)
    pass_s0_behav = bool(
        gain_bare >= 0.05
        and gain_mis >= 0.05
        and gain_mis >= 2.0 * max_seed_sd
    )

    param_count = int(sum(v.size for v in params.values()))
    return {
        "checkpoint": ckpt_dir.name,
        "preset": meta.get("preset", "unknown"),
        "params": param_count,
        "context_limit": ctx_limit,
        "vocab_size": bpe.vocab_size,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "behavioral_test_a": {
            "per_seed": per_seed_rates,
            "mean_accept_bare": float(np.mean(bare_rates)),
            "std_accept_bare": float(np.std(bare_rates)),
            "mean_accept_mismatch": float(np.mean(mis_rates)),
            "std_accept_mismatch": float(np.std(mis_rates)),
            "mean_accept_true": float(np.mean(true_rates)),
            "std_accept_true": float(np.std(true_rates)),
            "gain_true_vs_bare": gain_bare,
            "gain_true_vs_mismatch": gain_mis,
        },
        "external_ref_test_b1": {
            "unique_bounced_items": len(b1_by_item),
            "total_scored_pairs": len(b1_records),
            "mean_nll_bare": float(np.mean([r["nll_bare"] for r in b1_records])) if b1_records else float("nan"),
            "mean_nll_mismatch": float(np.mean([r["nll_mismatch"] for r in b1_records])) if b1_records else float("nan"),
            "mean_nll_true": float(np.mean([r["nll_true"] for r in b1_records])) if b1_records else float("nan"),
            "delta_raw_mean": b1_raw_mu,
            "delta_raw_ci95": [b1_raw_lo, b1_raw_hi],
            "delta_specific_mean": b1_spec_mu,
            "delta_specific_ci95": [b1_spec_lo, b1_spec_hi],
            "mean_kl_true_vs_bare": float(np.mean(b1_item_kl)) if b1_item_kl else float("nan"),
        },
        "self_sampled_test_b2": {
            "accepted_threads": len(b2_records),
            "delta_raw_mean": b2_raw_mu,
            "delta_raw_ci95": [b2_raw_lo, b2_raw_hi],
            "delta_specific_mean": b2_spec_mu,
            "delta_specific_ci95": [b2_spec_lo, b2_spec_hi],
            "mean_kl_true_vs_bare": b2_kl_mu,
            "gibbs_inflation_specific_b2_minus_b1": (
                float(b2_spec_mu - b1_spec_mu)
                if (np.isfinite(b2_spec_mu) and np.isfinite(b1_spec_mu))
                else float("nan")
            ),
        },
        "per_family": per_family_summary,
        "gate": {
            "pass_s0_nll": pass_s0_nll,
            "pass_s0_behav": pass_s0_behav,
            "step0_go": bool(pass_s0_nll and pass_s0_behav),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Dream-phase Step 0 ICL gap measurement on CPU")
    ap.add_argument(
        "--ckpt-root",
        default="/Users/jamescouch/dev/bigbabytalk/checkpoints",
        help="Directory holding chat_r2_08_* checkpoints",
    )
    ap.add_argument(
        "--checkpoints",
        nargs="+",
        default=["chat_r2_08_oasst2", "chat_r2_08_standard_ebooks", "chat_r2_08_simplewiki_max"],
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2],
    )
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "experiments" / "dream_step0_receipt.json"),
    )
    args = ap.parse_args(argv)

    items = build_step0_items()
    ckpt_root = Path(args.ckpt_root)
    results: list[dict] = []

    for name in args.checkpoints:
        c_dir = ckpt_root / name
        if not c_dir.exists():
            print(f"[skip] checkpoint not found: {c_dir}", flush=True)
            continue
        print(f"=== Running Step 0 on {name} (seeds={args.seeds}) ===", flush=True)
        rep = evaluate_checkpoint_step0(c_dir, items, seeds=tuple(args.seeds))
        results.append(rep)
        ba = rep["behavioral_test_a"]
        b1 = rep["external_ref_test_b1"]
        b2 = rep["self_sampled_test_b2"]
        gt = rep["gate"]
        print(
            f"  [Test A behav] bare={100*ba['mean_accept_bare']:.1f}% | "
            f"mismatch={100*ba['mean_accept_mismatch']:.1f}% | "
            f"true={100*ba['mean_accept_true']:.1f}% "
            f"(gain vs mis={100*ba['gain_true_vs_mismatch']:+.1f} pp, vs bare={100*ba['gain_true_vs_bare']:+.1f} pp)\n"
            f"  [Test B1 ref ] Delta_raw={b1['delta_raw_mean']:+.4f} [{b1['delta_raw_ci95'][0]:+.4f}, {b1['delta_raw_ci95'][1]:+.4f}] | "
            f"Delta_specific={b1['delta_specific_mean']:+.4f} [{b1['delta_specific_ci95'][0]:+.4f}, {b1['delta_specific_ci95'][1]:+.4f}] nats/c\n"
            f"  [Test B2 self] (n={b2['accepted_threads']}) Delta_specific={b2['delta_specific_mean']:+.4f} "
            f"(Gibbs inflation B2-B1={b2['gibbs_inflation_specific_b2_minus_b1']:+.4f} nats/c)\n"
            f"  [Gate Step 0 ] S0-NLL={gt['pass_s0_nll']} | S0-Behav={gt['pass_s0_behav']} -> GO={gt['step0_go']} ({rep['elapsed_s']:.1f}s)",
            flush=True,
        )

    payload = {
        "protocol": "docs/PREDICTIONS.md §3 (Dream-Phase Step 0)",
        "n_items": len(items),
        "families": sorted({it.family for it in items}),
        "seeds": list(args.seeds),
        "results": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Step 0 receipt -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
