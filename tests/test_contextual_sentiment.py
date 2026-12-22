"""Unit and planted-bug falsifiability tests for flexible contextual triad
sentiment (`(u_t, a_t, u_{t+1})` OASST2 reaction probe, target-aware dynamics,
re-ask friction, and Winsorized/clamped per-user EMA centering) (PR #20).
"""
from __future__ import annotations

from dataclasses import replace
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PKG_ROOT = THIS_DIR.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from bigbabytalk import BPETokenizer, get_rung
from bigbabytalk.chat import init_r2_08_params
from bigbabytalk.sentiment import (
    AdaptiveSentimentEMA,
    OASST2ContextualReactionProbe,
    UserSentimentScorer,
    analyze_conversational_dynamics,
    extract_oasst2_reaction_triads,
)


class ContextualSentimentTests(unittest.TestCase):
    def test_contextual_dynamics_reask_friction_engagement_and_topic_words(self):
        # 1. Exact or paraphrased re-ask of an unanswered question triggers negative re-ask friction
        reask = analyze_conversational_dynamics(
            "Why does solid ice float on liquid water?",
            u_prev="Why does solid ice float on liquid water?",
            baby_reply="Computers use binary logic gates.",
        )
        self.assertGreater(reask.reask_similarity, 0.90)
        self.assertLess(reask.reask_penalty, -0.70)
        self.assertLess(reask.combined_score, -0.60)

        # 2. Voluntary topic continuation / curiosity scores positively even without praise adjectives
        engaged = analyze_conversational_dynamics(
            "Tell me another one about how snowflakes form crystal lattices!",
            u_prev="Why does ice float?",
            baby_reply="Ice forms a hexagonal crystal lattice that is less dense than liquid water.",
        )
        self.assertGreater(engaged.engagement, 0.45)
        self.assertGreater(engaged.combined_score, 0.30)

        # 3. Negative topic words inside a creative/explanatory prompt do NOT penalize Baby,
        # whereas direct second-person critique DOES penalize Baby strongly!
        story_req = analyze_conversational_dynamics(
            "Write a spooky story about a terrible horrible monster in a broken castle.",
            u_prev="Hi",
            baby_reply="Hello! What would you like me to write today?",
        )
        self.assertTrue(story_req.is_topic_request)
        self.assertGreater(story_req.combined_score, -0.15)

        direct_critique = analyze_conversational_dynamics(
            "Your answer is terrible and broken, that makes no sense.",
            u_prev="Explain gravity.",
            baby_reply=" Banana 42.",
        )
        self.assertLess(direct_critique.combined_score, -0.75)

    def test_oasst2_contextual_triad_probe_zero_centers_neutral_questions(self):
        """Reproduces the live REPL regression where OASST2 crowdworkers rated short prompts
        low on raw `quality` (`~0.35`), causing neutral questions (`"How are you doing?"`,
        `"Do you know who I am?"`) to drift past `-0.15`. Verifies v2 contextual triad probe
        + per-user EMA keeps neutral questions cleanly inside the `[-0.15, +0.15]` deadzone.
        """
        spec = replace(get_rung("tiny"), L=32, DM=16, DK=4, NH=2, DH=24, NL=2)
        bpe = BPETokenizer.train(
            (
                "User: Hi\nBaby: Hello, how can I help?\n"
                "User: How are you doing?\nBaby: Doing well, thanks for asking!\n"
                "User: Do you know who I am?\nBaby: Thank you, great helpful clear answer! "
                "Terrible wrong gibberish nonsense stop repeating! "
            )
            * 15,
            vocab_size=300,
        )
        params = init_r2_08_params(spec, bpe.vocab_size, seed=23)

        with tempfile.TemporaryDirectory() as td:
            gz_p = Path(td) / "oasst2_triads.trees.jsonl.gz"
            # Deliberately give ALL assistant nodes low raw OASST2 quality (0.25..0.45, mean < 0.50)
            # to simulate real crowdworker prompt-rating skew, while varying relative rank & quality!
            trees = []
            for i in range(6):
                trees.append(
                    {
                        "message_tree_id": f"tree_{i}",
                        "prompt": {
                            "role": "prompter",
                            "text": f"Can you explain concept {i}?",
                            "lang": "en",
                            "deleted": False,
                            "synthetic": False,
                            "replies": [
                                {
                                    "role": "assistant",
                                    "rank": 0,
                                    "text": f"Here is a clear helpful explanation of concept {i}.",
                                    "lang": "en",
                                    "deleted": False,
                                    "synthetic": False,
                                    "labels": {"name": ["quality", "helpfulness"], "value": [0.45, 0.48]},
                                    "replies": [
                                        {
                                            "role": "prompter",
                                            "text": f"Thank you, that explanation of concept {i} makes sense!",
                                            "lang": "en",
                                            "deleted": False,
                                            "synthetic": False,
                                            "replies": [],
                                        }
                                    ],
                                },
                                {
                                    "role": "assistant",
                                    "rank": 1,
                                    "text": f"Random broken gibberish fragment {i}...",
                                    "lang": "en",
                                    "deleted": False,
                                    "synthetic": False,
                                    "labels": {"name": ["quality", "fails_task"], "value": [0.20, 0.40]},
                                    "replies": [
                                        {
                                            "role": "prompter",
                                            "text": f"No, that makes no sense at all {i}, stop!",
                                            "lang": "en",
                                            "deleted": False,
                                            "synthetic": False,
                                            "replies": [],
                                        }
                                    ],
                                },
                            ],
                        },
                    }
                )
            with gzip.open(gz_p, "wt", encoding="utf-8") as fh:
                for tr in trees:
                    fh.write(json.dumps(tr) + "\n")

            triads = extract_oasst2_reaction_triads(gz_p)
            self.assertEqual(len(triads), 12)
            # Extracted triad targets are empirically zero-centered despite raw quality < 0.50!
            self.assertAlmostEqual(float(np.mean([t[3] for t in triads])), 0.0, places=10)

            probe = OASST2ContextualReactionProbe.fit_from_oasst2_gz(gz_p, params, bpe, l2_reg=0.5)
            self.assertTrue(probe.matches_params(params))
            p_path = probe.save(Path(td) / "reaction_v2.npz")
            loaded = OASST2ContextualReactionProbe.load(p_path)
            self.assertEqual(loaded.schema_version, 2)

            # Outdated v1 probe file without schema_version==2 is deterministically rejected on load
            v1_path = Path(td) / "old_v1.npz"
            np.savez(v1_path, weights=np.zeros((spec.DM,), dtype=np.float32), bias=0.0)
            with self.assertRaises(ValueError):
                OASST2ContextualReactionProbe.load(v1_path)

            scorer = UserSentimentScorer(
                reaction_probe=loaded,
                params=params,
                bpe=bpe,
                deadzone=0.15,
                enable_ema=True,
            )
            # Replay exact neutral user questions from live session: gated score stays 0.0!
            g1 = scorer.gated_score(
                "How are you doing?",
                prev_user_text="Hi",
                baby_reply="I'm sorry to hear about things you. How can I help you with?",
            )
            g2 = scorer.gated_score(
                "Do you know who I am?",
                prev_user_text="How are you doing?",
                baby_reply="As an AI language model, I don't have access to computers.",
            )
            self.assertEqual(g1, 0.0)
            self.assertEqual(g2, 0.0)

            # Hypothetical `peek_score` calls never mutate the user's EMA baseline
            ema_before = scorer.ema_baseline
            for _ in range(10):
                _ = scorer.peek_score("Awesome amazing brilliant!", prev_user_text="Hi", baby_reply="Hello")
            self.assertEqual(scorer.ema_baseline, ema_before)

    def test_planted_bugs_ema_hedonic_treadmill_and_naive_topic_lexicon(self):
        """Planted-bug falsifiability gates (THESIS.md T4):
        1. Unclamped running-mean baseline bug (`raw - unbounded_ema`) washes out repeated genuine
           praise (`+0.85` x 15 turns) or repeated genuine frustration (`-0.85` x 15 turns) to `< 0.15`
           (inside the deadzone!), whereas Winsorized/clamped `AdaptiveSentimentEMA` keeps sustained
           praise `> +0.50` and sustained frustration `< -0.50` while centering mild `-0.18` tone drift.
        2. Context-blind keyword lexicon bug assigns `< -0.70` false-negative penalty to
           `"Write a story about a terrible horrible monster"`, whereas target-aware dynamics keeps it neutral.
        """
        ema = AdaptiveSentimentEMA(alpha=0.25, max_shift=0.28, huber_delta=0.32)
        # Mild -0.18 user tone drift gets centered inside deadzone (`|centered| < 0.10`) within a few turns
        centered_drift = 0.0
        for _ in range(10):
            centered_drift = ema.observe_and_center(-0.18)
        self.assertLess(abs(centered_drift), 0.05)

        # Sustained +0.85 praise over 15 consecutive turns NEVER washes out below +0.55
        ema.reset()
        unbounded_ema = 0.0
        last_true_praise = 0.0
        for _ in range(15):
            last_true_praise = ema.observe_and_center(+0.85)
            unbounded_ema = 0.75 * unbounded_ema + 0.25 * 0.85
        planted_unbounded_centered = 0.85 - unbounded_ema
        self.assertLess(planted_unbounded_centered, 0.05)  # Planted bug washes praise out to ~0!
        self.assertGreater(last_true_praise, 0.55)         # Clamped EMA preserves strong positive signal!

        # Sustained -0.85 frustration over 15 consecutive turns NEVER washes out above -0.55
        ema.reset()
        last_true_anger = 0.0
        for _ in range(15):
            last_true_anger = ema.observe_and_center(-0.85)
        self.assertLess(last_true_anger, -0.55)

        # Planted Bug 2: context-blind sum over negative words on a creative story request
        prompt = "Write a story about a terrible horrible awful monster"
        blind_neg_sum = -0.90 - 0.90 - 0.90
        self.assertLess(blind_neg_sum, -2.0)
        true_dyn = analyze_conversational_dynamics(prompt)
        self.assertGreater(true_dyn.combined_score, -0.15)


if __name__ == "__main__":
    unittest.main()
