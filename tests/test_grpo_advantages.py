"""Unit and planted-bug falsifiability tests for license-clean user sentiment
scoring (`bigbabytalk.sentiment`) and Dual-Group Predictive-Sentiment GRPO
advantages (`bigbabytalk.grpo`) (PR 2).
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
from bigbabytalk.grpo import (
    _group_zscore,
    char_weighted_bpe_f1,
    compute_policy_action_advantages,
    compute_user_prediction_advantages,
    pack_span_grpo_window,
    score_counterfactual_user_loglik_numpy,
)
from bigbabytalk.sentiment import (
    OASST2SentimentProbe,
    UserSentimentScorer,
    apply_sentiment_deadzone,
    extract_oasst2_labeled_utterances,
    parse_oasst2_node_valence,
    score_conversational_sentiment_lexicon,
)


class SentimentAndAdvantageTests(unittest.TestCase):
    def test_conversational_lexicon_negation_and_overrides(self):
        pos_s, pos_c = score_conversational_sentiment_lexicon("Thank you! That explanation makes sense and is very helpful.")
        neg_s, neg_c = score_conversational_sentiment_lexicon("No, that makes no sense at all, stop repeating gibberish.")
        negated_pos, _ = score_conversational_sentiment_lexicon("That is not helpful and doesn't make sense.")
        neutral_s, _ = score_conversational_sentiment_lexicon("okay")

        self.assertGreater(pos_s, 0.55)
        self.assertGreater(pos_c, 0.50)
        self.assertLess(neg_s, -0.55)
        self.assertGreater(neg_c, 0.50)
        self.assertLess(negated_pos, -0.35)
        self.assertLess(abs(neutral_s), 0.15)
        self.assertEqual(apply_sentiment_deadzone(neutral_s, deadzone=0.15), 0.0)

        scorer = UserSentimentScorer(deadzone=0.15)
        self.assertEqual(scorer.gated_score("okay"), 0.0)
        self.assertAlmostEqual(scorer.score("ignored", explicit_override=0.9).score, 0.9)
        self.assertAlmostEqual(scorer.score("ignored", abrupt_reset=True).score, -0.80)

    def test_oasst2_human_label_probe_fit_roundtrip_and_hybrid_scorer(self):
        # Verify both parallel-array OASST2 schema and dict schema
        v_pos = parse_oasst2_node_valence(
            {"name": ["quality", "helpfulness", "toxicity"], "value": [0.95, 0.90, 0.01]}
        )
        v_neg = parse_oasst2_node_valence(
            {"quality": {"value": 0.15}, "fails_task": {"value": 0.85}, "toxicity": {"value": 0.40}}
        )
        assert v_pos is not None and v_neg is not None
        self.assertGreater(v_pos, 0.65)
        self.assertLess(v_neg, -0.75)

        spec = replace(get_rung("tiny"), L=16, DM=16, DK=4, NH=2, DH=24, NL=2)
        bpe = BPETokenizer.train(
            "Thank you great helpful answer! Terrible wrong nonsense gibberish stop! " * 20,
            vocab_size=280,
        )
        params = init_r2_08_params(spec, bpe.vocab_size, seed=19)

        with tempfile.TemporaryDirectory() as td:
            gz_p = Path(td) / "mini_oasst2.trees.jsonl.gz"
            trees = [
                {
                    "message_tree_id": f"t_{i}",
                    "prompt": {
                        "text": f"Great helpful clear answer number {i}, thank you!",
                        "lang": "en",
                        "deleted": False,
                        "synthetic": False,
                        "labels": {"name": ["quality", "helpfulness"], "value": [0.95, 0.92]},
                        "replies": [
                            {
                                "text": f"Terrible broken gibberish wrong answer {i}, stop!",
                                "lang": "en",
                                "deleted": False,
                                "synthetic": False,
                                "labels": {"name": ["quality", "fails_task"], "value": [0.10, 0.90]},
                                "replies": [],
                            }
                        ],
                    },
                }
                for i in range(6)
            ]
            with gzip.open(gz_p, "wt", encoding="utf-8") as fh:
                for tr in trees:
                    fh.write(json.dumps(tr) + "\n")

            pairs = extract_oasst2_labeled_utterances(gz_p)
            self.assertEqual(len(pairs), 12)
            probe = OASST2SentimentProbe.fit_from_oasst2_gz(gz_p, params, bpe, l2_reg=0.1)
            self.assertEqual(probe.train_samples, 12)
            self.assertGreater(probe.train_corr, 0.50)

            p_save = probe.save(Path(td) / "probe.npz")
            loaded = OASST2SentimentProbe.load(p_save)
            np.testing.assert_allclose(probe.weights, loaded.weights, atol=1e-7)

            hybrid = UserSentimentScorer(probe=loaded, params=params, bpe=bpe, probe_weight=0.4)
            s_hi = hybrid.score("Great helpful clear answer, thank you!")
            s_lo = hybrid.score("Terrible broken gibberish wrong answer, stop!")
            self.assertEqual(s_hi.source, "hybrid_oasst2_lexicon")
            self.assertGreater(s_hi.score, 0.50)
            self.assertLess(s_lo.score, -0.50)

    def test_dual_group_advantages_and_span_mask_packing(self):
        clen = np.array([1, 2, 4, 3, 5, 2, 3, 4], dtype=np.float64)
        actual_u = [2, 4, 7]
        self.assertAlmostEqual(char_weighted_bpe_f1(actual_u, actual_u, clen), 1.0, places=12)
        self.assertEqual(char_weighted_bpe_f1([1, 3], actual_u, clen), 0.0)
        # Reordered tokens score strictly below exact order due to LCS term
        self.assertLess(char_weighted_bpe_f1([7, 4, 2], actual_u, clen), 1.0)
        self.assertGreater(char_weighted_bpe_f1([7, 4, 2], actual_u, clen), 0.65)

        pred_group = [
            [2, 4, 7],       # exact token & order match
            [2, 4, 5],       # partial match
            [1, 3, 6],       # zero overlap
            [7, 2],          # reordered partial
        ]
        # Group A remains positively aligned with accuracy even when user sentiment is negative (-0.85)
        adv_pred_neg, rew_neg = compute_user_prediction_advantages(
            pred_group, [-0.80, -0.20, +0.70, -0.50], actual_u, actual_sentiment=-0.85, clen=clen
        )
        self.assertAlmostEqual(float(np.sum(adv_pred_neg)), 0.0, places=12)
        self.assertEqual(int(np.argmax(adv_pred_neg)), 0)
        self.assertEqual(int(np.argmin(adv_pred_neg)), 2)
        self.assertGreater(float(rew_neg[0]), float(rew_neg[2]))

        # Span packer sets RlMask == 1 strictly on target span tokens and 0 on prompt prefix & padding
        spec = replace(get_rung("tiny"), L=10, DM=16, DK=4, NH=2, DH=24, NL=2)
        p_old = init_r2_08_params(spec, 16, seed=1)
        p_ref = init_r2_08_params(spec, 16, seed=2)
        row = pack_span_grpo_window([1, 2, 3, 4], [5, 6, 7], p_old, p_ref, advantage=0.75, seq_len=10)
        assert row is not None
        # Prefix length 4 -> transitions 0,1,2 predict prefix[1..3]; transitions 3,4,5 predict span [5,6,7]
        np.testing.assert_array_equal(row["RlMask"], np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=np.float64))
        np.testing.assert_array_equal(row["Y"][3:6], np.array([5, 6, 7], dtype=np.int32))
        self.assertTrue(np.all(row["Adv"][row["RlMask"] == 0] == 0.0))
        np.testing.assert_allclose(row["Adv"][3:6], 0.75)

    def test_planted_bugs_neutral_noise_amplification_and_provocation_wireheading(self):
        """Planted-bug falsifiability gates (THESIS.md T4):
        1. Inside-zscore sentiment bug `zscore(s * ell)` amplifies near-zero neutral sentiment (`s = 0.01`)
           into full unit-variance policy gradients (`std ~ 1.0`), whereas `compute_policy_action_advantages`
           outputs exact `0.0` inside the deadzone and scales monotonically with `|s|`.
        2. Unsigned policy reward bug ("provocation wireheading", ignoring `sign(s)`) assigns positive
           advantage to a broken reply `g* = 0` that predictably triggered user frustration (`s = -0.85`),
           whereas `compute_policy_action_advantages` flips sign (`A[0] < 0 < max_{g != 0} A[g]`).
        """
        ell = np.array([-0.92, -1.35, -1.55, -1.80], dtype=np.float64)

        # True policy advantage on neutral turn (`s = 0.02`, inside deadzone `0.15`) is identically 0
        true_neutral = compute_policy_action_advantages(ell, chosen_index=0, actual_sentiment=0.02, deadzone=0.15)
        np.testing.assert_array_equal(true_neutral, np.zeros(4))

        # Planted Bug 1: multiplying by `s = 0.02` INSIDE z-score cancels `|s|` and blows up variance to ~1!
        planted_inside_zscore = _group_zscore(0.02 * ell)
        self.assertGreater(float(np.linalg.norm(planted_inside_zscore)), 1.5)

        # True policy advantage on frustrated turn (`s = -0.85`, bad displayed reply `g* = 0` had highest `ell[0]`)
        true_frustrated = compute_policy_action_advantages(ell, chosen_index=0, actual_sentiment=-0.85, deadzone=0.15)
        self.assertAlmostEqual(float(np.sum(true_frustrated)), 0.0, places=12)
        self.assertLess(float(true_frustrated[0]), -0.50)
        self.assertGreater(float(true_frustrated[3]), 0.30)

        # Positive turn (`s = +0.85`) cleanly inverts sign
        true_happy = compute_policy_action_advantages(ell, chosen_index=0, actual_sentiment=+0.85, deadzone=0.15)
        np.testing.assert_allclose(true_frustrated, -true_happy, atol=1e-12)

        # Planted Bug 2: unsigned "predictability-only" policy reward rewards the broken reply `g* = 0` on angry user!
        planted_unsigned_wirehead = _group_zscore(ell)
        self.assertGreater(float(planted_unsigned_wirehead[0]), 1.0)

        # Also verify end-to-end batched `score_counterfactual_user_loglik_numpy` shape & ordering
        spec = replace(get_rung("tiny"), L=16, DM=16, DK=4, NH=2, DH=24, NL=2)
        params = init_r2_08_params(spec, 32, seed=41)
        clen = np.ones((32,), dtype=np.float64)
        lls = score_counterfactual_user_loglik_numpy(
            params,
            prompt_ids=[1, 2, 3],
            candidate_reply_ids_group=[[4, 5], [8, 9, 10], [12, 13]],
            user_turn_bridge_ids=[14, 15],
            actual_user_ids=[16, 17, 18],
            clen=clen,
            context_limit=spec.L,
        )
        self.assertEqual(lls.shape, (3,))
        self.assertTrue(np.all(lls <= 0.0))
        self.assertTrue(np.all(np.isfinite(lls)))


if __name__ == "__main__":
    unittest.main()
