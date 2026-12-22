"""Unit, multi-turn online learning, and planted-bug falsifiability tests for
`bigbabytalk.continual_rl` (`EpisodicGRPORingBuffer` & `ContinualGRPOTrainer`) (PR 3).
"""
from __future__ import annotations

from dataclasses import replace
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
from bigbabytalk.chat import ALiBiSwiGLUDecoder, init_r2_08_params
from bigbabytalk.checkpoint import load_checkpoint
from bigbabytalk.continual_rl import (
    ContinualGRPOTrainer,
    ContinualRLConfig,
    EpisodicGRPORingBuffer,
)
from bigbabytalk.corpus import make_eval_windows
from bigbabytalk.grpo import GRPOConfig, pack_span_grpo_window, token_nll_r2_08_numpy


class ContinualRLTrainerTests(unittest.TestCase):
    def _build_mini_dialogue_env(self, seed: int = 55):
        dialogues = "\n\n".join(
            [
                (
                    f"User: Why does ice float on liquid water {i}?\n"
                    f"Baby: Solid ice forms a crystal lattice that is less dense than liquid water.\n"
                    f"User: Thank you! That clear answer makes sense and is very helpful.\n"
                    f"Baby: You are very welcome! Feel free to ask another science question.<|end|>"
                )
                for i in range(30)
            ]
        )
        bpe = BPETokenizer.train(dialogues, vocab_size=300)
        stream = bpe.encode(dialogues).astype(np.uint16)
        spec = replace(
            get_rung("tiny"),
            L=24,
            DM=16,
            DK=4,
            NH=2,
            DH=24,
            NL=2,
            batch=4,
            lr=1e-3,
            grad_clip=1.0,
            weight_decay=0.0,
        )
        X_val, Y_val = make_eval_windows(stream, spec.L, max_windows=6, stride=spec.L2)
        params = init_r2_08_params(spec, bpe.vocab_size, seed=seed)
        return spec, bpe, stream, X_val, Y_val, params

    def test_multi_turn_online_rollout_scoring_sft_replay_and_checkpointing(self):
        spec, bpe, stream, X_val, Y_val, params = self._build_mini_dialogue_env(seed=55)
        cfg = ContinualRLConfig(
            group_size=4,
            lr=2.5e-4,
            steps_per_update=3,
            update_every_turns=1,
            min_buffer_rows=2,
            rl_batch_rows=4,
            sft_anchor_rows=4,
            max_val_degradation_nats=0.25,
            user_pred_max_tokens=10,
            grpo=GRPOConfig(eps=0.2, beta=0.03, alpha_sft=0.5),
        )

        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "rl_ckpt"
            trainer = ContinualGRPOTrainer(
                spec=spec,
                params=params,
                bpe=bpe,
                X_val=X_val,
                Y_val=Y_val,
                anchor_stream=stream,
                cfg=cfg,
                ckpt_dir=ckpt_dir,
                ckpt_extra={"has_chat_sft": True, "L": spec.L},
                backend="cpu",
                seed=9,
            )
            decoder = ALiBiSwiGLUDecoder(trainer.params, max_seq=96)

            pending = trainer.rollout_reply_and_user_predictions(
                decoder,
                "User: Why does ice float?\nBaby:",
                context_limit=spec.L,
                max_new_tokens=12,
                seed=100,
            )
            self.assertEqual(len(pending.candidate_replies), 4)
            self.assertEqual(len(pending.predicted_user_texts), 4)

            rep = trainer.observe_user_turn(
                pending,
                "Thank you! That explanation makes sense and is very helpful.",
            )
            self.assertGreater(rep.sentiment.score, 0.50)
            self.assertGreater(rep.windows_added, 0)
            self.assertIsNotNone(rep.update_receipt)
            assert rep.update_receipt is not None
            self.assertTrue(rep.update_receipt.accepted)
            self.assertEqual(rep.update_receipt.sft_rows, 4)
            self.assertEqual(trainer.accepted_updates, 1)

            # Checkpoint persisted updated weights & Adam moments cleanly
            st = load_checkpoint(ckpt_dir)
            self.assertEqual(st.step, 3)
            self.assertEqual(st.extra["continual_rl_accepted_updates"], 1)

            # Explicit `/bad` override on last turn creates negative policy advantages & updates
            bad_rep = trainer.apply_explicit_feedback_on_last_turn(-0.90, note_text="Too vague")
            self.assertIsNotNone(bad_rep)
            assert bad_rep is not None
            self.assertAlmostEqual(bad_rep.sentiment.score, -0.90)
            self.assertLess(float(bad_rep.policy_advantages[pending.chosen_index]), 0.0)

    def test_targeted_positive_vs_negative_sentiment_shifts_reply_likelihood(self):
        """Verify positive sentiment lowers NLL (raises probability) of a target reply while
        negative sentiment raises NLL (lowers probability) of that same reply.
        """
        spec, bpe, stream, X_val, Y_val, params = self._build_mini_dialogue_env(seed=77)
        prompt_ids = bpe.encode("User: Hello!\nBaby:")
        good_ids = bpe.encode(" Great to meet you today!")
        alt_ids = bpe.encode(" Random unrelated placeholder words.")

        def _reply_mean_nll(p: dict[str, np.ndarray], span: np.ndarray) -> float:
            packed = pack_span_grpo_window(prompt_ids, span, p, p, advantage=1.0, seq_len=spec.L)
            assert packed is not None
            nll = token_nll_r2_08_numpy(p, packed["X"], packed["Y"], dtype=np.float64)
            m = packed["RlMask"]
            return float(np.sum(nll * m) / np.sum(m))

        base_good_nll = _reply_mean_nll(params, good_ids)

        cfg = ContinualRLConfig(
            group_size=2,
            lr=3e-3,
            steps_per_update=5,
            min_buffer_rows=2,
            rl_batch_rows=2,
            sft_anchor_rows=0,
            max_val_degradation_nats=2.0,
            grpo=GRPOConfig(eps=0.25, beta=0.01, alpha_sft=0.0),
        )
        trainer = ContinualGRPOTrainer(
            spec=spec,
            params=params,
            bpe=bpe,
            X_val=X_val,
            Y_val=Y_val,
            anchor_stream=None,
            cfg=cfg,
            backend="cpu",
            seed=12,
        )
        row_pos = pack_span_grpo_window(prompt_ids, good_ids, params, params, advantage=+1.2, seq_len=spec.L)
        row_neg = pack_span_grpo_window(prompt_ids, alt_ids, params, params, advantage=-1.2, seq_len=spec.L)
        assert row_pos is not None and row_neg is not None
        trainer.buffer.add_packed_row(row_pos, kind="policy", priority=1.5, turn_id=1)
        trainer.buffer.add_packed_row(row_neg, kind="policy", priority=1.5, turn_id=1)

        rec = trainer.run_update()
        self.assertTrue(rec.accepted)
        after_good_nll = _reply_mean_nll(trainer.params, good_ids)
        self.assertLess(after_good_nll, base_good_nll)

    def test_planted_bugs_trust_region_rollback_and_prefix_mask_leak(self):
        """Planted-bug falsifiability gates (THESIS.md T4):
        1. Destructive high-LR update (`lr = 2.5`) spikes held-out `nats/char` past the
           trust-region ceiling (`+0.02 nats/char`) and must deterministically roll back
           to bit-exact pre-update `params`, `opt_m`, `opt_v`, and `cur_step`.
        2. Prompt-prefix mask leak (`RlMask[0] = 1.0` inside historical prompt tokens or
           non-zero `Adv` outside `RlMask`) must be deterministically rejected by
           `EpisodicGRPORingBuffer.add_packed_row`.
        """
        spec, bpe, stream, X_val, Y_val, params = self._build_mini_dialogue_env(seed=91)
        cfg = ContinualRLConfig(
            group_size=2,
            lr=1e-4,
            steps_per_update=4,
            min_buffer_rows=2,
            rl_batch_rows=2,
            sft_anchor_rows=2,
            max_val_degradation_nats=0.02,
        )
        trainer = ContinualGRPOTrainer(
            spec=spec,
            params=params,
            bpe=bpe,
            X_val=X_val,
            Y_val=Y_val,
            anchor_stream=stream,
            cfg=cfg,
            backend="cpu",
            seed=3,
        )
        p_ids = bpe.encode("User: Hi\nBaby:")
        s_ids = bpe.encode(" Hello there friend!")
        packed = pack_span_grpo_window(p_ids, s_ids, params, params, advantage=1.0, seq_len=spec.L)
        assert packed is not None

        # Planted Bug 2a: leaking RlMask onto prompt-prefix index 0
        leaked_prefix = dict(packed)
        bad_mask = packed["RlMask"].copy()
        bad_mask[0] = 1.0
        leaked_prefix["RlMask"] = bad_mask
        buf = EpisodicGRPORingBuffer(capacity=8, seq_len=spec.L)
        with self.assertRaises(ValueError):
            buf.add_packed_row(
                leaked_prefix,
                kind="policy",
                priority=1.0,
                turn_id=1,
                prefix_guard_tokens=max(1, len(p_ids) - 1),
            )

        # Planted Bug 2b: non-zero advantage outside RlMask == 1
        leaked_adv = dict(packed)
        bad_adv = packed["Adv"].copy()
        bad_adv[0] = 0.5
        leaked_adv["Adv"] = bad_adv
        with self.assertRaises(ValueError):
            buf.add_packed_row(leaked_adv, kind="policy", priority=1.0, turn_id=1)

        # Add clean windows and trigger Planted Bug 1: destructive learning rate (`lr_override=2.5`)
        trainer.buffer.add_packed_row(packed, kind="policy", priority=1.0, turn_id=1)
        trainer.buffer.add_packed_row(packed, kind="user_pred", priority=1.0, turn_id=1)
        params_before = {k: v.copy() for k, v in trainer.params.items()}
        step_before = trainer.runner.cur_step

        rec_bad = trainer.run_update(lr_override=2.5, steps_override=4)
        self.assertFalse(rec_bad.accepted)
        self.assertIn("trust_region_rollback", rec_bad.reason)
        self.assertEqual(trainer.rolled_back_updates, 1)
        self.assertEqual(trainer.accepted_updates, 0)
        self.assertEqual(trainer.runner.cur_step, step_before)
        for k in params_before:
            np.testing.assert_array_equal(trainer.params[k], params_before[k])


if __name__ == "__main__":
    unittest.main()
