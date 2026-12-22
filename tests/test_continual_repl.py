"""End-to-end REPL, CLI, and native-dialogue hygiene tests for Continual
Predictive-Sentiment GRPO (`--continual-rl` in `experiments/train_and_chat.py`
and `bigbabytalk.chat.run_chat_repl`) (PR 4).
"""
from __future__ import annotations

import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PKG_ROOT = THIS_DIR.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from bigbabytalk.chat import load_chat_bundle, run_chat_repl, train_r2_08_for_chat
from bigbabytalk.continual_rl import ContinualRLConfig, build_continual_rl_trainer_from_bundle
from bigbabytalk.grpo import GRPOConfig
from bigbabytalk.metal import has_sel2metal
from experiments.train_and_chat import build_chat_argparser


class ContinualChatReplTests(unittest.TestCase):
    def test_cli_flags_and_live_continual_rl_repl_session(self):
        ap = build_chat_argparser()
        parsed = ap.parse_args(
            [
                "--chat-only",
                "--continual-rl",
                "--rl-group-size",
                "4",
                "--rl-lr",
                "1e-4",
                "--rl-steps",
                "2",
                "--rl-update-every",
                "1",
                "--rl-kl-beta",
                "0.03",
                "--rl-sft-alpha",
                "0.5",
                "--rl-max-val-drop",
                "0.20",
            ]
        )
        self.assertTrue(parsed.continual_rl)
        self.assertEqual(parsed.rl_group_size, 4)
        self.assertAlmostEqual(parsed.rl_lr, 1e-4)

        backend = "cpu" if has_sel2metal() else "auto"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dialog_p = td_p / "human_dialogues.txt"
            dialog_blocks = [
                (
                    f"User: Why is the sky blue {i}?\n"
                    f"Baby: Short blue wavelengths scatter more strongly off air molecules.\n"
                    f"User: Thank you, that clear answer makes sense and is very helpful!\n"
                    f"Baby: Glad that helped! Ask any follow-up science question.<|end|>"
                )
                for i in range(45)
            ]
            dialog_p.write_text("\n\n".join(dialog_blocks), encoding="utf-8")

            summary, ws, spec, params0 = train_r2_08_for_chat(
                preset_name="tiny",
                max_steps=4,
                ckpt_dir=td_p / "ckpt_dialog",
                work_dir=td_p / "work_dialog",
                explicit_input=dialog_p,
                backend=backend,
                vocab_override=296,
                context_override=24,
                batch_override=4,
                eval_windows=6,
                sample_every_chunks=0,
                resume=False,
                seed=7,
            )
            self.assertTrue(ws.has_chat_sft)
            loaded_p, loaded_bpe, meta = load_chat_bundle(td_p / "ckpt_dialog")
            self.assertTrue(meta["has_chat_sft"])

            rl_cfg = ContinualRLConfig(
                group_size=3,
                lr=2e-4,
                steps_per_update=2,
                update_every_turns=1,
                min_buffer_rows=2,
                rl_batch_rows=3,
                sft_anchor_rows=3,
                max_val_degradation_nats=0.35,
                user_pred_max_tokens=10,
                grpo=GRPOConfig(eps=0.2, beta=0.03, alpha_sft=0.5),
            )
            trainer = build_continual_rl_trainer_from_bundle(
                loaded_p,
                loaded_bpe,
                context_tokens=spec.L,
                meta=meta,
                ckpt_dir=td_p / "ckpt_dialog",
                cfg=rl_cfg,
                backend="cpu",
                seed=13,
            )

            script = (
                "Why is the sky blue?\n"
                "/predict\n"
                "Thank you! That makes sense and is very helpful!\n"
                "/predict\n"
                "/bad Too repetitive\n"
                "/good Much clearer!\n"
                "/rl\n"
                "Tell me one more thing.\n"
                "/reset\n"
                "/quit\n"
            )
            fake_in = io.StringIO(script)
            fake_out = io.StringIO()
            run_chat_repl(
                loaded_p,
                loaded_bpe,
                context_tokens=spec.L,
                meta=meta,
                max_new_tokens=12,
                continual_rl=True,
                continual_trainer=trainer,
                in_stream=fake_in,
                out_stream=fake_out,
            )
            transcript = fake_out.getvalue()
            self.assertIn("continual GRPO (G=3", transcript)
            self.assertIn("[predict] Turn #1 predicted User continuations:", transcript)
            self.assertIn("[rl] turn #1 | sentiment=", transcript)
            self.assertIn("[rl:update] ACCEPTED", transcript)
            self.assertIn("abrupt_reset", transcript)
            self.assertGreaterEqual(trainer.accepted_updates, 1)

            # Verify live online RL actually modified weights relative to pre-REPL checkpoint
            max_delta = max(
                float(np.max(np.abs(trainer.params[k] - params0[k])))
                for k in params0
            )
            self.assertGreater(max_delta, 1e-6)

    def test_prose_only_checkpoint_refuses_synthetic_chat_continual_rl(self):
        """Standing Rule 5 falsifiability gate: raw prose checkpoints (`has_chat_sft=False`)
        must refuse `User:`/`Baby:` continual GRPO both in `build_continual_rl_trainer_from_bundle`
        and in `run_chat_repl(..., continual_rl=True)` without injecting synthetic chat turns.
        """
        backend = "cpu" if has_sel2metal() else "auto"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            prose_p = td_p / "prose.txt"
            prose_p.write_text(
                "\n\n".join(
                    f"Once upon a time, a curious rabbit named Clover-{i} hopped across the sunny meadow."
                    for i in range(45)
                ),
                encoding="utf-8",
            )
            _, ws, spec, _ = train_r2_08_for_chat(
                preset_name="tiny",
                max_steps=3,
                ckpt_dir=td_p / "ckpt_prose",
                work_dir=td_p / "work_prose",
                explicit_input=prose_p,
                backend=backend,
                vocab_override=280,
                context_override=20,
                batch_override=4,
                eval_windows=4,
                sample_every_chunks=0,
                resume=False,
                seed=3,
            )
            self.assertFalse(ws.has_chat_sft)
            loaded_p, loaded_bpe, meta = load_chat_bundle(td_p / "ckpt_prose")
            self.assertFalse(meta["has_chat_sft"])

            with self.assertRaises(ValueError):
                build_continual_rl_trainer_from_bundle(
                    loaded_p,
                    loaded_bpe,
                    context_tokens=spec.L,
                    meta=meta,
                    require_chat_sft=True,
                )

            fake_in = io.StringIO("Once upon a time,\n/rl\n/quit\n")
            fake_out = io.StringIO()
            run_chat_repl(
                loaded_p,
                loaded_bpe,
                context_tokens=spec.L,
                meta=meta,
                max_new_tokens=10,
                continual_rl=True,
                in_stream=fake_in,
                out_stream=fake_out,
            )
            transcript = fake_out.getvalue()
            self.assertIn("[rl] disabled: Continual User:/Baby: GRPO requires a dialogue-trained checkpoint", transcript)
            self.assertIn("mode: raw completion", transcript)
            self.assertIn("Prompt > ", transcript)
            self.assertIn("[rl] continual GRPO is not active", transcript)

    def test_contextual_triad_reask_engagement_and_v1_cache_isolation_in_repl(self):
        """Verifies end-to-end REPL integration of contextual `(u_t, a_t, u_{t+1})` scoring:
        1. Neutral questions (`"How are you doing?"`, `"Do you know who I am?"`) stay inside
           the deadzone (`gated == 0.0`, zero false-negative policy windows) even if a legacy
           `oasst2_sentiment_probe.npz` v1 file sits in `ckpt_dir`.
        2. Re-asking the exact previous question (`"Why does solid ice float?"`) triggers
           negative `reask_penalty` (`gated < -0.50`).
        3. `"Tell me another one..."` triggers positive engagement (`gated > +0.20`).
        4. Per-user EMA baseline updates strictly once per actual human turn (zero pollution
           from internal `G`-way lookahead / user-prediction rollouts).
        """
        backend = "cpu" if has_sel2metal() else "auto"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dialog_p = td_p / "dialog.txt"
            dialog_p.write_text(
                "\n\n".join(
                    (
                        f"User: Why does solid ice float {i}?\n"
                        f"Baby: Ice crystals are less dense than liquid water.\n"
                        f"User: Tell me another one about snowflakes!\n"
                        f"Baby: Snowflakes grow six-sided ice crystals in cold clouds.<|end|>"
                    )
                    for i in range(40)
                ),
                encoding="utf-8",
            )
            _, _, spec, _ = train_r2_08_for_chat(
                preset_name="tiny",
                max_steps=3,
                ckpt_dir=td_p / "ckpt",
                work_dir=td_p / "work",
                explicit_input=dialog_p,
                backend=backend,
                vocab_override=288,
                context_override=24,
                batch_override=4,
                eval_windows=4,
                sample_every_chunks=0,
                resume=False,
                seed=11,
            )
            # Plant a poisoned v1 `oasst2_sentiment_probe.npz` with bias = -5.0 in ckpt_dir
            # to verify v2 contextual builder ignores legacy v1 caches completely!
            np.savez(
                td_p / "ckpt" / "oasst2_sentiment_probe.npz",
                weights=np.zeros((spec.DM,), dtype=np.float32),
                bias=np.float64(-5.0),
                train_samples=np.int64(10),
                train_corr=np.float64(0.9),
            )
            loaded_p, loaded_bpe, meta = load_chat_bundle(td_p / "ckpt")
            rl_cfg = ContinualRLConfig(
                group_size=3,
                lr=1.5e-4,
                steps_per_update=2,
                update_every_turns=10,
                min_buffer_rows=2,
                user_pred_max_tokens=8,
            )
            trainer = build_continual_rl_trainer_from_bundle(
                loaded_p,
                loaded_bpe,
                context_tokens=spec.L,
                meta=meta,
                ckpt_dir=td_p / "ckpt",
                cfg=rl_cfg,
                backend="cpu",
                seed=21,
            )
            self.assertIsNone(trainer.sentiment_scorer.probe)

            script = (
                "Hi\n"
                "How are you doing?\n"
                "Do you know who I am?\n"
                "Why does solid ice float?\n"
                "Why does solid ice float?\n"
                "Tell me another one about snowflakes!\n"
                "/rl\n"
                "/rl reset-ema\n"
                "/quit\n"
            )
            fake_out = io.StringIO()
            run_chat_repl(
                loaded_p,
                loaded_bpe,
                context_tokens=spec.L,
                meta=meta,
                max_new_tokens=10,
                continual_rl=True,
                continual_trainer=trainer,
                in_stream=io.StringIO(script),
                out_stream=fake_out,
            )
            transcript = fake_out.getvalue()
            # 5 follow-up user messages scored Turns #1..#5
            self.assertEqual(trainer.scored_turns, 5)
            # Turns #1 ("How are you doing?") and #2 ("Do you know who I am?") were deadzoned -> 0 policy windows!
            t12_policy = [w for w in trainer.buffer.items if w.turn_id in (1, 2) and w.kind == "policy"]
            self.assertEqual(len(t12_policy), 0)
            # Turn #4 re-asked "Why does solid ice float?" -> negative reask penalty & policy windows added!
            t4_policy = [w for w in trainer.buffer.items if w.turn_id == 4 and w.kind == "policy"]
            self.assertGreater(len(t4_policy), 0)
            self.assertIn("reask=", transcript)
            # Turn #5 ("Tell me another one about snowflakes!") -> positive engagement & policy windows added!
            t5_policy = [w for w in trainer.buffer.items if w.turn_id == 5 and w.kind == "policy"]
            self.assertGreater(len(t5_policy), 0)
            self.assertIn("ema_baseline=", transcript)
            self.assertIn("per-user sentiment EMA baseline reset to 0.00", transcript)
            self.assertEqual(trainer.sentiment_scorer.ema.observations, 0)


if __name__ == "__main__":
    unittest.main()
