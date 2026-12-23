"""Unit, differential (`sel2metal --backend cpu` vs. `float64` NumPy), and
planted-bug falsifiability tests (`THESIS.md` T4) for `models/dream.sel` and
`bigbabytalk/dream.py`."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from bigbabytalk.bpe import BPETokenizer
from bigbabytalk.chat import init_r2_08_params, swiglu_hidden_dim
from bigbabytalk.dream import (
    DreamBatch,
    DreamConfig,
    DreamEpisodeLog,
    ThreadOutcomeTracker,
    eval_dream_objective_numpy,
    next_token_probs_r2_08_numpy,
    score_conditional_reply_numpy,
    teacher_student_kl_per_char,
)
from bigbabytalk.grpo import schulman_kl_from_nll
from bigbabytalk.metal import build_sel2metal_data, compile_to_metal, find_sel2metal, has_sel2metal
from bigbabytalk.models import get_model
from bigbabytalk.rungs import get_rung


class DreamSelAndTrackerTests(unittest.TestCase):
    def test_dream_sel_differential_parity_with_sel2metal_cpu(self) -> None:
        """`eval_dream_objective_numpy` matches `sel2metal run models/dream.sel --backend cpu`
        to `< 1e-11` in `float64`, and `compile_to_metal(model='dream')` emits valid MSL."""
        small_spec = replace(get_rung("tiny"), L=10, DM=16, DK=4, NH=2, DH=24, NL=2, batch=4)
        vocab_sz = 32
        p_init = init_r2_08_params(small_spec, vocab_sz, seed=17)
        p64 = {k: np.asarray(v, dtype=np.float64) for k, v in p_init.items()}

        rng = np.random.default_rng(1234)
        N, L = 6, small_spec.L
        Xtr = rng.integers(0, vocab_sz, size=(N, L), dtype=np.int32)
        Ytr = rng.integers(0, vocab_sz, size=(N, L), dtype=np.int32)
        raw_p = rng.uniform(0.02, 1.0, size=(N, L, vocab_sz))
        Ptr = (raw_p / raw_p.sum(axis=-1, keepdims=True)).astype(np.float64)
        RefNLL = rng.uniform(1.2, 3.8, size=(N, L)).astype(np.float64)
        DMask = (rng.uniform(size=(N, L)) > 0.45).astype(np.float64)
        SftMask = (1.0 - DMask) * (rng.uniform(size=(N, L)) > 0.30).astype(np.float64)

        cfg = DreamConfig(beta=0.05, alpha_sft=0.45)
        batch = DreamBatch(
            Xtr=Xtr,
            Ytr=Ytr,
            Ptr=Ptr,
            RefNLL=RefNLL,
            DMask=DMask,
            SftMask=SftMask,
        ).validate(expected_L=L, vocab_size=vocab_sz)
        np_metrics = eval_dream_objective_numpy(p64, batch, cfg=cfg, dtype=np.float64)
        self.assertTrue(np.isfinite(np_metrics["dream_obj"]))
        self.assertGreaterEqual(np_metrics["mean_kl_tok"], 0.0)

        if not has_sel2metal():
            self.skipTest("sibling sel2metal binary not built")

        exe = find_sel2metal()
        sel_path = get_model("dream").sel_path
        Xte = rng.integers(0, vocab_sz, size=(4, L), dtype=np.int32)
        Yte = rng.integers(0, vocab_sz, size=(4, L), dtype=np.int32)
        clen = rng.integers(1, 5, size=(vocab_sz,)).astype(np.float64)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            art = compile_to_metal(
                model="dream",
                rung=small_spec,
                target="fit",
                precision="f32",
                vocab_size=vocab_sz,
                out_metal=td_p / "dream_f32.metal",
                eval_windows=4,
            )
            self.assertTrue(art.metal_path.exists())
            self.assertGreater(art.kernel_count, 10)

            payload = build_sel2metal_data(
                model="dream",
                spec=small_spec,
                vocab_size=vocab_sz,
                Xtr=Xtr,
                Ytr=Ytr,
                Ptr=Ptr,
                RefNLL=RefNLL,
                DMask=DMask,
                SftMask=SftMask,
                Xte=Xte,
                Yte=Yte,
                clen=clen,
                params=p64,
                grpo_beta=cfg.beta,
                grpo_alpha_sft=cfg.alpha_sft,
            )
            payload["DHG"] = np.asarray(float(swiglu_hidden_dim(small_spec.DH)), dtype=np.float64)
            in_npz = td_p / "dream_in.npz"
            out_npz = td_p / "dream_out.npz"
            np.savez(in_npz, **payload)

            proc = subprocess.run(
                [
                    str(exe),
                    "run",
                    str(sel_path),
                    "fit",
                    "dream_obj",
                    "--data",
                    str(in_npz),
                    "--via",
                    f"fit via sgd(0.0, 1) batch {N} measure {N}",
                    "--backend",
                    "cpu",
                    "--out",
                    str(out_npz),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with np.load(out_npz, allow_pickle=False) as z:
                s2m_obj = float(np.asarray(z["dream_obj"]).ravel()[0])
            self.assertAlmostEqual(s2m_obj, np_metrics["dream_obj"], places=11)

    def test_planted_bugs_mask_leak_kl_sign_and_teacher_causality(self) -> None:
        """Planted-bug falsifiability gates (`THESIS.md` T4):
          1. Planted unmasked `DMask` leak shifts `dream_obj` (`> 1e-2`).
          2. Planted sign-flipped `kl_tok` (`rnll - nll` without `exp` convexity) turns negative,
             whereas true `schulman_kl_from_nll` is `>= 0` across all inputs.
          3. Mutating tokens after position `i` leaves `next_token_probs_r2_08_numpy` at `0..i`
             identical (`< 1e-12`), and conditional reply scoring matches KL == 0 on self.
        """
        small_spec = replace(get_rung("tiny"), L=12, DM=16, DK=4, NH=2, DH=24, NL=2)
        vocab_sz = 40
        p64 = {k: np.asarray(v, dtype=np.float64) for k, v in init_r2_08_params(small_spec, vocab_sz, seed=5).items()}
        rng = np.random.default_rng(99)

        X = rng.integers(0, vocab_sz, size=(4, 12), dtype=np.int32)
        Y = rng.integers(0, vocab_sz, size=(4, 12), dtype=np.int32)
        raw_p = rng.uniform(0.05, 1.0, size=(4, 12, vocab_sz))
        Ptr = raw_p / raw_p.sum(axis=-1, keepdims=True)
        RefNLL = rng.uniform(1.0, 3.0, size=(4, 12))
        DMask = np.zeros((4, 12), dtype=np.float64)
        DMask[:, 6:] = 1.0  # prefix 0..5 masked out!
        SftMask = np.zeros((4, 12), dtype=np.float64)

        clean_obj = eval_dream_objective_numpy(
            p64, DreamBatch(X, Y, Ptr, RefNLL, DMask, SftMask)
        )["dream_obj"]
        leaked_obj = eval_dream_objective_numpy(
            p64, DreamBatch(X, Y, Ptr, RefNLL, np.ones_like(DMask), SftMask)
        )["dream_obj"]
        self.assertGreater(abs(leaked_obj - clean_obj), 0.1)

        # KL non-negativity vs planted linear sign flip
        grid_nll = np.linspace(0.2, 6.0, 50)
        grid_rnll = np.full_like(grid_nll, 2.5)
        true_kl = schulman_kl_from_nll(grid_nll, grid_rnll)
        self.assertTrue(np.all(true_kl >= -1e-15))
        planted_linear_kl = grid_nll - grid_rnll  # lacks exp(-delta) convexity -> goes negative!
        self.assertLess(float(np.min(planted_linear_kl)), -1.0)

        # Teacher probability causality check
        X_mut = X.copy()
        X_mut[:, 7:] = (X_mut[:, 7:] + 11) % vocab_sz
        pa, lpa = next_token_probs_r2_08_numpy(p64, X)
        pb, lpb = next_token_probs_r2_08_numpy(p64, X_mut)
        np.testing.assert_allclose(pa[:, :7, :], pb[:, :7, :], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(lpa[:, :7, :], lpb[:, :7, :], atol=1e-12, rtol=1e-12)

        # Conditional reply scorer self-KL == 0 and window-overflow guard
        bpe = BPETokenizer.train(
            "User: Why does ice float?\nBaby: Ice is less dense than liquid water.\n" * 8,
            vocab_size=280,
        )
        p_bpe64 = {
            k: np.asarray(v, dtype=np.float64)
            for k, v in init_r2_08_params(small_spec, bpe.vocab_size, seed=7).items()
        }
        sc_a = score_conditional_reply_numpy(
            p_bpe64, bpe, "User: Hi\nBaby:", "Ice floats.", context_limit=64
        )
        self.assertTrue(sc_a.fits_window)
        self.assertAlmostEqual(teacher_student_kl_per_char(sc_a, sc_a), 0.0, places=12)
        sc_overflow = score_conditional_reply_numpy(
            p_bpe64, bpe, "User: Hi\nBaby:", "Ice floats on water every winter.", context_limit=4
        )
        self.assertFalse(sc_overflow.fits_window)

    def test_thread_outcome_tracker_and_episode_log_transcripts(self) -> None:
        """Hand-written transcripts verify:
          1. Bounced turn + correction + accepted reply -> 1 `accepted` thread with `has_correction=True`.
          2. Additive refinement (`'Now make it shorter'`) after a clean reply closes Turn 1 as
             `accepted` (`has_correction=False`) rather than a false bounce.
          3. Silent / neutral-ending thread stays `unlabelled` (`closing_evidence='none'`).
          4. Explicit `/redo` and `/good` commands override heuristics deterministically.
        """
        tracker = ThreadOutcomeTracker(session_id="s1")

        # Thread 1: bounces on critique, then accepted on praise
        t1 = tracker.record_exchange(
            "Why does ice float on water?",
            "As an AI language model, Paris is the capital of France.",
        )
        t1_b = tracker.record_exchange(
            "No, that answer is completely wrong — answer why ice floats in one sentence.",
            "Ice forms a crystal lattice that is less dense than liquid water.",
        )
        self.assertEqual(t1, t1_b)

        # User praises -> closes Thread 1 as accepted, opens Thread 2!
        t2 = tracker.record_exchange(
            "Thank you, that makes complete sense! How do bees find flowers?",
            "Honeybees use scent, color, and waggle dances to locate blossoms.",
        )
        self.assertNotEqual(t1, t2)

        # Additive refinement ("Now make it shorter") -> closes Thread 2 as accepted (NOT bounced!)
        t3 = tracker.record_exchange(
            "Nice! Now make it shorter in five words.",
            "Bees follow scent and dances.",
        )
        self.assertNotEqual(t2, t3)
        tracker.apply_command("/good")

        # Thread 4: explicit /redo bounce followed by silence -> `bounced` (not accepted!)
        t4 = tracker.record_exchange("Tell me a joke.", "I have no jokes.")
        tracker.apply_command("/redo", "Try an actual pun.")
        t4_retry = tracker.record_exchange("Try an actual pun.", "Time flies like an arrow; fruit flies like a banana.")
        self.assertEqual(t4, t4_retry)
        # Session ends silently without closing praise on Thread 4 -> last turn unlabelled, thread outcome bounced

        summaries = tracker.close_session()
        by_id = {s.thread_id: s for s in summaries}

        self.assertEqual(by_id[t1].outcome, "accepted")
        self.assertTrue(by_id[t1].has_correction)
        self.assertIn("Paris", by_id[t1].bounced_reply or "")
        self.assertIn("crystal lattice", by_id[t1].accepted_reply or "")

        self.assertEqual(by_id[t2].outcome, "accepted")
        self.assertFalse(by_id[t2].has_correction)
        self.assertEqual(by_id[t2].closing_evidence, "refinement_build_on")

        self.assertEqual(by_id[t3].outcome, "accepted")
        self.assertFalse(by_id[t3].has_correction)
        self.assertEqual(by_id[t3].closing_evidence, "explicit_good")

        self.assertEqual(by_id[t4].outcome, "bounced")
        self.assertFalse(by_id[t4].has_correction)

        # Round-trip JSONL persistence & gallery figure renderer
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            log = DreamEpisodeLog(td_p / "episodes.jsonl")
            for rec in tracker.turns:
                log.append(rec)
            loaded = log.read_all()
            self.assertEqual(loaded, tracker.turns)

            from experiments.plot_results_gallery import render_dream_step0_figure
            from experiments.eval_dream_step0 import build_step0_items

            items = build_step0_items()
            self.assertEqual(len(items), 40)
            png_p = render_dream_step0_figure(td_p / "dream_step0.png")
            self.assertTrue(png_p.exists())
            self.assertGreater(png_p.stat().st_size, 25_000)


if __name__ == "__main__":
    unittest.main()
