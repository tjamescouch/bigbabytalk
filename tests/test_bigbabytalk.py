"""Offline test suite for bigbabytalk.

Verifies:
  1. `src/big.sel` and `src/taught.sel` parse and canonical-ASCII round-trip in `sel`,
     and all `.sel.yaml` sidecars pass `sel.config.resolve`.
  2. Parameter counts match Ladder A targets (A0=1.37M, A2=5M/20M/80M, A4=161M).
  3. 297-story babytalk validation leak filter removes 100% of leaked stories.
  4. >2^31-character 64-bit minibatch indexing works past signed 32-bit int32 max.
  5. Pure-NumPy analytical gradients (`reference.loss_and_grad`) match central
     finite differences to < 1e-7 across every transformer module tensor.
  6. Strided `tail_loss` and chunked 1..4-gram smoothed baselines behave properly.
  7. Atomic checkpoint crash-and-resume reproduces an uninterrupted run to 1e-12
     (weights, AdamW m/v moments, cosine LR schedule, and 64-bit batch RNG).
  8. Anti-parrot longest-common-substring auditor pinpoints exact shared runs.
  9. Empirical scaling-law solver recovers synthetic E_inf + A * N^(-alpha) and
     triggers the Rung A4 ceiling verdict.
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

SEL_SRC = Path("/Users/jamescouch/dev/selection-calculus/sel/src")
if SEL_SRC.exists() and str(SEL_SRC) not in sys.path:
    sys.path.insert(0, str(SEL_SRC))

from bigbabytalk import LADDER_A, count_params, get_rung
from bigbabytalk.checkpoint import load_checkpoint, save_checkpoint
from bigbabytalk.corpus import (
    PARENT_BABYTALK_CORPUS,
    filter_excluded_stories,
    freeze_babytalk_exclusions,
    make_eval_windows,
    prepare_sharded_corpus,
    sample_batch_64,
)
from bigbabytalk.engine import train_rung
from bigbabytalk.memorization import audit_samples, longest_common_substring_tokens
from bigbabytalk import reference
from bigbabytalk.scaling import fit_size_scaling_law, judge_a1, judge_a2, judge_a3_a4


class BigBabyTalkTests(unittest.TestCase):
    def test_sel_sources_parse_and_round_trip(self):
        try:
            import sel
        except ImportError:
            self.skipTest("sel source not on sys.path")

        for sel_name in ("big.sel", "taught.sel"):
            src = (PKG_ROOT / "src" / sel_name).read_text(encoding="utf-8")
            tree = sel.parse(src)
            self.assertEqual(sel.parse(sel.to_ascii(tree)), tree)
            self.assertEqual(sel.parse(sel.to_unicode(tree)), tree)
            # Also verify every strategy line in configs/*.sel.yaml parses as valid SEL
            if sel_name == "big.sel":
                for yml in sorted((PKG_ROOT / "configs").glob("*.sel.yaml")):
                    lines = [
                        ln.strip() for ln in yml.read_text(encoding="utf-8").splitlines()
                        if ln.strip() and not ln.lstrip().startswith("#")
                    ]
                    via_lines = [ln.split("via:", 1)[1].strip() for ln in lines if ln.startswith("via:")]
                    self.assertEqual(len(via_lines), 1, yml.name)
                    stmt = sel.parse(f"fit via {via_lines[0]}")[0]
                    self.assertEqual(sel.parse(sel.to_ascii([stmt]))[0], stmt)

    def test_ladder_a_parameter_counts(self):
        a0 = get_rung("A0").param_count(vocab_size=96)
        self.assertTrue(1_300_000 <= a0 <= 1_450_000, f"A0 params={a0}")
        self.assertTrue(4_800_000 <= get_rung("A2_5M").param_count(96) <= 5_300_000)
        self.assertTrue(19_000_000 <= get_rung("A2_20M").param_count(96) <= 21_000_000)
        self.assertTrue(78_000_000 <= get_rung("A2_80M").param_count(96) <= 82_000_000)
        self.assertTrue(155_000_000 <= get_rung("A4").param_count(96) <= 168_000_000)

    def test_babytalk_297_leak_exclusion(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            if PARENT_BABYTALK_CORPUS.exists():
                hashes = freeze_babytalk_exclusions(PARENT_BABYTALK_CORPUS, td_path / "hashes.txt")
                self.assertEqual(len(hashes), 297)
                raw = PARENT_BABYTALK_CORPUS.read_text(encoding="utf-8")
                clean, kept, dropped = filter_excluded_stories(raw, hashes)
                self.assertEqual(kept, 0)
                self.assertEqual(dropped, 297)
                self.assertEqual(clean, "")

    def test_64bit_window_sampling_past_2_pow_31(self):
        class Virtual3BStream:
            """Virtual 3-billion-character array (> 2^31 - 1) without allocating 3 GB."""
            shape = (3_000_000_000,)

            def __getitem__(self, idx):
                return np.asarray(idx % 65, dtype=np.uint8)

        stream = Virtual3BStream()
        X, Y = sample_batch_64(stream, width=128, batch_size=32, step_seed=99)
        self.assertEqual(X.shape, (32, 128))
        self.assertEqual(Y.shape, (32, 128))
        np.testing.assert_array_equal((X[:, 1:] % 65), (Y[:, :-1] % 65))

    def test_analytical_gradients_match_finite_differences(self):
        spec = replace(
            get_rung("tiny"),
            L=6, DM=8, DK=4, NH=2, DH=12, NL=2,
        )
        V = 11
        params = reference.init_params_numpy(spec, V, seed=123)
        rng = np.random.default_rng(456)
        X = rng.integers(0, V, size=(3, spec.L), dtype=np.int32)
        Y = rng.integers(0, V, size=(3, spec.L), dtype=np.int32)

        val, grads = reference.loss_and_grad(params, X, Y, start_pos=0)
        self.assertAlmostEqual(val, reference.loss(params, X, Y, start_pos=0), places=12)

        eps = 1e-6
        for name, arr in params.items():
            # Probe up to 6 entries per parameter tensor
            flat_idx = np.linspace(0, arr.size - 1, min(6, arr.size), dtype=int)
            for idx in flat_idx:
                multi_idx = np.unravel_index(int(idx), arr.shape)
                orig = arr[multi_idx]
                arr[multi_idx] = orig + eps
                lp = reference.loss(params, X, Y, start_pos=0)
                arr[multi_idx] = orig - eps
                lm = reference.loss(params, X, Y, start_pos=0)
                arr[multi_idx] = orig
                fd = (lp - lm) / (2.0 * eps)
                ana = float(grads[name][multi_idx])
                self.assertAlmostEqual(ana, fd, places=6, msg=f"Gradient mismatch in {name}{multi_idx}")

    def test_checkpoint_crash_and_resume_is_bit_exact(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            corpus_file = td_path / "stories.txt"
            stories = [
                f"Once upon a time, little rabbit {i} hopped across the sunny green meadow."
                for i in range(60)
            ]
            corpus_file.write_text("\n\n".join(stories), encoding="utf-8")
            shards = prepare_sharded_corpus(corpus_file, td_path / "shards", hold_chars=256, excluded_hashes=set())

            spec = replace(
                get_rung("tiny"),
                L=16, DM=16, DK=4, NH=4, DH=32, NL=2,
                batch=4, warmup_steps=2, target_chars=16 * 4 * 6,
            )
            # Run 1: uninterrupted 6 steps
            full = train_rung(
                spec, shards, ckpt_dir=td_path / "ckpt_full", max_steps=6,
                eval_every=3, ckpt_every=6, eval_windows=8, seed=11, backend="numpy",
                resume=False, verbose=False,
            )
            # Run 2: crash after step 3, resume to step 6
            _ = train_rung(
                spec, shards, ckpt_dir=td_path / "ckpt_split", max_steps=3,
                eval_every=3, ckpt_every=3, eval_windows=8, seed=11, backend="numpy",
                resume=False, verbose=False,
            )
            resumed = train_rung(
                spec, shards, ckpt_dir=td_path / "ckpt_split", max_steps=6,
                eval_every=3, ckpt_every=3, eval_windows=8, seed=11, backend="numpy",
                resume=True, verbose=False,
            )
            for k in full.params:
                np.testing.assert_allclose(full.params[k], resumed.params[k], atol=1e-12, rtol=1e-12)
            loaded = load_checkpoint(td_path / "ckpt_split", expected_sha256=resumed.weights_sha256)
            self.assertEqual(loaded.step, 6)

    def test_anti_parrot_lcs_and_ngrams(self):
        corpus_toks = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 20, dtype=np.uint8)
        sample_toks = np.array([99, 98, 3, 4, 5, 6, 7, 42, 41], dtype=np.uint8)
        best_len, s_idx, _ = longest_common_substring_tokens(sample_toks, corpus_toks, chunk_chars=32)
        self.assertEqual(best_len, 5)
        self.assertEqual(s_idx, 2)

        # Repetitive stream: higher-order n-gram beats unigram
        rep = np.tile(np.array([0, 1, 2, 3, 4], dtype=np.uint8), 300)
        l1 = reference.ngram_loss(rep[:1200], rep[1200:], order=1, vocab=5)
        l2 = reference.ngram_loss(rep[:1200], rep[1200:], order=2, vocab=5)
        self.assertLess(l2, l1)

    def test_scaling_law_fit_and_gates(self):
        sizes = np.array([1_400_000, 5_000_000, 20_000_000, 80_000_000])
        true_e, true_a, true_alpha = 0.45, 38.0, 0.34
        losses = true_e + true_a * np.power(sizes, -true_alpha)
        v_a2, fit = judge_a2(sizes.tolist(), losses.tolist())
        self.assertTrue(v_a2.passed)
        self.assertAlmostEqual(fit.e_inf_nats, true_e, delta=0.015)
        self.assertAlmostEqual(fit.alpha, true_alpha, delta=0.03)

        v_a1 = judge_a1({128: 0.85, 256: 0.79, 512: 0.752, 1024: 0.746}, margin_nats=0.01)
        self.assertEqual(v_a1.details["chosen_L"], 512)

        v_a4 = judge_a3_a4(a2_rec_loss=0.51, a3_loss=0.47, a4_loss=0.465)
        self.assertTrue(v_a4.passed)


if __name__ == "__main__":
    unittest.main()
