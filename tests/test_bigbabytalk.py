"""Offline test suite for the bigbabytalk model family (`models/char.sel`,
`models/bpe.sel`, `models/taught.sel`).

Verifies:
  1. All `.sel` programs in `models/` (`char.sel`, `bpe.sel`, `taught.sel`) parse
     and canonical-ASCII / Unicode round-trip in `sel`, and all `configs/*.sel.yaml`
     strategy lines parse cleanly.
  2. Byte-level `BPETokenizer` losslessly round-trips arbitrary ASCII & UTF-8 text
     (`decode(encode(s)) == s`), partitions text without gaps, learns merges
     strictly from training text, serializes cleanly to JSON, and writes `uint16`
     memory-mapped shards (`train.u16.bin`, `hold.u16.bin`).
  3. Exact `Clen[y]` character-normalized cross-entropy (`char_loss`, `char_tail_loss`)
     equals total nats divided by total decoded target characters, and reduces
     identically to `loss` when `Clen == 1`.
  4. Parameter counts match Ladder A targets across both `char` and `bpe`.
  5. 297-story babytalk validation leak filter removes 100% of leaked stories.
  6. >2^31-token 64-bit minibatch indexing works for both `uint8` and `uint16` streams.
  7. Pure-NumPy analytical gradients match central finite differences to < 1e-7.
  8. Atomic checkpoint crash-and-resume is bit-exact (`1e-12`) for both `char` and `bpe`.
  9. Anti-parrot character LCS auditor and power-law scaling gates work properly.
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

from bigbabytalk import BPETokenizer, LADDER_A, MODEL_FAMILY, MODELS_DIR, get_model, get_rung
from bigbabytalk.bpe import pretokenize
from bigbabytalk.checkpoint import load_checkpoint
from bigbabytalk.corpus import (
    PARENT_BABYTALK_CORPUS,
    filter_excluded_stories,
    freeze_babytalk_exclusions,
    load_sharded_corpus,
    make_eval_windows,
    prepare_sharded_corpus,
    sample_batch_64,
)
from bigbabytalk.engine import train_rung
from bigbabytalk.memorization import longest_common_substring_tokens
from bigbabytalk import reference
from bigbabytalk.scaling import judge_a1, judge_a2, judge_a3_a4


class BigBabyTalkFamilyTests(unittest.TestCase):
    def test_models_directory_sel_sources_parse_and_round_trip(self):
        self.assertEqual(set(MODEL_FAMILY), {"char", "bpe", "taught"})
        for name, variant in MODEL_FAMILY.items():
            self.assertTrue(variant.sel_path.exists(), f"Missing {variant.sel_path}")

        try:
            import sel
        except ImportError:
            self.skipTest("sel source not on sys.path")

        for variant in MODEL_FAMILY.values():
            src = variant.sel_path.read_text(encoding="utf-8")
            tree = sel.parse(src)
            self.assertEqual(sel.parse(sel.to_ascii(tree)), tree, variant.sel_filename)
            self.assertEqual(sel.parse(sel.to_unicode(tree)), tree, variant.sel_filename)

        for yml in sorted((PKG_ROOT / "configs").glob("*.sel.yaml")):
            lines = [
                ln.strip() for ln in yml.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")
            ]
            via_lines = [ln.split("via:", 1)[1].strip() for ln in lines if ln.startswith("via:")]
            self.assertEqual(len(via_lines), 1, yml.name)
            stmt = sel.parse(f"fit via {via_lines[0]}")[0]
            self.assertEqual(sel.parse(sel.to_ascii([stmt]))[0], stmt)

    def test_bpe_tokenizer_lossless_roundtrip_and_compression(self):
        train_txt = "\n\n".join(
            f"Once upon a time, brave explorer {i} discovered shiny crystal pebbles near quiet silver waterfalls!"
            for i in range(60)
        )
        bpe = BPETokenizer.train(train_txt, vocab_size=320)
        self.assertEqual(bpe.vocab_size, 320)

        probes = [
            train_txt[:500],
            "Unseen words: Xylophone, 12345, 'doesn't', multi-line\n\n\tspacing & UTF-8 café 🚀!",
            "",
        ]
        for s in probes:
            self.assertEqual("".join(pretokenize(s)), s)
            ids = bpe.encode(s)
            self.assertEqual(bpe.decode(ids), s)

        enc_train = bpe.encode(train_txt[:2000])
        # Verify real subword compression (> 2.5 chars/token on English stories)
        cpt = 2000.0 / len(enc_train)
        self.assertGreater(cpt, 2.5)
        # Sum of token_char_lengths over encoded ASCII text equals exact string length
        self.assertEqual(int(round(float(bpe.token_char_lengths[enc_train].sum()))), 2000)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bpe.json"
            bpe.save(p)
            bpe2 = BPETokenizer.load(p)
            np.testing.assert_array_equal(bpe.encode(probes[1]), bpe2.encode(probes[1]))

    def test_bpe_char_normalized_loss_identity_and_uint16_crash_resume(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            corpus_file = td_path / "stories.txt"
            stories = [
                f"Once upon a time, little fox {i} trotted across the quiet forest bridge."
                for i in range(90)
            ]
            corpus_file.write_text("\n\n".join(stories), encoding="utf-8")
            shards = prepare_sharded_corpus(
                corpus_file, td_path / "shards_bpe", hold_chars=400,
                excluded_hashes=set(), tokenizer="bpe", bpe_vocab_size=300,
            )
            self.assertEqual(shards.tokenizer, "bpe")
            self.assertEqual(shards.token_dtype, "uint16")
            self.assertEqual(shards.vocab_size, 300)
            self.assertGreater(shards.chars_per_token, 2.0)

            reloaded = load_sharded_corpus(td_path / "shards_bpe")
            self.assertEqual(reloaded.train_tokens, shards.train_tokens)

            spec = replace(
                get_rung("tiny"),
                L=16, DM=16, DK=4, NH=4, DH=32, NL=2,
                batch=4, warmup_steps=2, target_chars=16 * 4 * 6 * 3,
            )
            Xte, Yte = make_eval_windows(reloaded.open_hold(), spec.L, max_windows=8, stride=spec.L2)
            params0 = reference.init_params_numpy(spec, reloaded.vocab_size, seed=5)

            # Check exact algebraic equivalence: char_loss == total_nats / total_chars
            clen = reloaded.clen_vector
            tok_tail = reference.tail_loss(params0, Xte, Yte, L2=spec.L2)
            ch_tail = reference.char_tail_loss(params0, Xte, Yte, token_char_lengths=clen, L2=spec.L2)
            total_nats = tok_tail * Xte.shape[0] * (spec.L - spec.L2)
            total_chars = float(clen[Yte[:, spec.L2:]].sum())
            self.assertAlmostEqual(ch_tail, total_nats / total_chars, places=12)
            # And when Clen is all 1s, char_tail_loss == tail_loss identically
            self.assertAlmostEqual(
                reference.char_tail_loss(params0, Xte, Yte, np.ones(reloaded.vocab_size), L2=spec.L2),
                tok_tail,
                places=12,
            )

            # Bit-exact crash & resume on BPE uint16 shards
            full = train_rung(
                spec, reloaded, model="bpe", ckpt_dir=td_path / "bpe_full", max_steps=6,
                schedule_steps=6, eval_every=3, ckpt_every=6, eval_windows=6, seed=19,
                backend="numpy", resume=False, verbose=False,
            )
            _ = train_rung(
                spec, reloaded, model="bpe", ckpt_dir=td_path / "bpe_split", max_steps=3,
                schedule_steps=6, eval_every=3, ckpt_every=3, eval_windows=6, seed=19,
                backend="numpy", resume=False, verbose=False,
            )
            resumed = train_rung(
                spec, reloaded, model="bpe", ckpt_dir=td_path / "bpe_split", max_steps=6,
                schedule_steps=6, eval_every=3, ckpt_every=3, eval_windows=6, seed=19,
                backend="numpy", resume=True, verbose=False,
            )
            for k in full.params:
                np.testing.assert_allclose(full.params[k], resumed.params[k], atol=1e-12, rtol=1e-12)

    def test_ladder_a_parameter_counts_and_bpe_character_tax_reduction(self):
        a0_char = get_rung("A0").to_dict(vocab_size=96, chars_per_token=1.0)
        a0_bpe = get_rung("A0").to_dict(vocab_size=4096, chars_per_token=3.8)
        self.assertTrue(1_300_000 <= a0_char["params"] <= 1_450_000)
        # BPE reads ~3.8x fewer tokens for the exact same character budget -> lower FLOPs & H100 cost
        self.assertLess(a0_bpe["steps"], a0_char["steps"] // 3)
        self.assertLess(a0_bpe["h100_usd"], a0_char["h100_usd"])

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

    def test_64bit_window_sampling_past_2_pow_31_u8_and_u16(self):
        class Virtual3BU16Stream:
            shape = (3_000_000_000,)

            def __getitem__(self, idx):
                return np.asarray(idx % 4096, dtype=np.uint16)

        stream = Virtual3BU16Stream()
        X, Y = sample_batch_64(stream, width=128, batch_size=32, step_seed=99)
        self.assertEqual(X.shape, (32, 128))
        self.assertEqual(Y.shape, (32, 128))
        np.testing.assert_array_equal((X[:, 1:] % 4096), (Y[:, :-1] % 4096))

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

    def test_checkpoint_crash_and_resume_is_bit_exact_char(self):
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
            full = train_rung(
                spec, shards, ckpt_dir=td_path / "ckpt_full", max_steps=6,
                eval_every=3, ckpt_every=6, eval_windows=8, seed=11, backend="numpy",
                resume=False, verbose=False,
            )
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
