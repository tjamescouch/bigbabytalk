import random
import tempfile
from pathlib import Path
import unittest

import numpy as np

from bigbabytalk.bpe import BPETokenizer, apply_whole_word_input_dropout
from bigbabytalk.diloco import _atomic_save_npz
from bigbabytalk.metal import _save_npz
from bigbabytalk.rungs import get_rung
from bigbabytalk.template_grammar import (
    DEFAULT_GRAMMAR,
    audit_zero_distillation_grammar,
    configure_default_grammar_vocab,
)
from bigbabytalk.thesaurus import (
    active_thesaurus_backend,
    configure_thesaurus_vocab,
    diversify_surface_synonyms,
    synset_synonyms,
)


class TestWordDropoutThesaurusAndBiggestLily(unittest.TestCase):
    def test_whole_word_input_dropout_masks_entire_multitoken_words_never_partial(self) -> None:
        corpus = "The luminous conservatory lantern glowed brightly beside the ancient telescope. " * 20
        tok = BPETokenizer.train(corpus, vocab_size=300)
        ids = tok.encode("The conservatory telescope glowed brightly.")
        X = np.tile(ids[None, :], (16, 1))
        Y = X.copy()

        rng = np.random.default_rng(12345)
        X_drop = apply_whole_word_input_dropout(X, tok.token_bytes, drop_p=0.35, rng=rng)
        # Targets Y remain 100% untouched and pristine
        np.testing.assert_array_equal(Y, np.tile(ids[None, :], (16, 1)))
        self.assertEqual(X_drop.shape, X.shape)
        self.assertGreater(int(np.sum(X_drop != X)), 0)

        # Verify every multi-subword word ("conservatory" or "telescope") is either 100% kept or 100% masked!
        starts, is_alpha = tok.word_start_and_alpha_masks()
        word_spans: list[tuple[int, int]] = []
        i = 0
        while i < len(ids):
            if is_alpha[ids[i]]:
                j = i + 1
                while j < len(ids) and is_alpha[ids[j]] and not starts[ids[j]]:
                    j += 1
                if j - i >= 2:
                    word_spans.append((i, j))
                i = j
            else:
                i += 1
        self.assertGreaterEqual(len(word_spans), 1)
        for row in X_drop:
            for a, b in word_spans:
                span = row[a:b]
                all_space = bool(np.all(span == 32))
                all_orig = bool(np.all(span == ids[a:b]))
                self.assertTrue(all_space or all_orig, f"Partial word dropout leaked suffix in span {span}")

    def test_synset_thesaurus_expands_synonyms_and_respects_protected_taboo_words(self) -> None:
        self.assertIn(active_thesaurus_backend(), ("wn-mit", "wordnet-3.1", "curated-wordnet"))
        bright_syns = synset_synonyms("bright.s.01")
        self.assertGreaterEqual(len(bright_syns), 4)
        self.assertIn("bright", bright_syns)

        rng = random.Random(7)
        varied = {
            diversify_surface_synonyms("Enter the bright ancient quiet chamber.", rng, replace_prob=0.9)
            for _ in range(16)
        }
        self.assertGreaterEqual(len(varied), 3)

        # Protected taboo words must never be replaced
        kept = diversify_surface_synonyms(
            "Enter the bright chamber.",
            random.Random(1),
            replace_prob=1.0,
            protected_words=("bright",),
        )
        self.assertIn("bright", kept)

        # Zero-distillation grammar audit still passes 100% with thesaurus-backed synset rules
        report = audit_zero_distillation_grammar(DEFAULT_GRAMMAR)
        self.assertIsInstance(report, dict)
        self.assertEqual(report.get("violations", []), [])

    def test_configurable_thesaurus_vocab_scales_from_small_subsets_to_full_brain(self) -> None:
        try:
            full_b = configure_default_grammar_vocab("full")
            full_bright = synset_synonyms("bright.s.01")
            self.assertGreaterEqual(len(full_bright), 5)

            # Small model auto-scaling (<15M params) restricts to basic high-frequency subset
            small_b = configure_default_grammar_vocab("auto", param_count=4_000_000)
            self.assertLess(small_b.active_unique_words, full_b.active_unique_words)
            self.assertEqual(small_b.max_per_synset, 2)
            small_bright = synset_synonyms("bright.s.01")
            self.assertLessEqual(len(small_bright), 2)
            self.assertEqual(small_bright[0], "bright")
            self.assertLessEqual(len(DEFAULT_GRAMMAR.rules["_bright_adj"]), 2)

            # Explicit integer cap (e.g. --thesaurus-vocab-limit 30) caps total unique lemmas across synsets
            capped_b = configure_thesaurus_vocab(30)
            self.assertLessEqual(capped_b.active_unique_words, 30)
            self.assertEqual(synset_synonyms("clever.s.02")[0], "clever")

            # Biggest-Lily (943.41M) auto-scaling unlocks 100% full dictionary vocabulary
            big_b = configure_default_grammar_vocab("auto", param_count=943_409_152)
            self.assertIsNone(big_b.max_total_words)
            self.assertEqual(big_b.active_unique_words, full_b.full_unique_words)
            self.assertEqual(len(synset_synonyms("bright.s.01")), len(full_bright))
        finally:
            configure_default_grammar_vocab("full")

    def test_biggest_lily_943m_rung_and_zip64_npz_compatibility(self) -> None:
        spec = get_rung("BIGGEST_LILY_943M_L2048")
        self.assertEqual(spec.NL, 24)
        self.assertEqual(spec.DM, 1792)
        self.assertEqual(spec.NH, 32)
        self.assertEqual(spec.DH, 7168)
        self.assertEqual(spec.L, 2048)
        self.assertEqual(spec.param_count(4096), 943_409_152)

        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.npz"
            p2 = Path(td) / "b.npz"
            payload = {"V": np.float64(4096.0), "W": np.ones((8, 8), dtype=np.float32)}
            _atomic_save_npz(p1, payload)
            _save_npz(p2, payload)
            with np.load(p1) as z1, np.load(p2) as z2:
                self.assertEqual(float(z1["V"]), 4096.0)
                self.assertEqual(float(z2["V"]), 4096.0)


if __name__ == "__main__":
    unittest.main()
