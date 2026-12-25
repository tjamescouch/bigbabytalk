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
        self.assertEqual(set(MODEL_FAMILY), {"char", "bpe", "taught", "grpo", "dream"})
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
        self.assertTrue(39_000_000 <= get_rung("A3_40M").param_count(96) <= 42_000_000)
        self.assertTrue(78_000_000 <= get_rung("A2_80M").param_count(96) <= 82_000_000)
        self.assertTrue(155_000_000 <= get_rung("A4").param_count(96) <= 168_000_000)

        # Published Rung A2 BPE (V=4096) parameter counts & constant L=128 invariant across A2..A4:
        # prevents A3/A4 from silently changing context length away from A1's selected L=128.
        from bigbabytalk.rungs import A1_SELECTED_CONTEXT_L
        from bigbabytalk.scaling import judge_a1

        a1_char_verdict = judge_a1({128: 0.716977, 256: 0.759999, 512: 0.854863, 1024: 1.004137})
        a1_bpe_verdict = judge_a1({128: 0.554228, 256: 0.635604, 512: 0.748938, 1024: 0.796778})
        self.assertEqual(a1_char_verdict.details["chosen_L"], A1_SELECTED_CONTEXT_L)
        self.assertEqual(a1_bpe_verdict.details["chosen_L"], A1_SELECTED_CONTEXT_L)

        for rname in ("A2_1M4", "A2_5M", "A2_20M", "A2_80M", "A3_40M", "A4_80M", "A3", "A4"):
            self.assertEqual(
                get_rung(rname).L,
                A1_SELECTED_CONTEXT_L,
                f"{rname} must inherit A1_SELECTED_CONTEXT_L={A1_SELECTED_CONTEXT_L}",
            )

        self.assertEqual(get_rung("A2_1M4").param_count(4096), 2_927_424)
        self.assertEqual(get_rung("A2_5M").param_count(4096), 6_856_192)
        self.assertEqual(get_rung("A2_20M").param_count(4096), 23_012_864)
        self.assertEqual(get_rung("A2_80M").param_count(4096), 84_288_768)
        self.assertEqual(get_rung("A3_40M").param_count(4096), 44_634_240)
        self.assertEqual(get_rung("A4_80M").param_count(4096), 84_288_768)

    def test_cli_context_override_and_resume_shape_guard(self):
        from bigbabytalk.__main__ import build_parser

        parser = build_parser()
        tr_args = parser.parse_args(
            ["train", "--rung", "A3", "--shards", "artifacts/ts_bpe_full", "--out", "checkpoints/A3_L512", "--context", "512"]
        )
        self.assertEqual(tr_args.ckpt, "checkpoints/A3_L512")
        self.assertEqual(tr_args.context, 512)

        prep_args = parser.parse_args(
            ["prepare", "--corpus", "raw.txt", "--out", "artifacts/sh", "--model", "bpe", "--bpe-vocab", "4096"]
        )
        self.assertEqual(prep_args.input, ["raw.txt"])
        self.assertEqual(prep_args.vocab_size, 4096)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            txt_path = td_path / "mini.txt"
            txt_path.write_text(("Once upon a time, a little bird sang by the river.\n\n" * 80), encoding="utf-8")
            shards = prepare_sharded_corpus(txt_path, td_path / "shards", hold_chars=256, tokenizer="char")
            spec_l16 = replace(get_rung("tiny"), L=16, DM=16, DK=4, NH=2, DH=32, NL=1, batch=4, warmup_steps=1)
            ckpt_dir = td_path / "ckpt"
            train_rung(
                spec_l16, shards, model="char", ckpt_dir=ckpt_dir, max_steps=2,
                eval_every=2, ckpt_every=2, eval_windows=4, backend="numpy", resume=False, verbose=False,
            )
            # Planted mismatch: resuming an L=16 checkpoint into an L=32 spec must fail loudly.
            spec_l32 = replace(spec_l16, L=32)
            with self.assertRaisesRegex(ValueError, "parameter shape mismatch"):
                train_rung(
                    spec_l32, shards, model="char", ckpt_dir=ckpt_dir, max_steps=4,
                    eval_every=2, ckpt_every=2, eval_windows=4, backend="numpy", resume=True, verbose=False,
                )

    def test_sel2metal_chunk_staging_npz_unlinked_per_chunk(self):
        """Regression guard: `_train_via_sel2metal` must unlink `step_*_{in,out}.npz`
        at the end of every chunk so multi-chunk 40M/80M runs use O(1) `$TMPDIR` disk."""
        from unittest import mock
        import bigbabytalk.engine as eng

        seen_counts: list[int] = []

        def fake_run_s2m(cmd, **_kwargs):
            in_idx = cmd.index("--data") + 1
            out_idx = cmd.index("--out") + 1
            in_p = Path(cmd[in_idx])
            out_p = Path(cmd[out_idx])
            # Before chunk exit, earlier chunks' `.npz` files must already be gone (`<= 1` file: current `in.npz`).
            seen_counts.append(len(list(in_p.parent.glob("step_*_*.npz"))))
            with np.load(in_p, allow_pickle=False) as zin:
                out_payload = {
                    f"fit.{k}": np.zeros_like(zin[f"init.{k}"])
                    if f"init.{k}" in zin.files
                    else np.zeros((1,), dtype=np.float64)
                    for k in ()
                }
                # Populate required outputs from param_shapes
                for fname in zin.files:
                    if fname.startswith("init."):
                        pname = fname[len("init."):]
                        out_payload[f"fit.{pname}"] = np.asarray(zin[fname], dtype=np.float64)
                        out_payload[f"fit.opt_m.{pname}"] = np.zeros_like(zin[fname], dtype=np.float64)
                        out_payload[f"fit.opt_v.{pname}"] = np.zeros_like(zin[fname], dtype=np.float64)
            if not any(k.startswith("fit.") for k in out_payload):
                for pname, psh in eng.param_shapes(V=shards.vocab_size, L=8, DM=8, DK=4, NH=2, DH=16, NL=1).items():
                    out_payload[f"fit.{pname}"] = np.zeros(psh, dtype=np.float64)
                    out_payload[f"fit.opt_m.{pname}"] = np.zeros(psh, dtype=np.float64)
                    out_payload[f"fit.opt_v.{pname}"] = np.zeros(psh, dtype=np.float64)
            out_payload["loss"] = np.array([2.0], dtype=np.float64)
            out_payload["tail_loss"] = np.array([1.9], dtype=np.float64)
            np.savez(out_p, **out_payload)
            res_m = mock.Mock()
            res_m.stdout = "objective 2.0\n"
            return res_m

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            txt_path = td_path / "mini.txt"
            txt_path.write_text(("Once upon a time, a little fox ran home.\n\n" * 60), encoding="utf-8")
            shards = prepare_sharded_corpus(txt_path, td_path / "shards", hold_chars=128, tokenizer="char")
            spec_s = replace(get_rung("tiny"), L=8, DM=8, DK=4, NH=2, DH=16, NL=1, batch=2, warmup_steps=1)
            with mock.patch.object(eng, "_run_sel2metal", side_effect=fake_run_s2m):
                train_rung(
                    spec_s, shards, model="char", ckpt_dir=td_path / "ckpt",
                    max_steps=6, eval_every=2, ckpt_every=2, eval_windows=4,
                    backend="sel2metal-cpu", resume=False, verbose=False,
                )
        self.assertEqual(seen_counts, [1, 1, 1])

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

    def test_sel2metal_parse_compile_metal_and_differential_parity(self):
        from bigbabytalk.__main__ import main as cli_main
        from bigbabytalk.engine import export_teacher_soft_targets
        from bigbabytalk.metal import (
            compile_to_metal,
            eval_on_sel2metal,
            has_sel2metal,
            init_taught_params_numpy,
            parse_via_sel2metal,
            taught_loss_numpy,
            taught_param_count,
            train_taught_on_sel2metal,
        )

        if not has_sel2metal():
            self.skipTest("sibling sel2metal binary not built")

        # 1. All 3 models/*.sel files round-trip cleanly through sel2metal's C++20 parser (ASCII & Unicode)
        for variant in MODEL_FAMILY.values():
            asc = parse_via_sel2metal(variant.sel_path, unicode=False)
            uni = parse_via_sel2metal(variant.sel_path, unicode=True)
            self.assertTrue(len(asc.strip()) > 0, variant.sel_filename)
            self.assertEqual(parse_via_sel2metal_roundtrip(variant.sel_path, asc, uni), True)

        # 2. Standalone .metal (F32 & DF64) + .ir.txt + .manifest.json emission across char, bpe, and taught
        small_spec = replace(
            get_rung("tiny"),
            L=12, DM=16, DK=4, NH=2, DH=32, NL=2,
            batch=4, warmup_steps=2, target_chars=12 * 4 * 4,
        )
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for m_name, prec in (("char", "f32"), ("bpe", "df64")):
                art = compile_to_metal(
                    model=m_name,
                    rung=small_spec,
                    target="fit",
                    precision=prec,
                    vocab_size=(29 if m_name == "char" else 96),
                    out_metal=td_path / f"{m_name}_{prec}.metal",
                    eval_windows=4,
                )
                self.assertTrue(art.metal_path.exists())
                self.assertTrue(art.ir_path is not None and art.ir_path.exists())
                self.assertTrue(art.data_path is not None and art.data_path.exists())
                self.assertTrue(art.manifest_path.exists())
                self.assertGreater(art.kernel_count, 10)
                self.assertGreater(art.ir_node_count, 40)
                msl_src = art.metal_path.read_text(encoding="utf-8")
                self.assertIn("#include <metal_stdlib>", msl_src)
                if prec == "df64":
                    self.assertIn("struct df64", msl_src)

            art_taught = compile_to_metal(
                model="taught",
                target="taught",
                precision="f32",
                vocab_size=65,
                out_metal=td_path / "taught_f32.metal",
            )
            self.assertEqual(art_taught.param_count, 34_112)
            self.assertEqual(taught_param_count(65), 34_112)
            self.assertGreater(art_taught.kernel_count, 10)

            # CLI compile-metal smoke test
            rc = cli_main([
                "compile-metal",
                "--model", "bpe",
                "--rung", "tiny",
                "--target", "tail_loss",
                "--precision", "f32",
                "--vocab-size", "128",
                "--eval-windows", "4",
                "--out", str(td_path / "cli_bpe_tail.metal"),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((td_path / "cli_bpe_tail.metal").exists())
            self.assertTrue((td_path / "cli_bpe_tail.manifest.json").exists())

            # 3. Exact float64 differential loss parity: sel2metal vs NumPy reference (< 1e-10)
            rng = np.random.default_rng(2026)
            for m_name, v_sz in (("char", 23), ("bpe", 72)):
                p_ref = reference.init_params_numpy(small_spec, v_sz, seed=31)
                Xte = rng.integers(0, v_sz, size=(5, small_spec.L), dtype=np.int32)
                Yte = rng.integers(0, v_sz, size=(5, small_spec.L), dtype=np.int32)
                clen = (
                    np.ones((v_sz,), dtype=np.float64)
                    if m_name == "char"
                    else rng.integers(1, 6, size=(v_sz,)).astype(np.float64)
                )
                np_full = reference.char_loss(p_ref, Xte, Yte, token_char_lengths=clen, start_pos=0)
                np_tail = reference.char_tail_loss(p_ref, Xte, Yte, token_char_lengths=clen, L2=small_spec.L2)
                s2m_metrics = eval_on_sel2metal(
                    model=m_name,
                    spec=small_spec,
                    params=p_ref,
                    Xte=Xte,
                    Yte=Yte,
                    vocab_size=v_sz,
                    clen=clen,
                    sel2metal_backend="auto",
                )
                self.assertAlmostEqual(s2m_metrics["loss"], np_full, places=10)
                self.assertAlmostEqual(s2m_metrics["tail_loss"], np_tail, places=10)
                if m_name == "bpe":
                    np_tok = reference.loss(p_ref, Xte, Yte, start_pos=0)
                    np_tok_tail = reference.tail_loss(p_ref, Xte, Yte, L2=small_spec.L2)
                    self.assertAlmostEqual(s2m_metrics["tok_loss"], np_tok, places=10)
                    self.assertAlmostEqual(s2m_metrics["tok_tail_loss"], np_tok_tail, places=10)

            # Differential parity + distillation training for models/taught.sel
            v_t = 19
            p_taught = init_taught_params_numpy(v_t, seed=17)
            Xt_te = rng.integers(0, v_t, size=(4, 16), dtype=np.int32)
            Yt_te = rng.integers(0, v_t, size=(4, 16), dtype=np.int32)
            np_taught_held = taught_loss_numpy(p_taught, Xt_te, Yt_te)
            s2m_taught = eval_on_sel2metal(
                model="taught",
                params=p_taught,
                Xte=Xt_te,
                Yte=Yt_te,
                vocab_size=v_t,
                sel2metal_backend="auto",
            )
            self.assertAlmostEqual(s2m_taught["taught_heldout"], np_taught_held, places=10)

            teacher_spec = replace(small_spec, L=20)
            teacher_params = reference.init_params_numpy(teacher_spec, v_t, seed=3)
            tok_stream = rng.integers(0, v_t, size=(96,), dtype=np.int32)
            teach_npz = export_teacher_soft_targets(
                teacher_params, tok_stream, td_path / "teach.npz", student_L=16, max_windows=12
            )
            solved_stu, stu_metrics = train_taught_on_sel2metal(
                teach_npz,
                Xte=Xt_te,
                Yte=Yt_te,
                vocab_size=v_t,
                steps=4,
                lr=5e-3,
                batch=4,
                warmup_steps=1,
                start_params=p_taught,
                sel2metal_backend="auto",
            )
            self.assertAlmostEqual(
                stu_metrics["taught_heldout"],
                taught_loss_numpy(solved_stu, Xt_te, Yt_te),
                places=6,
            )

            # 4. End-to-end train_rung(..., backend="sel2metal") + checkpoint save & resume
            corpus_file = td_path / "s2m_stories.txt"
            corpus_file.write_text(
                "\n\n".join(
                    f"Once upon a time, little otter {i} swam down the clear mountain creek."
                    for i in range(60)
                ),
                encoding="utf-8",
            )
            shards = prepare_sharded_corpus(
                corpus_file, td_path / "s2m_shards", hold_chars=240,
                excluded_hashes=set(), tokenizer="bpe", bpe_vocab_size=280,
            )
            ckpt_dir = td_path / "s2m_ckpt"
            r1 = train_rung(
                small_spec, shards, model="bpe", ckpt_dir=ckpt_dir, max_steps=4,
                eval_every=2, ckpt_every=2, eval_windows=6, seed=5,
                backend="sel2metal", resume=False, verbose=False,
            )
            self.assertEqual(r1.step, 4)
            self.assertEqual(len(r1.history), 2)
            self.assertIsNotNone(r1.weights_sha256)

            r2 = train_rung(
                small_spec, shards, model="bpe", ckpt_dir=ckpt_dir, max_steps=6,
                eval_every=2, ckpt_every=2, eval_windows=6, seed=5,
                backend="sel2metal", resume=True, verbose=False,
            )
            self.assertEqual(r2.step, 6)
            self.assertEqual(len(r2.history), 3)
            X_hold, Y_hold = make_eval_windows(
                shards.open_hold(), small_spec.L, max_windows=6, stride=small_spec.L2
            )
            ref_tail_after = reference.char_tail_loss(
                r2.params, X_hold, Y_hold, token_char_lengths=shards.clen_vector, L2=small_spec.L2
            )
            self.assertAlmostEqual(r2.history[-1]["tail_loss"], ref_tail_after, places=5)


    def test_readme_math_blocks_avoid_github_html_tag_angle_brackets(self):
        import re

        md_paths = [
            PKG_ROOT / "README.md",
            PKG_ROOT / "docs" / "MODELS.md",
        ] + sorted((PKG_ROOT / "results").glob("*/README.md"))
        for md_path in md_paths:
            txt = md_path.read_text(encoding="utf-8")
            blocks = re.findall(r"```math\n(.*?)```", txt, flags=re.DOTALL)
            self.assertGreater(len(blocks), 0, str(md_path))
            for blk in blocks:
                # GitHub's HTML sanitizer treats `<letter` (e.g. `t_{<m}`) as an HTML tag
                # inside TeX math, breaking closing braces in MathJax.
                self.assertIsNone(
                    re.search(r"<[A-Za-z]", blk),
                    f"Unsafe '<letter' inside ```math block in {md_path}:\n{blk}",
                )

    def test_results_gallery_structure_and_local_links(self):
        import re

        expected_studies = (
            "tokenizer",
            "ladder",
            "prototyping",
            "epochs",
            "diloco",
            "plays",
            "oasst2",
            "grpo",
            "emergent",
            "silicon",
        )
        results_root = PKG_ROOT / "results"
        self.assertTrue((results_root / "README.md").is_file())
        for study in expected_studies:
            self.assertTrue((results_root / study / "README.md").is_file(), study)
            self.assertTrue((results_root / study / f"{study}.png").is_file(), study)

        md_files = [
            PKG_ROOT / "README.md",
            PKG_ROOT / "docs" / "MODELS.md",
            PKG_ROOT / "experiments" / "README.md",
            results_root / "README.md",
        ] + [results_root / s / "README.md" for s in expected_studies]

        for md_file in md_files:
            txt = md_file.read_text(encoding="utf-8")
            # Strip fenced code blocks before checking Markdown / HTML relative links
            stripped = re.sub(r"```.*?```", "", txt, flags=re.DOTALL)
            targets = re.findall(r'(?:src|href)="([^"]+)"', stripped) + re.findall(
                r"\]\(([^)]+)\)", stripped
            )
            for raw_t in targets:
                t = raw_t.split("#", 1)[0].strip()
                if not t or t.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = (md_file.parent / t).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f"Broken relative link {raw_t!r} in {md_file} -> {resolved}",
                )

    def test_sweep_sel2metal_variants_and_via_clauses(self):
        import subprocess
        from bigbabytalk.metal import EVAL_TARGETS, build_sel2metal_data, find_sel2metal, has_sel2metal
        from experiments.sweep_sel2metal import (
            ALL_ARCHS,
            EXPERIMENTS,
            ROUND1_EXPERIMENTS,
            ROUND2_EXPERIMENTS,
            char_loss_variant_numpy,
            get_experiments,
            make_initial_params,
            render_sel_variant,
            swiglu_hidden_dim,
            variant_param_shapes,
        )

        self.assertEqual(EXPERIMENTS, ROUND1_EXPERIMENTS)
        self.assertGreaterEqual(len(ROUND1_EXPERIMENTS), 13)
        self.assertGreaterEqual(len(ROUND2_EXPERIMENTS), 12)
        self.assertEqual(len(get_experiments(0)), len(ROUND1_EXPERIMENTS) + len(ROUND2_EXPERIMENTS))

        small_spec = replace(get_rung("tiny"), L=12, DM=16, DK=4, NH=2, DH=24, NL=2)

        try:
            import sel
        except ImportError:
            sel = None  # type: ignore[assignment]

        seen_archs = sorted({e.arch for e in (ROUND1_EXPERIMENTS + ROUND2_EXPERIMENTS)})
        self.assertEqual(set(seen_archs), set(ALL_ARCHS))

        for model_name, vocab_sz in (("char", 29), ("bpe", 96)):
            for arch in seen_archs:
                src = render_sel_variant(model_name, arch)
                if sel is not None:
                    tree = sel.parse(src)
                    self.assertEqual(sel.parse(sel.to_ascii(tree)), tree, f"{model_name}:{arch}")
                    self.assertEqual(sel.parse(sel.to_unicode(tree)), tree, f"{model_name}:{arch}")
                for init_mode in ("fan_in", "res_scaled", "depth_mup"):
                    p = make_initial_params(
                        small_spec, vocab_sz, arch=arch, init_mode=init_mode, seed=7
                    )
                    shapes = variant_param_shapes(small_spec, vocab_sz, arch)
                    self.assertEqual(set(p), set(shapes))
                    for k, sh in shapes.items():
                        self.assertEqual(p[k].shape, sh)

        for exp in (ROUND1_EXPERIMENTS + ROUND2_EXPERIMENTS):
            via, eff_steps, eff_batch = exp.build_via(total_steps=850, base_batch=24, measure_rows=128)
            self.assertGreater(eff_steps, 0)
            self.assertGreater(eff_batch, 0)
            if sel is not None:
                stmt = sel.parse(f"fit via {via}")[0]
                self.assertEqual(sel.parse(sel.to_ascii([stmt]))[0], stmt, exp.id)

        # Differential float64 parity (< 1e-10) between sel2metal and char_loss_variant_numpy across ALL architectures
        if has_sel2metal():
            exe = find_sel2metal()
            rng = np.random.default_rng(2027)
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                for model_name, vocab_sz in (("char", 23), ("bpe", 64)):
                    Xte = rng.integers(0, vocab_sz, size=(5, small_spec.L), dtype=np.int32)
                    Yte = rng.integers(0, vocab_sz, size=(5, small_spec.L), dtype=np.int32)
                    clen = (
                        np.ones((vocab_sz,), dtype=np.float64)
                        if model_name == "char"
                        else rng.integers(1, 6, size=(vocab_sz,)).astype(np.float64)
                    )
                    eval_tgts = list(EVAL_TARGETS[model_name])
                    for arch in ALL_ARCHS:
                        p_init = make_initial_params(
                            small_spec, vocab_sz, arch=arch, init_mode="res_scaled", seed=11
                        )
                        p64 = {k: np.asarray(v, dtype=np.float64) for k, v in p_init.items()}
                        payload = build_sel2metal_data(
                            model=model_name,
                            spec=small_spec,
                            vocab_size=vocab_sz,
                            Xte=Xte,
                            Yte=Yte,
                            clen=clen,
                            params=p64,
                            max_stream_tokens=small_spec.L + 8,
                            eval_windows=len(Xte),
                        )
                        if arch == "alibi_rmsnorm_swiglu":
                            payload["DHG"] = np.asarray(
                                float(swiglu_hidden_dim(small_spec.DH)), dtype=np.float64
                            )
                        sel_file = td_p / f"{model_name}_{arch}.sel"
                        in_npz = td_p / f"{model_name}_{arch}_in.npz"
                        out_npz = td_p / f"{model_name}_{arch}_out.npz"
                        sel_file.write_text(render_sel_variant(model_name, arch), encoding="utf-8")
                        np.savez(in_npz, **payload)

                        # Pass parameter bindings into evaluate targets via 0-step sgd(0.0, 1)
                        proc = subprocess.run(
                            [
                                str(exe),
                                "run",
                                str(sel_file),
                                "fit",
                                *eval_tgts,
                                "--data",
                                str(in_npz),
                                "--via",
                                "fit via sgd(0.0, 1) batch 2 measure 2",
                                "--backend",
                                "cpu",
                                "--out",
                                str(out_npz),
                            ],
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(
                            proc.returncode, 0, f"{model_name}:{arch} failed:\n{proc.stderr}"
                        )
                        with np.load(out_npz, allow_pickle=False) as z:
                            s2m_full = float(np.asarray(z["loss"]).reshape(-1)[0])
                            s2m_tail = float(np.asarray(z["tail_loss"]).reshape(-1)[0])

                        tok_clen = clen if model_name == "bpe" else None
                        np_full = char_loss_variant_numpy(
                            p64, Xte, Yte, arch=arch, nl=small_spec.NL,
                            token_char_lengths=tok_clen, start_pos=0,
                        )
                        np_tail = char_loss_variant_numpy(
                            p64, Xte, Yte, arch=arch, nl=small_spec.NL,
                            token_char_lengths=tok_clen, start_pos=small_spec.L2,
                        )
                        self.assertAlmostEqual(
                            s2m_full, np_full, places=10, msg=f"full loss mismatch on {model_name}:{arch}"
                        )
                        self.assertAlmostEqual(
                            s2m_tail, np_tail, places=10, msg=f"tail loss mismatch on {model_name}:{arch}"
                        )

    def test_sel2metal_chunked_and_resumed_adam_bit_exact_parity(self):
        from bigbabytalk.metal import has_sel2metal

        if not has_sel2metal():
            self.skipTest("sibling sel2metal binary not built")

        small_spec = replace(
            get_rung("tiny"),
            L=12, DM=16, DK=4, NH=2, DH=32, NL=2,
            lr=1e-3, batch=4, warmup_steps=2, target_chars=12 * 4 * 6 * 3,
        )
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            corpus_file = td_path / "stories.txt"
            corpus_file.write_text(
                "\n\n".join(
                    f"Once upon a time, little badger {i} strolled down the mossy woodland path."
                    for i in range(60)
                ),
                encoding="utf-8",
            )
            for m_name, bpe_v in (("char", 256), ("bpe", 280)):
                shards = prepare_sharded_corpus(
                    corpus_file,
                    td_path / f"shards_{m_name}",
                    hold_chars=240,
                    excluded_hashes=set(),
                    tokenizer=m_name,
                    bpe_vocab_size=bpe_v,
                )
                # 1. Single unchunked 6-step run
                unchunked = train_rung(
                    small_spec,
                    shards,
                    model=m_name,
                    ckpt_dir=td_path / f"{m_name}_unchunked",
                    max_steps=6,
                    schedule_steps=6,
                    eval_every=6,
                    ckpt_every=6,
                    eval_windows=6,
                    seed=13,
                    backend="sel2metal-cpu",
                    resume=False,
                    verbose=False,
                )
                # 2. Multi-chunk 6-step run (3 chunks of 2 steps)
                chunked = train_rung(
                    small_spec,
                    shards,
                    model=m_name,
                    ckpt_dir=td_path / f"{m_name}_chunked",
                    max_steps=6,
                    schedule_steps=6,
                    eval_every=2,
                    ckpt_every=6,
                    eval_windows=6,
                    seed=13,
                    backend="sel2metal-cpu",
                    resume=False,
                    verbose=False,
                )
                # 3. Interrupted at step 4 and resumed from checkpoint to step 6
                _ = train_rung(
                    small_spec,
                    shards,
                    model=m_name,
                    ckpt_dir=td_path / f"{m_name}_resumed",
                    max_steps=4,
                    schedule_steps=6,
                    eval_every=2,
                    ckpt_every=2,
                    eval_windows=6,
                    seed=13,
                    backend="sel2metal-cpu",
                    resume=False,
                    verbose=False,
                )
                ckpt_mid = load_checkpoint(td_path / f"{m_name}_resumed")
                self.assertEqual(ckpt_mid.step, 4)
                self.assertEqual(set(ckpt_mid.opt_m), set(unchunked.params))
                self.assertEqual(set(ckpt_mid.opt_v), set(unchunked.params))
                self.assertTrue(
                    any(float(np.max(np.abs(v))) > 0.0 for v in ckpt_mid.opt_m.values()),
                    f"Expected non-zero saved Adam first moments in {m_name} checkpoint",
                )

                resumed = train_rung(
                    small_spec,
                    shards,
                    model=m_name,
                    ckpt_dir=td_path / f"{m_name}_resumed",
                    max_steps=6,
                    schedule_steps=6,
                    eval_every=2,
                    ckpt_every=2,
                    eval_windows=6,
                    seed=13,
                    backend="sel2metal-cpu",
                    resume=True,
                    verbose=False,
                )

                self.assertEqual(unchunked.weights_sha256, chunked.weights_sha256)
                self.assertEqual(unchunked.weights_sha256, resumed.weights_sha256)
                self.assertAlmostEqual(
                    unchunked.history[-1]["tail_loss"],
                    chunked.history[-1]["tail_loss"],
                    places=12,
                )
                self.assertAlmostEqual(
                    unchunked.history[-1]["tail_loss"],
                    resumed.history[-1]["tail_loss"],
                    places=12,
                )
                for k in unchunked.params:
                    np.testing.assert_allclose(
                        unchunked.params[k], chunked.params[k], atol=1e-12, rtol=1e-12
                    )
                    np.testing.assert_allclose(
                        unchunked.params[k], resumed.params[k], atol=1e-12, rtol=1e-12
                    )

                ckpt_unchunked = load_checkpoint(td_path / f"{m_name}_unchunked")
                ckpt_resumed = load_checkpoint(td_path / f"{m_name}_resumed")
                for k in unchunked.params:
                    np.testing.assert_allclose(
                        ckpt_unchunked.opt_m[k], ckpt_resumed.opt_m[k], atol=1e-12, rtol=1e-12
                    )
                    np.testing.assert_allclose(
                        ckpt_unchunked.opt_v[k], ckpt_resumed.opt_v[k], atol=1e-12, rtol=1e-12
                    )

    def test_streaming_corpus_sharder_matches_in_memory(self) -> None:
        from bigbabytalk.corpus import _prepare_sharded_corpus_streaming

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            raw = td_p / "stories.txt"
            stories = [
                f"Once upon a time story {i} had a cat and a dog playing under a palm \U0001f334 in the sun."
                for i in range(60)
            ]
            raw.write_text("\n\n".join(stories), encoding="utf-8")
            c_mem = prepare_sharded_corpus(
                raw, td_p / "c_mem", hold_chars=600, excluded_hashes=set(), tokenizer="char"
            )
            c_str = _prepare_sharded_corpus_streaming(
                [raw], td_p / "c_str", 600, set(), tok_mode="char", bpe_vocab_size=300
            )
            self.assertEqual(c_mem.train_chars, c_str.train_chars)
            self.assertEqual(c_mem.hold_chars, c_str.hold_chars)
            self.assertEqual(c_mem.train_bin.read_bytes(), c_str.train_bin.read_bytes())
            self.assertEqual(c_mem.hold_bin.read_bytes(), c_str.hold_bin.read_bytes())

            b_mem = prepare_sharded_corpus(
                raw,
                td_p / "b_mem",
                hold_chars=600,
                excluded_hashes=set(),
                tokenizer="bpe",
                bpe_vocab_size=300,
            )
            b_str = _prepare_sharded_corpus_streaming(
                [raw], td_p / "b_str", 600, set(), tok_mode="bpe", bpe_vocab_size=300
            )
            self.assertEqual(b_mem.train_chars, b_str.train_chars)
            self.assertEqual(b_mem.hold_chars, b_str.hold_chars)
            self.assertEqual(b_mem.hold_char_bin.read_bytes(), b_str.hold_char_bin.read_bytes())

    def test_prototyping_summary_plot_and_merge(self) -> None:
        import json
        import re
        from experiments import plot_prototyping, plot_results_gallery

        proto_doc = (PKG_ROOT / "results" / "prototyping" / "README.md").read_text(encoding="utf-8")
        self.assertIn("Preliminary: Algorithmic Prototyping in Selection Calculus", proto_doc)
        self.assertTrue((PKG_ROOT / "results" / "prototyping" / "prototyping.png").exists())
        self.assertTrue((PKG_ROOT / "results" / "ladder" / "a2_prelim.png").exists())

        # Verify all relative markdown links and <img src="..."> targets across the results/ gallery
        md_files = [
            PKG_ROOT / "README.md",
            PKG_ROOT / "results" / "README.md",
            *sorted((PKG_ROOT / "results").glob("*/README.md")),
        ]
        link_re = re.compile(r'\[[^\]]*\]\(([^)]+)\)|src="([^"]+)"|href="([^"]+)"')
        for md_p in md_files:
            txt = md_p.read_text(encoding="utf-8")
            for m in link_re.finditer(txt):
                raw = next(g for g in m.groups() if g is not None)
                if raw.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel_path = raw.split("#", 1)[0]
                if not rel_path:
                    continue
                resolved = (md_p.parent / rel_path).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f"Broken gallery link {raw!r} in {md_p.relative_to(PKG_ROOT)} -> {resolved}",
                )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            a2_png = plot_results_gallery.render_ladder_a2_prelim_figure(td_path / "a2_prelim.png")
            self.assertTrue(a2_png.exists())
            self.assertGreater(a2_png.stat().st_size, 25_000)

            out_png = td_path / "prelim.png"
            mock_json = td_path / "summary.json"
            mock_json.write_text(
                json.dumps(
                    {
                        "aggregated": [
                            {
                                "id": "r2_05_alibi_relu_wsd3_lr8e3",
                                "n_seeds": 3,
                                "full_hold_tail_mean": 1.0785,
                                "full_hold_tail_std": 0.0021,
                            },
                            {
                                "id": "r2_06_alibi_relu2_wsd3_lr8e3",
                                "n_seeds": 3,
                                "full_hold_tail_mean": 1.0662,
                                "full_hold_tail_std": 0.0018,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rc = plot_prototyping.main(["--round2", str(mock_json), "--out", str(out_png)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_png.exists())
            self.assertGreater(out_png.stat().st_size, 25_000)

    def test_chat_kv_cache_parity_and_sft_synthesis(self) -> None:
        from bigbabytalk.chat import (
            ALiBiSwiGLUDecoder,
            _has_native_chat_turns,
            forward_r2_08_numpy,
            init_r2_08_params,
            render_r2_08_sel,
            wsd3_phase_and_lr,
        )
        from experiments.sweep_sel2metal import forward_variant_numpy, render_sel_variant

        # 1. Exact .sel source parity with Round-2 #1 variant r2_08 (alibi_rmsnorm_swiglu)
        self.assertEqual(render_r2_08_sel("bpe"), render_sel_variant("bpe", "alibi_rmsnorm_swiglu"))

        # 2. Exact float64 parity (< 1e-11) between full-window forward pass and incremental KV-cache decoding
        small_spec = replace(get_rung("tiny"), L=16, DM=16, DK=4, NH=4, DH=24, NL=2)
        vocab_sz = 48
        params = init_r2_08_params(small_spec, vocab_sz, seed=29)
        rng = np.random.default_rng(77)
        seq = rng.integers(0, vocab_sz, size=(small_spec.L,), dtype=np.int32)

        full_logits_a = forward_r2_08_numpy(params, seq, nl=small_spec.NL, dtype=np.float64)
        full_logits_b = forward_variant_numpy(
            params, seq, arch="alibi_rmsnorm_swiglu", nl=small_spec.NL
        )
        np.testing.assert_allclose(full_logits_a, full_logits_b, atol=1e-12, rtol=1e-12)

        dec = ALiBiSwiGLUDecoder(params, max_seq=32, dtype=np.float64)
        prefill_len = 6
        logits_at_5 = dec.prefill(seq[:prefill_len])
        np.testing.assert_allclose(logits_at_5, full_logits_a[prefill_len - 1], atol=1e-11, rtol=1e-11)
        for pos in range(prefill_len, small_spec.L):
            step_logits = dec.step_token(int(seq[pos]))
            np.testing.assert_allclose(
                step_logits, full_logits_a[pos], atol=1e-11, rtol=1e-11,
                err_msg=f"KV-cache mismatch at token index {pos}",
            )

        # 3. Native dialogue detection & WSD-3 schedule transitions (chat vs pure prose)
        self.assertFalse(_has_native_chat_turns("Once upon a time, there was a brave little frog."))
        self.assertTrue(_has_native_chat_turns("User: Why does ice float?\nBaby: Ice is less dense than liquid water."))

        p0, s0, lr0 = wsd3_phase_and_lr(0.01, 3e-3, has_chat_sft=True)
        p1, s1, lr1 = wsd3_phase_and_lr(0.30, 3e-3, has_chat_sft=True)
        p2, s2, lr2 = wsd3_phase_and_lr(0.72, 3e-3, has_chat_sft=True)
        p3, s3, lr3 = wsd3_phase_and_lr(0.95, 3e-3, has_chat_sft=True)
        p3_raw, s3_raw, lr3_raw = wsd3_phase_and_lr(0.95, 3e-3, has_chat_sft=False)
        self.assertEqual((p0, s0), ("pretrain", "P1-warmup"))
        self.assertEqual((p1, s1, lr1), ("pretrain", "P1-peak", 3e-3))
        self.assertEqual((p2, s2), ("pretrain", "P1-cool"))
        self.assertEqual((p3, s3), ("chat_sft", "P2-chat-sft"))
        self.assertEqual((p3_raw, s3_raw, lr3_raw), ("pretrain", "P1-cosine", lr3))
        self.assertLess(lr0, lr1)
        self.assertLess(lr2, lr1)
        self.assertLess(lr3, lr2)

    def test_chat_train_and_repl_end_to_end(self) -> None:
        import io
        from bigbabytalk.chat import load_chat_bundle, run_chat_repl, train_r2_08_for_chat
        from bigbabytalk.metal import has_sel2metal

        backend = "cpu" if has_sel2metal() else "auto"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            corpus_p = td_p / "mini_stories.txt"
            stories = [
                (
                    f"Once upon a time, a friendly puppy named Max-{i % 7} played in the sunny park with Lily. "
                    f"Max found a bright yellow ball near the big oak tree. "
                    f"Lily threw the ball and Max brought it right back wagging his tail. "
                    f"They laughed and shared a sweet cookie before walking home."
                )
                for i in range(60)
            ]
            corpus_p.write_text("\n\n".join(stories), encoding="utf-8")

            summary, ws, spec, params = train_r2_08_for_chat(
                preset_name="tiny",
                max_steps=6,
                ckpt_dir=td_p / "ckpt",
                work_dir=td_p / "work",
                explicit_input=corpus_p,
                backend=backend,
                vocab_override=288,
                context_override=24,
                batch_override=4,
                eval_windows=6,
                sample_every_chunks=0,
                resume=False,
                seed=5,
            )
            self.assertEqual(summary.step, 6)
            self.assertFalse(ws.has_chat_sft)
            self.assertIsNone(ws.chat_train_bin)
            self.assertTrue((td_p / "ckpt" / "bpe.json").exists())
            self.assertTrue((td_p / "ckpt" / "bpe_alibi_rmsnorm_swiglu.sel").exists())
            self.assertTrue((td_p / "ckpt" / "summary.json").exists())
            self.assertTrue(np.isfinite(summary.test_tail_nats_per_char))

            loaded_p, loaded_bpe, meta = load_chat_bundle(td_p / "ckpt")
            self.assertEqual(meta["step"], 6)
            self.assertFalse(meta["has_chat_sft"])
            self.assertEqual(loaded_bpe.vocab_size, ws.bpe.vocab_size)
            for k in params:
                np.testing.assert_allclose(params[k], loaded_p[k], atol=1e-6, rtol=1e-6)

            # Plain story checkpoint opens in raw completion mode (`Prompt >`), with `/chat` optional
            fake_in = io.StringIO(
                "/temp 0.65\nOnce upon a time,\n/chat\nHi!\n/raw\n/reset\n/quit\n"
            )
            fake_out = io.StringIO()
            run_chat_repl(
                loaded_p,
                loaded_bpe,
                context_tokens=spec.L,
                meta=meta,
                max_new_tokens=12,
                in_stream=fake_in,
                out_stream=fake_out,
            )
            transcript = fake_out.getvalue()
            self.assertIn("Baby REPL (r2_08: ALiBi + RMSNorm + SwiGLU", transcript)
            self.assertIn("mode: raw completion", transcript)
            self.assertIn("Prompt > ", transcript)
            self.assertIn("[temperature = 0.65]", transcript)
            self.assertIn("[mode = chat (User:/Baby:)]", transcript)
            self.assertIn("Baby > ", transcript)
            self.assertIn("[mode = raw completion]", transcript)
            self.assertIn("[chat history cleared]", transcript)
            self.assertIn("Bye!", transcript)

    def test_large_corpus_streaming_and_fetch_script(self) -> None:
        from bigbabytalk.chat import (
            CORPUS_TIERS,
            TINYSTORIES_TRAIN_EXPECTED_BYTES,
            TINYSTORIES_TRAIN_SHA256,
            _iter_clean_stories_streaming,
            _resolve_shards_subdir,
            normalize_corpus_tier,
        )
        from bigbabytalk.corpus import story_sha256
        from experiments import fetch_tinystories, train_and_chat

        self.assertEqual(normalize_corpus_tier("full"), "train")
        self.assertEqual(normalize_corpus_tier("train"), "train")
        self.assertEqual(normalize_corpus_tier("valid"), "valid")
        self.assertEqual(CORPUS_TIERS["train"]["sha256"], TINYSTORIES_TRAIN_SHA256)
        self.assertEqual(CORPUS_TIERS["train"]["bytes"], TINYSTORIES_TRAIN_EXPECTED_BYTES)

        base_work = Path("/tmp/mock_work")
        self.assertEqual(
            _resolve_shards_subdir(base_work, vocab_size=1024, corpus_tier="valid", max_mb=None, explicit_input=None),
            base_work / "shards_v1024",
        )
        self.assertEqual(
            _resolve_shards_subdir(base_work, vocab_size=1024, corpus_tier="train", max_mb=None, explicit_input=None),
            base_work / "shards_train_v1024",
        )
        self.assertEqual(
            _resolve_shards_subdir(base_work, vocab_size=1024, corpus_tier="train", max_mb=400.0, explicit_input=None),
            base_work / "shards_train_400mb_v1024",
        )
        self.assertEqual(
            train_and_chat.resolve_default_ckpt(None, "full").name,
            "chat_r2_08_train",
        )
        self.assertEqual(
            train_and_chat.resolve_default_ckpt(None, "valid").name,
            "chat_r2_08",
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            eot_file = td_p / "stream_stories.txt"
            raw_stories = [
                f"Once upon a time, little squirrel {k} gathered shiny acorns in the sunny meadow and shared them."
                for k in range(80)
            ]
            eot_file.write_text("\n<|endoftext|>\n".join(raw_stories) + "\n<|endoftext|>\n", encoding="utf-8")
            leak_set = {story_sha256(raw_stories[3]), story_sha256(raw_stories[11])}

            streamed_all = list(
                _iter_clean_stories_streaming(eot_file, leak_set, max_bytes=None, chunk_bytes=257)
            )
            self.assertEqual(streamed_all.count(None), 2)
            kept_all = [s for s in streamed_all if s is not None]
            self.assertEqual(len(kept_all), 78)

            # Truncating mid-story via max_bytes drops any incomplete trailing fragment cleanly
            cap_bytes = len(("\n<|endoftext|>\n".join(raw_stories[:20])).encode("utf-8")) + 25
            streamed_cap = [
                s for s in _iter_clean_stories_streaming(eot_file, set(), max_bytes=cap_bytes, chunk_bytes=199)
                if s is not None
            ]
            self.assertEqual(streamed_cap, raw_stories[:20])

            # Offline end-to-end check of experiments/fetch_tinystories.py (--input + --ladder-shards)
            rc = fetch_tinystories.main(
                [
                    "--input",
                    str(eot_file),
                    "--vocab-size",
                    "300",
                    "--work-dir",
                    str(td_p / "chat_work"),
                    "--ladder-shards",
                    str(td_p / "ladder_shards"),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((td_p / "ladder_shards" / "corpus.meta.json").exists())

    def test_provenance_exact_matches_and_repl_trace(self) -> None:
        import io
        from bigbabytalk.bpe import BPETokenizer
        from bigbabytalk.chat import CHAT_PRESETS, init_r2_08_params, run_chat_repl
        from bigbabytalk.provenance import (
            exact_max_matches,
            format_provenance_markdown,
            trace_text_provenance,
        )

        corpus = (
            "One day, a little girl named Sue found a big, red lollipop. "
            "The dog found a big, round ball in the yard. "
            "Mia liked to play with the ball in her yard."
        )
        reply = (
            "One day, a little girl named Sue found a big, round ball. "
            "She wanted to play with the ball in her yard. Zyx!"
        )
        max_at, _ = exact_max_matches(reply, corpus)

        # Cross-check every index against brute-force longest prefix
        for idx in range(len(reply)):
            brute = 0
            for ln in range(1, len(reply) - idx + 1):
                if reply[idx : idx + ln] in corpus:
                    brute = ln
                else:
                    break
            self.assertEqual(max_at[idx], brute, f"mismatch at idx={idx}")

        rep = trace_text_provenance(reply, corpus)
        self.assertEqual(rep.lcs_length, 47)
        self.assertEqual(rep.lcs_text, "One day, a little girl named Sue found a big, r")
        self.assertEqual("".join(f.text for f in rep.factors), reply)
        md = format_provenance_markdown(rep, underline_min=20, bold_min=48)
        self.assertIn("<ins>One day, a little girl named Sue found a big, r</ins>", md)
        self.assertIn("**∣**", md)

        # Verify /trace slash command inside run_chat_repl
        bpe = BPETokenizer.train(corpus * 4, vocab_size=280)
        spec = CHAT_PRESETS["tiny"].to_rung_spec()
        params = init_r2_08_params(spec, bpe.vocab_size, seed=0)
        inp = io.StringIO("Hi!\n/trace\n/quit\n")
        out = io.StringIO()
        run_chat_repl(
            params,
            bpe,
            context_tokens=spec.L,
            max_new_tokens=16,
            train_corpus=corpus,
            in_stream=inp,
            out_stream=out,
        )
        transcript = out.getvalue()
        self.assertIn("[trace] len=", transcript)
        self.assertIn("greedy verbatim factors", transcript)

    def test_license_clean_instruct_corpora_offline(self) -> None:
        import bz2
        import gzip
        import json
        import os
        from bigbabytalk.chat import prepare_chat_workspace
        from bigbabytalk.instruct_corpora import (
            OASST2_FILENAME,
            clean_simplewiki_wikitext,
            iter_simplewiki_articles_bz2,
            parse_dolly_jsonl,
            parse_oasst2_trees_gz,
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cache_dir = td_p / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            oasst_gz = cache_dir / OASST2_FILENAME

            trees = []
            for idx in range(24):
                trees.append(
                    {
                        "message_tree_id": f"tree_{idx:03d}",
                        "prompt": {
                            "message_id": f"p_{idx}",
                            "role": "prompter",
                            "lang": "en",
                            "deleted": False,
                            "synthetic": False,
                            "review_result": True,
                            "text": f"Why does ice float on liquid water in experiment {idx}?",
                            "replies": [
                                {
                                    "message_id": f"a_{idx}_0",
                                    "role": "assistant",
                                    "lang": "en",
                                    "rank": 0,
                                    "deleted": False,
                                    "synthetic": False,
                                    "review_result": True,
                                    "text": (
                                        f"Ice forms a hydrogen-bonded crystal lattice that is less dense than "
                                        f"liquid water, so buoyancy pushes block {idx} upward."
                                    ),
                                    "replies": [],
                                },
                                {
                                    "message_id": f"a_{idx}_syn",
                                    "role": "assistant",
                                    "lang": "en",
                                    "rank": 1,
                                    "deleted": False,
                                    "synthetic": True,
                                    "review_result": True,
                                    "text": "SYNTHETIC_SHOULD_BE_DROPPED",
                                    "replies": [],
                                },
                            ],
                        },
                    }
                )

            with gzip.open(oasst_gz, "wt", encoding="utf-8") as gz_f:
                for tr in trees:
                    gz_f.write(json.dumps(tr) + "\n")

            parsed = parse_oasst2_trees_gz(oasst_gz, lang="en")
            self.assertEqual(len(parsed), 24)
            for b in parsed:
                self.assertNotIn("SYNTHETIC_SHOULD_BE_DROPPED", b.primary_dialogue)
                for ex in b.extra_dialogues:
                    self.assertNotIn("SYNTHETIC_SHOULD_BE_DROPPED", ex)

            # Verify Dolly-15k reading-comprehension formatting
            dolly_p = td_p / "dolly.jsonl"
            dolly_p.write_text(
                json.dumps(
                    {
                        "instruction": "Which planet is closer to the Sun?",
                        "context": "Mercury orbits at 0.39 AU while Mars orbits at 1.52 AU.",
                        "response": "Mercury is closer to the Sun than Mars.",
                        "category": "closed_qa",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            d_blocks = parse_dolly_jsonl(dolly_p)
            self.assertEqual(len(d_blocks), 1)
            self.assertIn("Context: Mercury orbits", d_blocks[0])
            self.assertIn("Question: Which planet", d_blocks[0])

            # Verify SimpleWiki .xml.bz2 streaming wikitext cleaner
            wiki_xml = (
                "<mediawiki><page><title>Gravity</title><ns>0</ns><revision><text>"
                "{{Infobox science|field=Physics}} '''Gravity''' is a natural [[Force|force]] that pulls objects "
                "with [[mass]] toward one another. On [[Earth]], gravity gives weight to physical objects and "
                "causes the [[Moon]] to stay in orbit around the planet every month. "
                "== References ==\n* ref"
                "</text></revision></page>"
                "<page><title>RedirectPage</title><ns>0</ns><redirect title='Gravity'/>"
                "<revision><text>#REDIRECT [[Gravity]]</text></revision></page></mediawiki>"
            )
            wiki_bz2 = td_p / "simplewiki.xml.bz2"
            with bz2.open(wiki_bz2, "wb") as bf:
                bf.write(wiki_xml.encode("utf-8"))
            arts = list(iter_simplewiki_articles_bz2(wiki_bz2))
            self.assertEqual(len(arts), 1)
            self.assertIn("Gravity\nGravity is a natural force", arts[0])
            self.assertNotIn("{{", arts[0])
            self.assertNotIn("[[", arts[0])
            self.assertIsNone(clean_simplewiki_wikitext("Stub", "#REDIRECT [[Other]]"))

            # Verify end-to-end prepare_chat_workspace(--corpus oasst2) records Apache-2.0 metadata
            prev_env = os.environ.get("SEL_DATA_DIR")
            os.environ["SEL_DATA_DIR"] = str(cache_dir)
            try:
                ws = prepare_chat_workspace(
                    work_dir=td_p / "work",
                    vocab_size=300,
                    corpus_tier="oasst2",
                    seed=0,
                )
            finally:
                if prev_env is None:
                    os.environ.pop("SEL_DATA_DIR", None)
                else:
                    os.environ["SEL_DATA_DIR"] = prev_env

            meta = json.loads((ws.work_dir / "workspace.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["license"], "Apache-2.0")
            self.assertTrue(meta["human_authored"])
            self.assertFalse(meta["llm_distilled"])

    def test_high_capacity_presets_and_sel2metal_ram_safety_guardrails(self) -> None:
        from bigbabytalk.chat import (
            CHAT_PRESETS,
            SEL2METAL_NPZ_MAX_PARAMS,
            _Sel2MetalChunkRunner,
            clamp_spec_for_sel2metal_safety,
            estimate_sel2metal_memory_gb,
            init_r2_08_params,
            r2_08_param_count,
            sel2metal_gpu_eval_windows,
        )

        # 1. Exact parameter counts for large -> max presets
        expected_counts = {
            "large": 4_201_816,
            "xlarge": 12_204_288,
            "xxlarge": 29_381_968,
            "ultra": 54_441_820,
            "max": 70_036_224,
        }
        for name, exp_n in expected_counts.items():
            p = CHAT_PRESETS[name]
            self.assertEqual(r2_08_param_count(p.to_rung_spec(), p.vocab_size), exp_n, name)

        # 2. 96 GiB Mac Studio (`103,079,215,104` bytes) comfortably fits `max` (70.04M) under 55% RAM cap
        ram_96_gib = 96 * (1024 ** 3)
        max_preset = CHAT_PRESETS["max"]
        max_spec = max_preset.to_rung_spec()
        clamped_spec, est, notes = clamp_spec_for_sel2metal_safety(
            max_spec,
            max_preset.vocab_size,
            eval_windows=96,
            precision="metal-f32",
            max_ram_fraction=0.55,
            system_ram_bytes=ram_96_gib,
        )
        self.assertEqual(clamped_spec.batch, 16)
        self.assertEqual(notes, [])
        self.assertEqual(int(est["eval_windows_gpu"]), 16)
        self.assertGreater(est["peak_gb"], 44.0)
        self.assertLess(est["peak_gb"], 50.0)
        self.assertLess(est["eval_mtl_gb"], est["fit_mtl_gb"] * 0.5)

        # 3. Over-large batch on 96 GiB (`batch=32` on 70M -> ~89 GB) auto-clamps batch down safely
        over_spec = replace(max_spec, batch=32)
        safe_spec, safe_est, safe_notes = clamp_spec_for_sel2metal_safety(
            over_spec,
            max_preset.vocab_size,
            eval_windows=96,
            precision="metal-f32",
            max_ram_fraction=0.55,
            system_ram_bytes=ram_96_gib,
        )
        self.assertLess(safe_spec.batch, 32)
        self.assertGreaterEqual(safe_spec.batch, 16)
        self.assertLessEqual(safe_est["peak_gb"], safe_est["budget_gb"])
        self.assertEqual(len(safe_notes), 1)
        self.assertIn("auto-clamped batch", safe_notes[0])

        # 4. Simulated 16 GiB laptop refuses `max` cleanly with MemoryError before allocating Metal buffers
        ram_16_gib = 16 * (1024 ** 3)
        with self.assertRaises(MemoryError):
            clamp_spec_for_sel2metal_safety(
                max_spec,
                max_preset.vocab_size,
                eval_windows=96,
                precision="metal-f32",
                max_ram_fraction=0.55,
                system_ram_bytes=ram_16_gib,
            )

        # 5. >150M parameter config trips 32-bit .npz uint32 safety check cleanly
        too_many_params_spec = replace(max_spec, DM=1280, DH=5120, NL=12)
        self.assertGreater(
            r2_08_param_count(too_many_params_spec, 4096),
            SEL2METAL_NPZ_MAX_PARAMS,
        )
        with self.assertRaises(ValueError):
            clamp_spec_for_sel2metal_safety(
                too_many_params_spec,
                4096,
                system_ram_bytes=ram_96_gib,
            )

        # 6. _Sel2MetalChunkRunner caps X_val windows on >=10M models and uses float32 state under metal-f32
        self.assertEqual(sel2metal_gpu_eval_windows(4_201_816, 32, 96), 96)
        self.assertEqual(sel2metal_gpu_eval_windows(70_036_224, 16, 96), 16)
        xl = CHAT_PRESETS["xlarge"]
        xl_spec = xl.to_rung_spec()
        xl_params = init_r2_08_params(xl_spec, xl.vocab_size, seed=0)
        X96 = np.zeros((96, xl_spec.L), dtype=np.int32)
        Y96 = np.zeros((96, xl_spec.L), dtype=np.int32)
        runner = _Sel2MetalChunkRunner(
            exe=Path("/bin/echo"),
            s2m_backend="metal-f32",
            sel_path=Path("/tmp/dummy.sel"),
            spec=replace(xl_spec, batch=16),
            vocab_size=xl.vocab_size,
            clen=np.ones((xl.vocab_size,), dtype=np.float64),
            X_val=X96,
            Y_val=Y96,
            params=xl_params,
            opt_m={},
            opt_v={},
            cur_step=0,
            seed=0,
        )
        self.assertEqual(len(runner.X_val), 16)
        self.assertEqual(runner.state_dtype, np.float32)
        self.assertEqual(next(iter(runner.params.values())).dtype, np.float32)

    def test_ctrl_c_child_sigint_saves_checkpoint_and_returns_cleanly(self) -> None:
        import signal
        import subprocess
        from unittest import mock
        from bigbabytalk.chat import (
            CHAT_PRESETS,
            _ChunkInterrupted,
            _Sel2MetalChunkRunner,
            init_r2_08_params,
            load_chat_bundle,
            train_r2_08_for_chat,
        )

        # 1. Both POSIX -SIGINT (-2) and shell 128+SIGINT (130) raise _ChunkInterrupted
        tiny = CHAT_PRESETS["tiny"]
        t_spec = tiny.to_rung_spec()
        t_params = init_r2_08_params(t_spec, tiny.vocab_size, seed=0)
        X4 = np.zeros((4, t_spec.L), dtype=np.int32)
        Y4 = np.zeros((4, t_spec.L), dtype=np.int32)
        runner = _Sel2MetalChunkRunner(
            exe=Path("/bin/echo"),
            s2m_backend="cpu",
            sel_path=Path("/tmp/dummy.sel"),
            spec=replace(t_spec, batch=4),
            vocab_size=tiny.vocab_size,
            clen=np.ones((tiny.vocab_size,), dtype=np.float64),
            X_val=X4,
            Y_val=Y4,
            params=t_params,
            opt_m={},
            opt_v={},
            cur_step=5,
            seed=0,
        )
        stream = np.zeros((t_spec.L * 8,), dtype=np.uint16)
        sigint_num = int(signal.SIGINT)
        for rc in (-sigint_num, 128 + sigint_num):
            fake_proc = subprocess.CompletedProcess(args=["sel2metal"], returncode=rc, stdout="", stderr="")
            with mock.patch("subprocess.run", return_value=fake_proc):
                with self.assertRaises(_ChunkInterrupted):
                    runner.run_chunk(stream, steps=4, lr=1e-3)
            # Committed step and weights remain intact when child chunk is interrupted
            self.assertEqual(runner.cur_step, 5)

        # 2. End-to-end train_r2_08_for_chat catches _ChunkInterrupted, evaluates last committed
        #    checkpoint cleanly, and returns summary.interrupted == True ready for Baby REPL.
        #    Use a portable temp stub executable so Linux CI (without sel2metal compiled) exercises
        #    the exact _Sel2MetalChunkRunner handoff path deterministically.
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_exe = td_p / "fake_sel2metal"
            fake_exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_exe.chmod(0o755)
            corpus_p = td_p / "stories.txt"
            corpus_p.write_text(
                "\n\n".join(
                    f"Once upon a time, little turtle {i} paddled across the quiet blue pond in the morning sun."
                    for i in range(60)
                ),
                encoding="utf-8",
            )
            with (
                mock.patch("bigbabytalk.chat.sel2metal_info", return_value={"gpu": "no (mocked)"}),
                mock.patch.object(_Sel2MetalChunkRunner, "run_chunk", side_effect=_ChunkInterrupted()),
            ):
                summary, _, _, _ = train_r2_08_for_chat(
                    preset_name="tiny",
                    max_steps=8,
                    ckpt_dir=td_p / "ckpt_int",
                    work_dir=td_p / "work_int",
                    explicit_input=corpus_p,
                    backend="sel2metal-cpu",
                    sel2metal_bin=str(fake_exe),
                    vocab_override=288,
                    context_override=24,
                    batch_override=4,
                    eval_windows=4,
                    sample_every_chunks=0,
                    resume=False,
                    seed=3,
                )
            self.assertTrue(summary.interrupted)
            self.assertEqual(summary.step, 0)
            self.assertTrue(np.isfinite(summary.test_tail_nats_per_char))
            loaded_p, _, meta = load_chat_bundle(td_p / "ckpt_int")
            self.assertEqual(meta["step"], 0)
            self.assertGreater(len(loaded_p), 0)

    def test_strict_causality_future_perturbation_all_models_and_kv_decoder(self) -> None:
        """Phase 1 causality gate: mutating tokens after position `i` (`j > i`) must leave
        logits and token NLLs at positions `0..i` unchanged (`< 1e-12` in float64) across
        every model (`char.sel`, `bpe.sel`, `taught.sel`, all 12 `sweep_sel2metal` variants
        including `r2_08`, `grpo.sel`) and the KV-cached `ALiBiSwiGLUDecoder`. A planted
        transposed causal mask must fail the check (`max_diff > 1e-2`).
        """
        import math
        from bigbabytalk.chat import ALiBiSwiGLUDecoder, forward_r2_08_numpy, init_r2_08_params
        from bigbabytalk.grpo import token_nll_r2_08_numpy
        from bigbabytalk.metal import TAUGHT_L, init_taught_params_numpy, taught_forward_numpy
        from experiments.sweep_sel2metal import ALL_ARCHS, forward_variant_numpy, make_initial_params

        rng = np.random.default_rng(20261222)
        small_spec = replace(get_rung("tiny"), L=12, DM=16, DK=4, NH=2, DH=24, NL=2)
        vocab_sz = 48
        pivot = small_spec.L // 2 - 1  # position i = 5; mutate all j in 6..11

        X_base = rng.integers(0, vocab_sz, size=(3, small_spec.L), dtype=np.int32)
        X_mut = X_base.copy()
        X_mut[:, pivot + 1 :] = (X_mut[:, pivot + 1 :] + 7) % vocab_sz
        self.assertFalse(np.array_equal(X_base[:, pivot + 1 :], X_mut[:, pivot + 1 :]))

        # 1. Baseline char.sel / bpe.sel (`reference.forward_batch`)
        p_ref = reference.init_params_numpy(small_spec, vocab_sz, seed=17)
        logits_ref_a = reference.forward_batch(p_ref, X_base)
        logits_ref_b = reference.forward_batch(p_ref, X_mut)
        np.testing.assert_allclose(
            logits_ref_a[:, : pivot + 1, :],
            logits_ref_b[:, : pivot + 1, :],
            atol=1e-12,
            rtol=1e-12,
        )

        # 2. All 12 Round 1 & Round 2 `.sel` architectures (`forward_variant_numpy`)
        for arch in ALL_ARCHS:
            p_arch = make_initial_params(
                small_spec, vocab_sz, arch=arch, init_mode="res_scaled", seed=23
            )
            p_arch64 = {k: np.asarray(v, dtype=np.float64) for k, v in p_arch.items()}
            la = forward_variant_numpy(p_arch64, X_base, arch=arch, nl=small_spec.NL)
            lb = forward_variant_numpy(p_arch64, X_mut, arch=arch, nl=small_spec.NL)
            np.testing.assert_allclose(
                la[:, : pivot + 1, :],
                lb[:, : pivot + 1, :],
                atol=1e-12,
                rtol=1e-12,
                err_msg=f"Future token leakage in architecture variant {arch!r}",
            )

        # 3. `models/taught.sel` (`taught_forward_numpy`, L = TAUGHT_L = 16)
        p_taught = init_taught_params_numpy(vocab_sz, seed=29)
        Xt_a = rng.integers(0, vocab_sz, size=(3, TAUGHT_L), dtype=np.int32)
        Xt_b = Xt_a.copy()
        t_piv = TAUGHT_L // 2 - 1
        Xt_b[:, t_piv + 1 :] = (Xt_b[:, t_piv + 1 :] + 5) % vocab_sz
        np.testing.assert_allclose(
            taught_forward_numpy(p_taught, Xt_a)[:, : t_piv + 1, :],
            taught_forward_numpy(p_taught, Xt_b)[:, : t_piv + 1, :],
            atol=1e-12,
            rtol=1e-12,
        )

        # 4. `r2_08` (`forward_r2_08_numpy`), `models/grpo.sel` (`token_nll_r2_08_numpy`),
        #    and KV-cached `ALiBiSwiGLUDecoder` (`prefill` + `step_token`)
        p_r2 = init_r2_08_params(small_spec, vocab_sz, seed=31)
        p_r2_64 = {k: np.asarray(v, dtype=np.float64) for k, v in p_r2.items()}
        r2_a = forward_r2_08_numpy(p_r2_64, X_base, dtype=np.float64)
        r2_b = forward_r2_08_numpy(p_r2_64, X_mut, dtype=np.float64)
        np.testing.assert_allclose(r2_a[:, : pivot + 1, :], r2_b[:, : pivot + 1, :], atol=1e-12, rtol=1e-12)

        Y_base = rng.integers(0, vocab_sz, size=X_base.shape, dtype=np.int32)
        Y_mut = Y_base.copy()
        Y_mut[:, pivot + 1 :] = (Y_mut[:, pivot + 1 :] + 3) % vocab_sz
        nll_a = token_nll_r2_08_numpy(p_r2_64, X_base, Y_base, dtype=np.float64)
        nll_b = token_nll_r2_08_numpy(p_r2_64, X_mut, Y_mut, dtype=np.float64)
        np.testing.assert_allclose(nll_a[:, : pivot + 1], nll_b[:, : pivot + 1], atol=1e-12, rtol=1e-12)

        dec = ALiBiSwiGLUDecoder(p_r2_64, max_seq=64, dtype=np.float64)
        prefill_logits = dec.prefill(X_base[0, : pivot + 1])
        np.testing.assert_allclose(prefill_logits, r2_b[0, pivot, :], atol=1e-12, rtol=1e-12)

        dec_step = ALiBiSwiGLUDecoder(p_r2_64, max_seq=64, dtype=np.float64)
        step_logits = dec_step.prefill(X_base[0, :1])
        np.testing.assert_allclose(step_logits, r2_b[0, 0, :], atol=1e-12, rtol=1e-12)
        for idx_tok in range(1, pivot + 1):
            step_logits = dec_step.step_token(int(X_base[0, idx_tok]))
            np.testing.assert_allclose(step_logits, r2_b[0, idx_tok, :], atol=1e-12, rtol=1e-12)

        # 5. Falsifiability check: a transposed causal mask (`future.T`) MUST leak future tokens
        L = small_spec.L
        transposed_future = np.triu(np.ones((L, L), dtype=bool), 1).T[None, None, :, :]

        def _buggy_transposed_attn_logits(X_in: np.ndarray) -> np.ndarray:
            h = p_ref["embed0.Em"][X_in] + p_ref["posenc0.P"][None, :, :]
            n1, _ = reference._layernorm_fwd(h)
            q = np.einsum("hkd,bid->bhik", p_ref["attn0.Wq"], n1)
            k = np.einsum("hkd,bjd->bhjk", p_ref["attn0.Wk"], n1)
            v = np.einsum("hkd,bjd->bhjk", p_ref["attn0.Wv"], n1)
            dk = float(p_ref["attn0.Wq"].shape[1])
            scores = (np.einsum("bhik,bhjk->bhij", q, k) - 1e9 * transposed_future) / math.sqrt(dk)
            att = np.einsum("bhij,bhjk->bhik", reference.softmax(scores), v)
            return h + np.einsum("hdk,bhik->bid", p_ref["attn0.Wo"], att)

        leaked_diff = float(
            np.max(
                np.abs(
                    _buggy_transposed_attn_logits(X_base)[:, : pivot + 1, :]
                    - _buggy_transposed_attn_logits(X_mut)[:, : pivot + 1, :]
                )
            )
        )
        self.assertGreater(
            leaked_diff,
            1e-2,
            f"Planted transposed mask failed to trigger future-token leakage ({leaked_diff})",
        )

    def test_best_checkpoint_default_and_stratified_val_test_intervals(self) -> None:
        """Phase 1 checkpoint & interval hygiene:
          1. `_stratified_train_val_test_split` balances val/test document lengths across a 10x skew.
          2. `train_r2_08_for_chat` saves `best.npz`/`best.json` atomically at the lowest-val step,
             preserves `best` across later overfit chunks & `keep_last` pruning, evaluates both
             `val` and `test` symmetrically with 95% bootstrap intervals, and `load_chat_bundle`
             loads `best` by default (`prefer_best=True`) while `prefer_best=False` loads `latest`.
        """
        import json
        from unittest import mock
        from bigbabytalk.chat import (
            _Sel2MetalChunkRunner,
            _stratified_train_val_test_split,
            init_r2_08_params,
            load_chat_bundle,
            train_r2_08_for_chat,
        )
        from bigbabytalk.checkpoint import best_checkpoint_path, load_checkpoint

        # 1. Stratified whole-document split balances heavily skewed lengths
        rng = np.random.default_rng(42)
        docs = ["x" * int(100 + (i ** 2) * 15) for i in range(1, 41)]
        tr_d, va_d, te_d = _stratified_train_val_test_split(docs, len, n_val=5, n_test=5, rng=rng)
        self.assertEqual(len(tr_d), 30)
        self.assertEqual(len(va_d), 5)
        self.assertEqual(len(te_d), 5)
        va_chars = sum(len(d) for d in va_d)
        te_chars = sum(len(d) for d in te_d)
        rel_gap = abs(va_chars - te_chars) / max(1.0, 0.5 * (va_chars + te_chars))
        self.assertLess(rel_gap, 0.25)

        # 2. End-to-end best-checkpoint preservation + symmetric val/test 95% bootstrap intervals
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_exe = td_p / "fake_sel2metal"
            fake_exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_exe.chmod(0o755)

            corpus_p = td_p / "stories.txt"
            corpus_p.write_text(
                "\n\n".join(
                    f"Once upon a time, cheerful swallow {i % 17} glided over the calm emerald river at dawn "
                    f"and greeted the sleepy willow trees along the sunny bank."
                    for i in range(140)
                ),
                encoding="utf-8",
            )

            # Force 3 chunks (steps 4, 8, 12) where chunk #2 (step 8) achieves the lowest val_tail (0.85)
            # and chunk #3 (step 12) overfits to val_tail = 1.25 with distinct parameter values.
            chunk_vals = [1.10, 0.85, 1.25]
            call_counter = {"n": 0}

            def _fake_run_chunk(runner_self, stream, steps, lr):
                idx = min(call_counter["n"], len(chunk_vals) - 1)
                call_counter["n"] += 1
                runner_self.cur_step += int(steps)
                # Stamp distinct deterministic weights per step so we can verify best vs latest loading
                p_seeded = init_r2_08_params(
                    runner_self.spec, runner_self.vocab_size, seed=100 + runner_self.cur_step
                )
                for k in runner_self.params:
                    runner_self.params[k] = p_seeded[k].astype(runner_self.state_dtype)
                v_loss = chunk_vals[idx]
                return (v_loss - 0.05, v_loss)

            ckpt_dir = td_p / "ckpt_best"
            with (
                mock.patch("bigbabytalk.chat.sel2metal_info", return_value={"gpu": "no (mocked)"}),
                mock.patch.object(_Sel2MetalChunkRunner, "run_chunk", autospec=True, side_effect=_fake_run_chunk),
            ):
                summary, _, _, ret_params = train_r2_08_for_chat(
                    preset_name="tiny",
                    max_steps=12,
                    ckpt_dir=ckpt_dir,
                    work_dir=td_p / "work_best",
                    explicit_input=corpus_p,
                    backend="sel2metal-cpu",
                    sel2metal_bin=str(fake_exe),
                    vocab_override=288,
                    context_override=24,
                    batch_override=4,
                    eval_windows=8,
                    sample_every_chunks=0,
                    resume=False,
                    seed=5,
                )

            self.assertEqual(call_counter["n"], 3)
            self.assertIsNotNone(best_checkpoint_path(ckpt_dir))
            self.assertTrue((ckpt_dir / "best.json").is_file())
            self.assertTrue((ckpt_dir / "best.npz").is_file())
            self.assertEqual(summary.evaluated_checkpoint, "best")
            self.assertEqual(summary.best_step, 8)
            self.assertEqual(summary.step, 8)

            # Default `load_chat_bundle` (`prefer_best=True`) loads step 8 (`best`),
            # while `prefer_best=False` loads step 12 (`latest`).
            best_p, _, best_meta = load_chat_bundle(ckpt_dir)
            latest_p, _, latest_meta = load_chat_bundle(ckpt_dir, prefer_best=False)
            self.assertEqual(best_meta["step"], 8)
            self.assertEqual(latest_meta["step"], 12)
            np.testing.assert_allclose(best_p["embed0.Em"], ret_params["embed0.Em"], atol=1e-7)
            self.assertGreater(
                float(np.max(np.abs(best_p["embed0.Em"] - latest_p["embed0.Em"]))),
                1e-3,
            )
            self.assertEqual(load_checkpoint(ckpt_dir, prefer_best=True).step, 8)
            self.assertEqual(load_checkpoint(ckpt_dir, prefer_best=False).step, 12)

            # Verify `summary.json` records 95% bootstrap intervals and that val & test intervals overlap
            saved_summary = json.loads((ckpt_dir / "summary.json").read_text(encoding="utf-8"))
            val_ci = saved_summary["val_tail_ci95"]
            test_ci = saved_summary["test_tail_ci95"]
            self.assertEqual(len(val_ci), 2)
            self.assertEqual(len(test_ci), 2)
            self.assertLessEqual(val_ci[0], saved_summary["val_tail_nats_per_char"])
            self.assertLessEqual(saved_summary["val_tail_nats_per_char"], val_ci[1])
            self.assertLessEqual(test_ci[0], saved_summary["test_tail_nats_per_char"])
            self.assertLessEqual(saved_summary["test_tail_nats_per_char"], test_ci[1])
            self.assertGreater(saved_summary["val_eval_windows"], 4)
            self.assertGreater(saved_summary["test_eval_windows"], 4)
            # Intervals [val_lo, val_hi] and [test_lo, test_hi] overlap
            self.assertLessEqual(max(val_ci[0], test_ci[0]), min(val_ci[1], test_ci[1]))

    def test_writeup_formulas_match_named_implementations(self) -> None:
        """Phase 1 formula-to-code gate: verify every named Python function cited in `results/`
        on concrete numerical examples from the write-ups.
        """
        import math
        from bigbabytalk.chat import CHAT_PRESETS, r2_08_param_count
        from bigbabytalk.grpo import (
            compute_policy_action_advantages,
            compute_user_prediction_advantages,
            grpo_token_loss_from_nll,
            schulman_kl_from_nll,
        )
        from bigbabytalk.provenance import trace_text_provenance
        from bigbabytalk.sentiment import analyze_conversational_dynamics, apply_sentiment_deadzone

        # 1. Parameter count unification (`medium` r2_08 at V=1024 is exact 2,167,552)
        med = CHAT_PRESETS["medium"]
        self.assertEqual(r2_08_param_count(med.to_rung_spec(), med.vocab_size), 2_167_552)

        # 2. `results/tokenizer/README.md`: `char_tail_loss` & `char_tail_loss_with_ci`
        small_spec = replace(get_rung("tiny"), L=8, DM=8, DK=4, NH=2, DH=16, NL=1)
        p0 = reference.init_params_numpy(small_spec, 16, seed=9)
        rng = np.random.default_rng(9)
        Xte = rng.integers(0, 16, size=(12, 8), dtype=np.int32)
        Yte = rng.integers(0, 16, size=(12, 8), dtype=np.int32)
        clen = rng.integers(1, 5, size=(16,)).astype(np.float64)
        logits = reference.forward_batch(p0, Xte)
        mx = np.max(logits, axis=-1, keepdims=True)
        logp = (logits - mx) - np.log(np.sum(np.exp(logits - mx), axis=-1, keepdims=True))
        b_ix = np.arange(12)[:, None]
        l_ix = np.arange(8)[None, :]
        xent_tail = -logp[b_ix, l_ix, Yte][:, small_spec.L2 :]
        explicit_ratio = float(np.sum(xent_tail) / np.sum(clen[Yte[:, small_spec.L2 :]]))
        res_ci = reference.char_tail_loss_with_ci(
            p0, Xte, Yte, clen, L2=small_spec.L2, n_boot=500, seed=0
        )
        self.assertAlmostEqual(
            reference.char_tail_loss(p0, Xte, Yte, clen, L2=small_spec.L2),
            explicit_ratio,
            places=12,
        )
        self.assertAlmostEqual(res_ci["nats_per_char"], explicit_ratio, places=12)
        self.assertLessEqual(res_ci["ci_lo"], res_ci["nats_per_char"])
        self.assertLessEqual(res_ci["nats_per_char"], res_ci["ci_hi"])

        # 3. `results/plays/README.md` Turn 1 greedy LZ77 provenance splice:
        #    "Oh, my poor head! I" (19c) | " wish I were dead!" (18c)
        corpus_plays = "Oh, my poor head! I'm quite giddy. Alas, I wish I were dead!"
        reply_turn1 = "Oh, my poor head! I wish I were dead!"
        rep = trace_text_provenance(reply_turn1, corpus_plays)
        self.assertEqual([f.text for f in rep.factors], ["Oh, my poor head! I", " wish I were dead!"])
        self.assertEqual([f.length for f in rep.factors], [19, 18])
        self.assertEqual(rep.lcs_length, 20)  # "I wish I were dead!" or "Oh, my poor head! I"
        self.assertEqual(rep.bucket_counts()["ge48"], 0)

        # 4. `results/grpo/README.md` token surrogate & Schulman reverse-KL (`grpo_token_loss_from_nll`)
        #    At rho = 1.5 > 1 + eps (eps = 0.20), beta = 0.04, ref == old (rnll == onll):
        #    nll = onll - log(1.5), delta = nll - rnll = -log(1.5)
        onll = np.array([2.0])
        rnll = np.array([2.0])
        nll = onll - math.log(1.5)
        expected_kl = (1.0 / 1.5) + math.log(1.5) - 1.0
        np.testing.assert_allclose(schulman_kl_from_nll(nll, rnll), [expected_kl], atol=1e-12)
        # Positive advantage A = +1.2 clips at -(1 + eps) * A = -1.2 * 1.2 = -1.44
        loss_pos, ratio_out, kl_out = grpo_token_loss_from_nll(
            nll, onll, rnll, np.array([1.2]), eps=0.20, beta=0.04
        )
        self.assertAlmostEqual(float(ratio_out[0]), 1.5, places=12)
        self.assertAlmostEqual(float(kl_out[0]), expected_kl, places=12)
        self.assertAlmostEqual(float(loss_pos[0]), -1.20 * 1.2 + 0.04 * expected_kl, places=12)
        # Negative advantage A = -1.2 is unclipped at -rho * A = -1.5 * (-1.2) = +1.80
        loss_neg, _, _ = grpo_token_loss_from_nll(
            nll, onll, rnll, np.array([-1.2]), eps=0.20, beta=0.04
        )
        self.assertAlmostEqual(float(loss_neg[0]), -1.5 * (-1.2) + 0.04 * expected_kl, places=12)

        # 5. `results/grpo/README.md` dual-group advantages:
        #    - Group A (`compute_user_prediction_advantages`): unsigned salience `0.25 + 0.75 * |s|`
        #    - Group B (`compute_policy_action_advantages`): deadzone `|s| < 0.15` -> exact 0;
        #      sentiment multiplies OUTSIDE group z-score (inverting sign for s < 0).
        pred_group = [[1, 2, 3], [1, 4, 5], [6, 7, 8], [1, 2, 4]]
        pred_sents = [0.7, 0.2, -0.5, 0.6]
        actual_u = [1, 2, 3]
        clen_u = np.array([1, 3, 4, 5, 2, 3, 4, 2, 3], dtype=np.float64)
        adv_a_pos, rew_a = compute_user_prediction_advantages(
            pred_group, pred_sents, actual_u, actual_sentiment=0.80, clen=clen_u
        )
        self.assertGreater(rew_a[0], rew_a[2])
        self.assertAlmostEqual(float(np.mean(adv_a_pos)), 0.0, places=12)
        self.assertGreater(float(adv_a_pos[0]), 0.0)

        cond_ll = np.array([-1.05, -1.32, -1.48, -1.19], dtype=np.float64)
        adv_dead = compute_policy_action_advantages(cond_ll, chosen_index=0, actual_sentiment=0.11)
        np.testing.assert_array_equal(adv_dead, np.zeros(4))
        adv_pos = compute_policy_action_advantages(cond_ll, chosen_index=0, actual_sentiment=0.80)
        adv_neg = compute_policy_action_advantages(cond_ll, chosen_index=0, actual_sentiment=-0.80)
        self.assertAlmostEqual(float(np.sum(adv_pos)), 0.0, places=12)
        np.testing.assert_allclose(adv_neg, -adv_pos, atol=1e-12, rtol=1e-12)
        # Candidate 0 had highest conditional likelihood & was spoken -> positive under +0.80, negative under -0.80
        self.assertGreater(float(adv_pos[0]), 0.0)
        self.assertLess(float(adv_neg[0]), 0.0)

        # 6. `results/grpo/README.md` & `grpo.png`: `analyze_conversational_dynamics` 5 dialogue regimes
        d_praise = analyze_conversational_dynamics(
            "That makes total sense, thank you! Tell me more about the slopes.",
            u_prev="How does ALiBi work?",
            baby_reply="It subtracts a linear distance penalty per head.",
        )
        d_topic = analyze_conversational_dynamics(
            "Write a scary story about a terrible, awful monster in a dark cave.",
            u_prev="Hi!",
            baby_reply="Hello! What shall we write?",
        )
        d_critique = analyze_conversational_dynamics(
            "No, your answer makes no sense at all — that is completely wrong.",
            u_prev="What is 7 * 8?",
            baby_reply="The capital of France is Paris.",
        )
        d_reask = analyze_conversational_dynamics(
            "Why does ice float on liquid water?",
            u_prev="Why does ice float on liquid water?",
            baby_reply="I am a man of honor, Mr. Coyle.",
        )
        d_neutral = analyze_conversational_dynamics(
            "When was The Wild Duck first performed?",
            u_prev="Who wrote Hedda Gabler?",
            baby_reply="Henrik Ibsen wrote Hedda Gabler in 1890.",
        )
        self.assertGreater(d_praise.combined_score, 0.80)
        self.assertLess(abs(d_topic.combined_score), 0.15)  # inside deadzone (not penalized!)
        self.assertEqual(apply_sentiment_deadzone(d_topic.combined_score, 0.15), 0.0)
        self.assertLess(d_critique.combined_score, -0.80)
        self.assertLess(d_reask.combined_score, -0.75)
        self.assertLess(abs(d_neutral.combined_score), 0.15)  # inside deadzone -> gated 0.0
        self.assertEqual(apply_sentiment_deadzone(d_neutral.combined_score, 0.15), 0.0)

    def test_phase4_baseline_torch_model_parity_and_variant_loc_audit(self) -> None:
        """Phase 4 baseline harness check: `TorchR208Model` matches `forward_r2_08_numpy`
        to `< 1e-5` in float32, round-trips parameter shapes cleanly, and `variant_loc_audit`
        computes deterministic unified-diff line counts across `.sel`, MLX, and PyTorch.
        """
        from bigbabytalk.chat import forward_r2_08_numpy, init_r2_08_params
        from experiments.bench_stack_baseline import TorchR208Model, variant_loc_audit

        loc = variant_loc_audit()
        self.assertEqual(set(loc), {"sel", "mlx", "pytorch"})
        self.assertEqual(loc["sel"]["added_lines"], 4)
        self.assertEqual(loc["sel"]["removed_lines"], 3)
        self.assertLess(loc["sel"]["total_lines_after"], loc["pytorch"]["total_lines_after"])
        self.assertLess(loc["sel"]["total_lines_after"], loc["mlx"]["total_lines_after"])

        try:
            import torch
        except ImportError:
            return

        small_spec = replace(get_rung("tiny"), L=12, DM=16, DK=4, NH=2, DH=24, NL=2)
        p0 = init_r2_08_params(small_spec, 32, seed=19)
        m = TorchR208Model(p0, L=small_spec.L, device=torch.device("cpu"))
        X = np.array([[1, 4, 7, 2, 9, 11, 3, 8, 0, 5, 14, 6]], dtype=np.int32)
        with torch.no_grad():
            th_logits = m(torch.as_tensor(X, dtype=torch.long)).cpu().numpy()
        np_logits = forward_r2_08_numpy(p0, X, dtype=np.float32)
        np.testing.assert_allclose(th_logits, np_logits, atol=1e-5, rtol=1e-5)

        exported = m.export_numpy_params()
        self.assertEqual(set(exported), set(p0))
        for k in p0:
            np.testing.assert_allclose(exported[k], p0[k], atol=1e-7)

    def test_sel2metal_cuda_backend_parsing_and_multi_line_gpu_detection(self) -> None:
        """Verify `sel2metal` CUDA backend aliases (`cuda-f32`, `cuda-df64`, `cuda-f64`)
        and multi-line `sel2metal info` (`Metal GPU: no` + `CUDA GPU: yes`) detection."""
        from unittest import mock
        from bigbabytalk.chat import _Sel2MetalChunkRunner, detect_best_backend, init_r2_08_params
        from bigbabytalk.metal import parse_sel2metal_backend_flag, sel2metal_info

        self.assertEqual(parse_sel2metal_backend_flag("sel2metal-cuda-tc"), "cuda-tc")
        self.assertEqual(parse_sel2metal_backend_flag("cuda-tc"), "cuda-tc")
        self.assertEqual(parse_sel2metal_backend_flag("cuda-tensorcore"), "cuda-tc")
        self.assertEqual(parse_sel2metal_backend_flag("sel2metal-cuda-f32"), "cuda-f32")
        self.assertEqual(parse_sel2metal_backend_flag("cuda-f32"), "cuda-f32")
        self.assertEqual(parse_sel2metal_backend_flag("cuda"), "cuda-f32")
        self.assertEqual(parse_sel2metal_backend_flag("sel2metal-cuda-df64"), "cuda-df64")
        self.assertEqual(parse_sel2metal_backend_flag("cuda-df64"), "cuda-df64")
        self.assertEqual(parse_sel2metal_backend_flag("sel2metal-cuda-f64"), "cuda-f64")
        self.assertEqual(parse_sel2metal_backend_flag("cuda-f64"), "cuda-f64")

        fake_stdout = (
            "sel2metal 0.2.0 (C++20, portable CUDA Driver/NVRTC + OpenBLAS build)\n"
            "Codegen targets: metal (df64, f32), cuda (f64, f32, df64)\n"
            "Metal GPU available: no (none: built in portable mode)\n"
            "CUDA GPU available:  yes (Tesla T4)\n"
        )
        fake_proc = mock.Mock(stdout=fake_stdout)
        with (
            mock.patch("bigbabytalk.metal.find_sel2metal", return_value=Path("/usr/bin/true")),
            mock.patch("bigbabytalk.metal.subprocess.run", return_value=fake_proc),
            mock.patch("bigbabytalk.chat.has_sel2metal", return_value=True),
        ):
            info = sel2metal_info()
            self.assertIn("yes", info["cuda_gpu"].lower())
            self.assertIn("no", info["metal_gpu"].lower())
            self.assertEqual(info["gpu"], "CUDA GPU available:  yes (Tesla T4)")
            self.assertEqual(detect_best_backend("auto"), ("sel2metal", "cuda-f32"))
            self.assertEqual(detect_best_backend("cuda-tc"), ("sel2metal", "cuda-tc"))
            self.assertEqual(detect_best_backend("cuda-f32"), ("sel2metal", "cuda-f32"))
            self.assertEqual(detect_best_backend("sel2metal-cuda-f64"), ("sel2metal", "cuda-f64"))
            with self.assertRaises(RuntimeError):
                detect_best_backend("metal-f32")

        small_spec = replace(get_rung("tiny"), L=8, DM=16, DK=8, NH=2, DH=32, NL=1, batch=2)
        p0 = init_r2_08_params(small_spec, 32, seed=3)
        X_v = np.zeros((4, 8), dtype=np.int32)
        clen = np.ones((32,), dtype=np.float64)
        r_cu32 = _Sel2MetalChunkRunner(
            exe=Path("/usr/bin/true"),
            s2m_backend="cuda-f32",
            sel_path=Path("/tmp/dummy.sel"),
            spec=small_spec,
            vocab_size=32,
            clen=clen,
            X_val=X_v,
            Y_val=X_v,
            params=p0,
            opt_m={},
            opt_v={},
            cur_step=0,
            seed=0,
        )
        r_cu64 = _Sel2MetalChunkRunner(
            exe=Path("/usr/bin/true"),
            s2m_backend="cuda-f64",
            sel_path=Path("/tmp/dummy.sel"),
            spec=small_spec,
            vocab_size=32,
            clen=clen,
            X_val=X_v,
            Y_val=X_v,
            params=p0,
            opt_m={},
            opt_v={},
            cur_step=0,
            seed=0,
        )
        self.assertEqual(r_cu32.state_dtype, np.float32)
        self.assertEqual(r_cu64.state_dtype, np.float64)


def parse_via_sel2metal_roundtrip(sel_path: Path, asc: str, uni: str) -> bool:
    from bigbabytalk.metal import parse_via_sel2metal

    with tempfile.TemporaryDirectory() as td:
        p_asc = Path(td) / "rt_asc.sel"
        p_uni = Path(td) / "rt_uni.sel"
        p_asc.write_text(asc, encoding="utf-8")
        p_uni.write_text(uni, encoding="utf-8")
        return (
            parse_via_sel2metal(p_asc, unicode=False) == asc
            and parse_via_sel2metal(p_uni, unicode=False) == asc
            and parse_via_sel2metal(p_asc, unicode=True) == uni
        )


if __name__ == "__main__":
    unittest.main()
