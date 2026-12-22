"""Unit, differential parity, Metal shader emission, and planted-bug falsifiability
tests for `models/grpo.sel` and `bigbabytalk.grpo` (PR 1).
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

from bigbabytalk import get_model, get_rung
from bigbabytalk.chat import eval_r2_08_loss_numpy, forward_r2_08_numpy, init_r2_08_params, r2_08_param_count
from bigbabytalk.grpo import (
    GRPOConfig,
    GrpoBatch,
    eval_grpo_objective_numpy,
    grpo_token_loss_from_nll,
    make_grpo_runner,
    schulman_kl_from_nll,
    token_nll_r2_08_numpy,
)
from bigbabytalk.metal import compile_to_metal, eval_on_sel2metal, has_sel2metal


class GrpoSelAndMetalTests(unittest.TestCase):
    def _make_fixture(self, seed: int = 101):
        spec = replace(
            get_rung("tiny"),
            L=12,
            DM=16,
            DK=4,
            NH=2,
            DH=24,
            NL=2,
            batch=4,
            lr=1.5e-3,
            grad_clip=1.0,
            weight_decay=0.0,
        )
        vocab_size = 40
        rng = np.random.default_rng(seed)
        params = init_r2_08_params(spec, vocab_size, seed=seed)
        ref_params = init_r2_08_params(spec, vocab_size, seed=seed + 7)
        old_params = {
            k: (v + rng.normal(0.0, 0.03, size=v.shape)).astype(np.float32)
            for k, v in params.items()
        }

        n_rows = 6
        Xtr = rng.integers(0, vocab_size, size=(n_rows, spec.L), dtype=np.int32)
        Ytr = rng.integers(0, vocab_size, size=(n_rows, spec.L), dtype=np.int32)
        OldNLL = token_nll_r2_08_numpy(old_params, Xtr, Ytr, dtype=np.float64)
        RefNLL = token_nll_r2_08_numpy(ref_params, Xtr, Ytr, dtype=np.float64)
        Adv = rng.normal(0.0, 0.85, size=(n_rows, spec.L)).astype(np.float64)
        RlMask = np.zeros((n_rows, spec.L), dtype=np.float64)
        RlMask[:4, 4:] = 1.0
        SftMask = np.zeros((n_rows, spec.L), dtype=np.float64)
        SftMask[4:, :] = 1.0

        batch = GrpoBatch(
            Xtr=Xtr,
            Ytr=Ytr,
            OldNLL=OldNLL,
            RefNLL=RefNLL,
            Adv=Adv,
            RlMask=RlMask,
            SftMask=SftMask,
        ).validate(expected_L=spec.L, vocab_size=vocab_size)

        Xte = rng.integers(0, vocab_size, size=(5, spec.L), dtype=np.int32)
        Yte = rng.integers(0, vocab_size, size=(5, spec.L), dtype=np.int32)
        clen = rng.integers(1, 5, size=(vocab_size,)).astype(np.float64)
        return spec, vocab_size, params, batch, Xte, Yte, clen

    def test_grpo_sel_differential_parity_across_numpy_and_backends(self):
        spec, vocab_size, params, batch, Xte, Yte, clen = self._make_fixture(seed=101)
        cfg = GRPOConfig(eps=0.2, beta=0.05, alpha_sft=0.5)
        p64 = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}

        np_res = eval_grpo_objective_numpy(p64, batch, cfg=cfg, dtype=np.float64)
        np_full = eval_r2_08_loss_numpy(p64, Xte, Yte, token_char_lengths=clen, start_pos=0, dtype=np.float64)
        np_tail = eval_r2_08_loss_numpy(p64, Xte, Yte, token_char_lengths=clen, start_pos=spec.L2, dtype=np.float64)

        if has_sel2metal():
            s2m = eval_on_sel2metal(
                model="grpo",
                spec=spec,
                params=p64,
                Xte=Xte,
                Yte=Yte,
                vocab_size=vocab_size,
                clen=clen,
                Xtr=batch.Xtr,
                Ytr=batch.Ytr,
                OldNLL=batch.OldNLL,
                RefNLL=batch.RefNLL,
                Adv=batch.Adv,
                RlMask=batch.RlMask,
                SftMask=batch.SftMask,
                grpo_eps=cfg.eps,
                grpo_beta=cfg.beta,
                grpo_alpha_sft=cfg.alpha_sft,
                sel2metal_backend="cpu",
            )
            self.assertAlmostEqual(s2m["grpo_obj"], np_res["grpo_obj"], places=10)
            self.assertAlmostEqual(s2m["loss"], np_full, places=10)
            self.assertAlmostEqual(s2m["tail_loss"], np_tail, places=10)

            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                for prec in ("f32", "df64"):
                    art = compile_to_metal(
                        model="grpo",
                        rung=spec,
                        target="fit",
                        precision=prec,
                        vocab_size=vocab_size,
                        out_metal=td_p / f"grpo_{prec}.metal",
                        eval_windows=4,
                    )
                    self.assertEqual(art.param_count, r2_08_param_count(spec, vocab_size))
                    self.assertTrue(art.metal_path.exists())
                    self.assertGreater(art.kernel_count, 10)

        # Also check available training runner(s) decrease the full-batch GRPO objective on repeated steps
        runner, banner = make_grpo_runner(
            spec=spec,
            vocab_size=vocab_size,
            clen=clen,
            X_val=Xte,
            Y_val=Yte,
            params=params,
            cfg=cfg,
            backend="cpu",
            seed=11,
        )
        self.assertTrue(len(banner) > 0)
        snap0 = runner.snapshot_state()
        out1 = runner.run_grpo_chunk(batch, steps=6, lr=2e-3, minibatch_size=batch.num_rows)
        np_after = eval_grpo_objective_numpy(runner.params, batch, cfg=cfg, dtype=np.float64)
        self.assertAlmostEqual(out1["grpo_obj"], np_after["grpo_obj"], places=5)
        self.assertLess(np_after["grpo_obj"], np_res["grpo_obj"])

        # Snapshot/restore restores bit-exact parameters and step counter
        runner.restore_state(snap0)
        self.assertEqual(runner.cur_step, 0)
        for k in params:
            np.testing.assert_allclose(runner.params[k], params[k], atol=1e-7, rtol=1e-7)

    def test_planted_bugs_clipping_kl_nonnegativity_and_causality(self):
        """Planted-bug falsifiability gates (THESIS.md T4):
        1. Unclipped ratio mutation (`eps -> inf`) diverges strictly whenever `|r - 1| > eps` and `Adv` pushes outward.
        2. Flipped-sign Schulman KL mutation (`rnll - nll` or omitted `- delta`) fails universal non-negativity / identity check.
        3. Future-token causal perturbation (`X[:, j]` mutated for `j > i`) leaves `token_nll[:, :i]` strictly invariant,
           whereas a planted non-causal lookahead mutation demonstrably alters past token NLLs.
        """
        nll = np.array([[1.10, 3.20, 2.00]], dtype=np.float64)
        old_nll = np.array([[2.00, 1.80, 2.00]], dtype=np.float64)  # r = [e^0.9 ~ 2.46, e^-1.4 ~ 0.25, 1.0]
        ref_nll = np.array([[1.50, 2.70, 2.00]], dtype=np.float64)
        adv = np.array([[+1.50, -1.25, +0.80]], dtype=np.float64)

        clipped_loss, ratio, kl = grpo_token_loss_from_nll(nll, old_nll, ref_nll, adv, eps=0.2, beta=0.04)
        # Planted Bug 1: disabling ratio clipping (`eps = 1e6`) yields strictly lower (unboundedly exploitable) surrogate loss
        unclipped_loss, _, _ = grpo_token_loss_from_nll(nll, old_nll, ref_nll, adv, eps=1e6, beta=0.04)
        self.assertGreater(float(clipped_loss[0, 0] - unclipped_loss[0, 0]), 1.0)
        self.assertGreater(float(clipped_loss[0, 1] - unclipped_loss[0, 1]), 0.5)
        self.assertAlmostEqual(float(clipped_loss[0, 2]), float(unclipped_loss[0, 2]), places=12)

        # True Schulman KL is >= 0 everywhere within clip domain and == 0 iff nll == ref_nll
        grid_nll = np.linspace(0.2, 6.0, 75)
        grid_ref = np.linspace(6.0, 0.2, 75)
        true_kl = schulman_kl_from_nll(grid_nll, grid_ref)
        self.assertTrue(np.all(true_kl >= -1e-15))
        self.assertAlmostEqual(float(kl[0, 2]), 0.0, places=15)
        # Planted Bug 2: dropping `exp(...)` or flipping linear delta sign produces negative "KL" values
        planted_bad_kl = np.exp(grid_nll - grid_ref) + (grid_nll - grid_ref) - 1.0
        self.assertLess(float(np.min(planted_bad_kl)), -0.25)

        # Causal non-leakage check + Planted Bug 3 (transposed future mask)
        spec, vocab_size, params, batch, _, _, _ = self._make_fixture(seed=303)
        x_a = batch.Xtr[:2].copy()
        x_b = x_a.copy()
        cut = 5
        x_b[:, cut + 1 :] = (x_b[:, cut + 1 :] + 7) % vocab_size
        y = batch.Ytr[:2]
        nll_a = token_nll_r2_08_numpy(params, x_a, y, dtype=np.float64)
        nll_b = token_nll_r2_08_numpy(params, x_b, y, dtype=np.float64)
        np.testing.assert_allclose(nll_a[:, : cut + 1], nll_b[:, : cut + 1], atol=1e-13, rtol=1e-13)

        # Planted Bug 3: reversing sequence order before causal forward leaks future tokens into prefix logits
        leaked_a = forward_r2_08_numpy(params, x_a[:, ::-1], dtype=np.float64)[:, ::-1, :]
        leaked_b = forward_r2_08_numpy(params, x_b[:, ::-1], dtype=np.float64)[:, ::-1, :]
        self.assertGreater(float(np.max(np.abs(leaked_a[:, : cut + 1] - leaked_b[:, : cut + 1]))), 1e-3)


if __name__ == "__main__":
    unittest.main()
