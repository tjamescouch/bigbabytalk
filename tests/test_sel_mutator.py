"""Tests for `SelMutator` and pure-SEL `src/models/*.sel` layout in `bigbabytalk`."""
from __future__ import annotations

from pathlib import Path
import unittest

from sel_mutator import SelMutator
import sel

REPO_ROOT = Path(__file__).resolve().parents[1]

SRC = """
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 (pos[j] - pos[i] > 0)
ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\\x. x + W2 relu(W1 norm(x) + b1) + b2)
attn(dm) ? Wq[dm, dm] = \\xs. y
  where y[i] = xs[i] + +[j: 0..L-1] Wq norm(xs[j])
block(dm, dh) = attn(dm) >> ffn(dm, dh)
net = block(DM, DH) ** NL
fit = @ E[(x, y) ~ D] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.001, 1000) batch 64
"""


class TestSelMutatorAndPureSelLayout(unittest.TestCase):
    def test_zero_energy_is_identity(self):
        m = SelMutator(SRC)
        self.assertEqual(m.mutate(0.0).source, m.original)
        self.assertEqual(m.mutate(0.0).edits, ())

    def test_every_mutant_parses_back_to_its_tree(self):
        m = SelMutator(SRC)
        for mut in m.singles() + m.ladder() + m.sample(0.4, 6):
            self.assertEqual(tuple(sel.parse(mut.source)), mut.tree)
            self.assertEqual(tuple(sel.parse(mut.unicode)), mut.tree)

    def test_ladder_is_nested(self):
        m = SelMutator(SRC, seed=3)
        lad = m.ladder((0.1, 0.3, 0.6, 1.0))
        for lo, hi in zip(lad, lad[1:]):
            self.assertEqual(hi.edits[: len(lo.edits)], lo.edits)
        self.assertAlmostEqual(lad[-1].energy, 1.0, places=6)

    def test_positive_energy_changes_something(self):
        m = SelMutator(SRC)
        mut = m.mutate(0.01)
        self.assertEqual(len(mut.edits), 1)
        self.assertNotEqual(mut.source, m.original)

    def test_structural_code_is_left_alone(self):
        m = SelMutator(SRC)
        self.assertEqual([s for s in m.sites if s.where in ("pos", "M")], [])
        full = m.mutate(1.0).source
        self.assertTrue("0..L - 1" in full or "+[j" not in full)
        self.assertIn("linspace(0, L - 1, L)", full)

    def test_targets_and_protect(self):
        self.assertEqual({s.where for s in SelMutator(SRC, targets=("ffn",)).sites}, {"ffn"})
        self.assertNotIn("ffn", {s.where for s in SelMutator(SRC, protect=("ffn",)).sites})

    def test_expected_sites_on_ffn(self):
        kinds = sorted(s.kind for s in SelMutator(SRC, targets=("ffn",)).sites)
        self.assertEqual(kinds, ["bypass"] * 2 + ["drop_term"] * 6)

    def test_perturb_is_opt_in_and_keeps_integers(self):
        self.assertEqual([s for s in SelMutator(SRC).sites if s.kind == "perturb"], [])
        m = SelMutator(SRC, kinds=("perturb",), targets=("fit",))
        out = m.mutate(1.0).source
        self.assertTrue("adam(0.002, " in out or "adam(0.0005, " in out)
        self.assertNotIn("adam(0.001, 1000)", out)
        self.assertIn("batch 64", out)

    def test_validator_filters(self):
        m = SelMutator(SRC, validate=lambda s: "relu" in s)
        self.assertTrue(all("relu" in mut.source for mut in m.singles()))
        self.assertIn("relu", m.mutate(1.0).source)

    def test_same_seed_same_mutant(self):
        a = SelMutator(SRC, seed=7).mutate(0.5)
        b = SelMutator(SRC, seed=7).mutate(0.5)
        self.assertEqual(a.id, b.id)
        self.assertEqual(a.source, b.source)

    def test_src_directory_is_pure_sel_and_all_models_ablate(self):
        src_dir = REPO_ROOT / "src"
        self.assertTrue((src_dir / "models").is_dir())
        files = [p for p in src_dir.rglob("*") if p.is_file() and p.name != ".DS_Store"]
        self.assertEqual(len(files), 5)
        non_sel = [str(p.relative_to(REPO_ROOT)) for p in files if p.suffix != ".sel"]
        self.assertEqual(non_sel, [], f"Non-.sel files forbidden in src/: {non_sel}")

        for sel_file in sorted((src_dir / "models").glob("*.sel")):
            m = SelMutator(
                sel_file.read_text(encoding="utf-8"),
                protect=("pos", "M", "Dtr", "Dte", "full_chars", "tail_chars", "loss", "tail_loss", "tok_loss", "tok_tail_loss"),
            )
            self.assertGreaterEqual(len(m.sites), 4, sel_file.name)
            mut = m.mutate(0.25)
            self.assertEqual(tuple(sel.parse(mut.source)), mut.tree)


if __name__ == "__main__":
    unittest.main()
