import random
import unittest

from bigbabytalk.procedural_subjects import (
    ALL_SUBJECTS,
    render_schoolhouse_episode,
)
from bigbabytalk.template_grammar import (
    DEFAULT_GRAMMAR,
    audit_zero_distillation_grammar,
)


class TestZeroDistillationTemplateGrammar(unittest.TestCase):
    def test_static_zero_distillation_grammar_invariants(self) -> None:
        report = audit_zero_distillation_grammar(DEFAULT_GRAMMAR)
        self.assertTrue(report["ok"], report["violations"])
        self.assertGreaterEqual(int(report["utterance_rules"]), 32)
        self.assertGreater(float(report["log10_template_combinations"]), 18.0)

    def test_randomized_surface_diversity_and_gender_agreement_across_all_eleven_subjects(self) -> None:
        self.assertEqual(len(ALL_SUBJECTS), 11)
        rng = random.Random(20261225)
        for subj in ALL_SUBJECTS:
            openings = set()
            replies = set()
            for _ in range(45):
                ep = render_schoolhouse_episode(
                    rng, subjects=(subj,), exclude_heldout=True, play_style_prob=0.5
                )
                lines = [ln.strip() for ln in ep.strip().splitlines() if ln.strip()]
                self.assertGreaterEqual(len(lines), 2)
                openings.add(lines[0][:28])
                replies.add(lines[-1][:28])
                # Never emit singular 'they' for a single named traveler
                self.assertNotIn("did they stop in", ep)
            # No single static sentence prefix dominates any subject
            self.assertGreaterEqual(len(openings), 6, f"Low question diversity for {subj}: {openings}")
            self.assertGreaterEqual(len(replies), 6, f"Low answer diversity for {subj}: {replies}")


if __name__ == "__main__":
    unittest.main()
