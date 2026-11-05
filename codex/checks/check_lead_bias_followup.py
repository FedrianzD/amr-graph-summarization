"""Checks for saved-logit subgroup and case-review analysis."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audits"))
import analyze_lead_bias_followup as audit


class FollowupChecks(unittest.TestCase):
    def test_groups_distinguish_exact_lead_from_early_singleton(self):
        self.assertIn("gold_exact_12", audit.groups([0, 1]))
        self.assertNotIn("gold_exact_12", audit.groups([0]))
        self.assertIn("gold_not_exact_12", audit.groups([0]))
        self.assertIn("gold_count_1", audit.groups([0]))
        self.assertIn("gold_nonlead_only", audit.groups([2, 4]))
        self.assertNotIn("gold_nonlead_only", audit.groups([0, 4]))

    def test_ranking_ties_and_nonlead_gold(self):
        result = audit.ranking([3, 3, 2, 1], [1, 2], [0, 1])
        self.assertEqual(result["mean_gold_rank"], 2.5)
        self.assertEqual(result["raw_top2_gold_recall"], .5)
        self.assertEqual(result["nonlead_gold_recall"], 0)
        self.assertIsNone(audit.ranking([1], [0], [0])["nonlead_gold_recall"])

    def test_paired_bootstrap_preserves_known_difference(self):
        result = audit.paired_interval([.1] * 5, replicates=30)
        self.assertAlmostEqual(result["delta"], .1)
        self.assertAlmostEqual(result["low"], .1)
        self.assertEqual(result, audit.paired_interval([.1] * 5, replicates=30))

    def test_blocking_trace_explains_rejected_high_rank_sentence(self):
        chosen, blocked = audit.blocking_trace([3, 2, 1], ["same three words", "same three words again", "new event detail"])
        self.assertEqual(chosen, [0, 2])
        self.assertEqual(blocked, [{"index": 1, "shared_trigrams": [["same", "three", "words"]]}])

    def test_case_selection_unique_deterministic_and_balanced(self):
        rows = []
        for arm in ("original", "hybrid"):
            for direction in (-1, 1):
                for i in range(20):
                    rows.append({"id": f"{arm}-{direction}-{i}", "arm": arm,
                                 "delta_r1": direction * (i + 1) / 100, "partition": "exploratory"})
        chosen = audit.select_cases(rows)
        self.assertEqual(len(chosen), 24)
        self.assertEqual(len({r["id"] for r in chosen}), 24)
        self.assertEqual(chosen, audit.select_cases(rows))
        self.assertEqual(sum(r["arm"] == "original" and r["delta_r1"] > 0 for r in chosen), 6)
        self.assertEqual(sum(r["selection"] == "largest_gap" for r in chosen), 12)


if __name__ == "__main__":
    unittest.main()
