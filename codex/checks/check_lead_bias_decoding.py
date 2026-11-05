"""Regression checks for the fixed-checkpoint LEAD decoding audit."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audits"))
import audit_lead_bias_decoding as audit


class DecodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        choose, _ = audit.export.paired.decoder(audit.export.adapter.REFERENCE)
        cls.choose = staticmethod(choose)

    def test_ties_keep_lowest_index_and_output_source_order(self):
        self.assertEqual(audit.decode([0, 1, 1], ["a", "b", "c"], self.choose), [1, 2])
        self.assertEqual(audit.decode([0, 1, 1], ["a", "b", "c"], self.choose, 1), [1])

    def test_single_sentence_and_below_threshold_fallback(self):
        self.assertEqual(audit.decode([-100], ["a"], self.choose, threshold=1), [0])
        self.assertEqual(audit.decode([-10, -9], ["a", "b"], self.choose, threshold=.9), [1])

    def test_trigram_blocking_then_threshold(self):
        text = ["same three words", "same three words again", "different words here"]
        self.assertEqual(audit.decode([3, 2, 1], text, self.choose), [0, 2])
        self.assertEqual(audit.decode([3, 2, 1], text, self.choose, threshold=.8), [0])
        self.assertEqual(audit.decode([3, 2, 1], text, self.choose, threshold=0), [0, 2])

    def test_nonfinite_and_invalid_dimensions_stop(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                audit.decode([value], ["a"], self.choose)
        for values, text in (([], []), ([1], ["a", "b"])):
            with self.assertRaises(ValueError):
                audit.decode(values, text, self.choose)

    def test_threshold_tie_chooses_smallest(self):
        self.assertEqual(audit.best_threshold([.5, .6, .6]), .01)

    def test_sentence_metrics_and_conditional_lead_precision(self):
        first = audit.selection_metrics([0, 1], [0])
        second = audit.selection_metrics([0, 1], [0, 1])
        self.assertEqual(first["sentence_precision"], .5)
        self.assertEqual(first["sentence_recall"], 1)
        result = audit.aggregate([first, second, audit.selection_metrics([2], [2])])
        self.assertEqual(result["lead12_frequency"], 2 / 3)
        self.assertEqual(result["lead12_precision"], .5)
        self.assertIsNone(audit.aggregate([audit.selection_metrics([2], [2])])["lead12_precision"])

    def test_bootstrap_paired_identity_and_reproducibility(self):
        rows = [audit.selection_metrics([0], [0]), audit.selection_metrics([1], [0, 1])]
        a = audit.bootstrap(rows, rows, replicates=20)
        self.assertEqual(a["sentence_f1"]["delta"], 0)
        self.assertEqual(a["sentence_f1"]["low"], 0)
        self.assertEqual(a, audit.bootstrap(rows, rows, replicates=20))

    def test_bootstrap_decoder_without_lead12_against_baseline_with_lead12(self):
        candidate = [audit.selection_metrics([0], [0, 1])]
        baseline = [audit.selection_metrics([0, 1], [0, 1])]
        result = audit.bootstrap(candidate, baseline, replicates=20)
        self.assertEqual(set(audit.aggregate(candidate)), set(audit.aggregate(baseline)))
        self.assertNotIn("lead12_correct", result)
        self.assertIsNone(result["lead12_precision"]["delta"])
        self.assertEqual(result["lead12_precision"]["valid_replicates"], 0)

    def test_baseline_mismatch_rejected(self):
        old = {"selected_sentences": [0], "summary": "a", "rouge1_f1": .5,
               "rouge2_f1": 0, "rougeL_f1": .5}
        audit.verify_baseline(old, dict(old))
        for change in ({"selected_sentences": [1]}, {"summary": "b"}, {"rouge1_f1": .50001}):
            with self.assertRaises(ValueError):
                audit.verify_baseline(old, dict(old, **change))


if __name__ == "__main__":
    unittest.main()
