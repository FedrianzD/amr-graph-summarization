"""Checks for the fixed E024 generation pilot."""
import sys
from pathlib import Path
import unittest
import sqlite3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'audits'))
from e024_amr2text_pilot import load_amr, merge_amrs, select_sentences
import penman
from penman.models.noop import NoOpModel


class PilotChecks(unittest.TestCase):
    def test_threshold_fallback_order_and_blocking(self):
        self.assertEqual(select_sentences([-3., -2.], ['a', 'b']), [1])
        self.assertEqual(select_sentences([1., 2.], ['a', 'b']), [0, 1])
        self.assertEqual(select_sentences([2., 1.], ['a b c', 'a b c d']), [0])
        self.assertEqual(select_sentences([1., 0.], ['a', 'b']), [0, 1])

    def test_merge_collision_reentrancy_and_literal(self):
        text = '(a / ask-01 :ARG0 (b / boy) :ARG1 b :value "a")'
        graph = penman.decode(merge_amrs([text, text]), model=NoOpModel())
        self.assertEqual(len(graph.instances()), 5)
        self.assertIn(('s1_a', ':value', '"a"'), graph.triples)
        self.assertIn(('s2_a', ':ARG1', 's2_b'), graph.triples)
        self.assertEqual(graph.top, 'document')

    def test_single_graph_has_no_wrapper(self):
        graph = penman.decode(merge_amrs(['(a / ask-01)']), model=NoOpModel())
        self.assertEqual(len(graph.instances()), 1)

    def test_invalid_graph_count(self):
        for graphs in ([], ['(a / a)'] * 3):
            with self.assertRaises(ValueError):
                merge_amrs(graphs)

    def test_missing_or_wrong_sentence_amr_stops(self):
        with sqlite3.connect(':memory:') as db:
            db.execute('CREATE TABLE graphs (split, doc_id, sent_idx, sentence_id, amr_penman)')
            with self.assertRaises(ValueError):
                load_amr(db, '1', 0)
            db.execute("INSERT INTO graphs VALUES ('dev','1',0,'1_1','(a / a)')")
            with self.assertRaises(ValueError):
                load_amr(db, '1', 0)
            db.execute("UPDATE graphs SET sentence_id='1_0'")
            self.assertEqual(load_amr(db, '1', 0), '(a / a)')


if __name__ == '__main__':
    unittest.main()
