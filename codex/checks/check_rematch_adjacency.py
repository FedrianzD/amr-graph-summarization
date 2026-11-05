"""Verify no-VerbAtlas REMATCH against hand calculations and pinned upstream."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import penman
from penman.models.noop import NoOpModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/liputan6'))
from build_wlk_adjacency import validate_matrix
from rematch_metric import Rematch, DEFAULT_SOURCE


def graph(text):
    return penman.decode(text, model=NoOpModel())


class RematchChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metric = Rematch()

    def test_hand_calculated_relation_overlap(self):
        a = self.metric.adjacency([graph('(a / alpha :r (b / beta))'),
                                   graph('(x / alpha :s (y / beta))')])
        # Each set has alpha, beta, and one relation motif: 2/4 overlap.
        np.testing.assert_array_equal(a, np.array([[0, .5], [.5, 0]], dtype=np.float32))
        validate_matrix(a, 2)

    def test_exact_upstream_pair_scores(self):
        texts = ['(a / want-01 :ARG0 (b / boy) :polarity -)',
                 '(z / want-01 :ARG0 (p / person :name (n / name :op1 "Ali")))',
                 '(b / boy :ARG0-of (a / want-01 :polarity -))',
                 '(c / city :wiki "Jakarta" :quant 2)',
                 '(a / alpha :r (b / beta :r a))', '(x / alpha)']
        a = self.metric.adjacency([graph(t) for t in texts])
        for i, first in enumerate(texts):
            for j in range(i + 1, len(texts)):
                result = self.metric.upstream.get_amr_match(first, texts[j], set(), {}, 1)
                expected = result[0] / result[1]
                self.assertAlmostEqual(float(a[i, j]), expected, places=6)
        self.assertEqual(a[0, 2], 1)

    def test_no_verbatlas_mapping(self):
        # Controlled mapping proves the toggle without loading any VA resource.
        mapping = {'want-01': {'label': 'SAME_FRAME'}, 'desire-01': {'label': 'SAME_FRAME'}}
        texts = ['(a / want-01)', '(b / desire-01)']
        self.assertEqual(self.metric.adjacency([graph(t) for t in texts])[0, 1], 0)
        with_mapping = self.metric.upstream.get_amr_match(*texts, set(), mapping, 1)
        self.assertEqual(with_mapping[0] / with_mapping[1], 1)

    def test_invariance_direction_and_sets(self):
        a = self.metric.adjacency([graph('(a / alpha :r (b / beta))'),
                                   graph('(y / beta :r-of (x / alpha))'),
                                   graph('(b / beta :r (a / alpha))')])
        self.assertEqual(a[0, 1], 1)
        self.assertEqual(a[0, 2], .5)
        np.testing.assert_array_equal(self.metric.adjacency([graph('(a / alpha)')]), np.zeros((1, 1), dtype=np.float32))
        with self.assertRaises(ValueError):
            self.metric.adjacency([])

    def test_source_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('amr.py', 'rematch.py'):
                shutil.copy2(DEFAULT_SOURCE / name, Path(tmp) / name)
            (Path(tmp) / 'rematch.py').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'source mismatch'):
                Rematch(tmp)


if __name__ == '__main__':
    unittest.main()
