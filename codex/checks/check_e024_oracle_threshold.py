"""Regression checks for the fixed E024 threshold audit."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'codex/audits'))
import e024_oracle_threshold as audit


class DecoderChecks(unittest.TestCase):
    def test_tie_order_and_fallback(self):
        sentences = ['alpha beta gamma', 'delta epsilon zeta', 'eta theta iota']
        self.assertEqual(audit.decode([0, 0, 0], sentences, 0.5), [0, 1])
        self.assertEqual(audit.decode([-10, -9, -8], sentences, 1), [2])
        self.assertEqual(audit.decode([2, 3, 0], sentences, 0), [0, 1])
        self.assertEqual(audit.decode([-1000], ['only sentence'], 1), [0])

    def test_blocking_before_threshold(self):
        sentences = ['a b c d', 'a b c e', 'different text here']
        self.assertEqual(audit.decode([3, 2, 1], sentences, 0), [0, 2])
        self.assertEqual(audit.decode([3, 2, 1], sentences, 0.9), [0])
        self.assertEqual(audit.decode([3, 2, 0], sentences, 0.5), [0, 2])

    def test_invalid_scores(self):
        for logits, sentences, threshold in [([float('nan')], ['x'], 0),
                                            ([float('inf')], ['x'], 0),
                                            ([], [], 0), ([1, 2], ['x'], 0),
                                            ([1], ['x'], -0.1)]:
            with self.assertRaises(ValueError):
                audit.decode(logits, sentences, threshold)

    def test_bins_and_validation_selection(self):
        values = np.array([0.0, 0.1, 0.5, 0.999, 1.0])
        counts = audit.histogram(values)
        self.assertEqual(counts.tolist(), [1, 1, 0, 0, 0, 1, 0, 0, 0, 2])
        self.assertEqual(audit.choose_threshold([0.2, 0.4, 0.4] + [0.1] * 8), 0.1)
        self.assertTrue(np.isfinite(audit.sigmoid([-1000, 1000])).all())


def verify_results():
    folder = audit.OUTPUT
    result = audit.read(folder / 'completion.json')
    assert result['status'] == 'completed'
    for name, digest in result['inputs_sha256'].items():
        assert audit.sha256(ROOT / name) == digest, name
    for name, digest in result['outputs_sha256'].items():
        assert audit.sha256(folder / name) == digest, name
    protocol = audit.read(folder / 'protocol.json')
    locked = audit.read(folder / 'threshold_locked.json')
    dev = np.load(folder / 'dev-metrics.npz')
    assert dev['raw'].shape == (11, 10972, len(audit.METRICS))
    selected = audit.choose_threshold(dev['raw'][:, :, audit.METRICS.index('rouge1_f1')].mean(axis=1))
    assert selected == locked['threshold'] == result['threshold']
    assert protocol['threshold_grid'] == list(audit.GRID)
    assert protocol['minimum_sentences'] == 1 and protocol['maximum_sentences'] == 2
    train = audit.read(folder / 'training-statistics.json')
    assert sum(train['oracle_count_documents'].values()) == 116663
    assert train['positive_sentences'] == 215681
    assert train['negative_sentences'] == 1227233
    assert abs(train['mean_oracle_sentences'] - 215681 / 116663) < 1e-12
    assert sum(train['positive_histogram']) == train['positive_sentences']
    assert sum(train['negative_histogram']) == train['negative_sentences']
    for split in ('dev', 'test'):
        manifest = audit.read(ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json')[split]
        with gzip.open(folder / f'{split}-predictions.jsonl.gz', 'rt', encoding='utf-8') as stream:
            predictions = [json.loads(line) for line in stream]
        assert [p['id'] for p in predictions] == manifest
        for p in predictions:
            assert p['threshold_selected'] == audit.decode(p['logits'], p['sentences'], selected)
            assert 1 <= len(p['threshold_selected']) <= 2
        scores = np.load(folder / f'{split}-metrics.npz')
        assert np.isfinite(scores['raw']).all() and np.isfinite(scores['cleaned']).all()
    print('PASS complete cohort, checksum, oracle statistics, locked validation selection and test predictions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', action='store_true')
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DecoderChecks)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.results:
        verify_results()
