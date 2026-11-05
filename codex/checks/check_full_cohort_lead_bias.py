"""Behavior checks for full-cohort M1 label/position interventions."""
import importlib.util
from pathlib import Path
import csv
import gzip
import sys
import json
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('full_study', ROOT / 'codex/experiments/full_cohort_lead_bias.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
import torch
from torch_geometric.data import Data


RESULTS = '--results' in sys.argv
if RESULTS:
    sys.argv.remove('--results')


class StudyChecks(unittest.TestCase):
    def test_protocol_survives_json_roundtrip(self):
        self.assertEqual(json.loads(json.dumps(study.VARIANTS)), study.VARIANTS)

    def test_labels_keep_all_and_reject_invalid(self):
        self.assertEqual(study.validate_labels([3, 0, 2], 4), [0, 2, 3])
        self.assertEqual(study.validate_labels([], 1), [])
        for values in ([1], [-1], [0, 0], [True], ['0']):
            with self.assertRaises(ValueError):
                study.validate_labels(values, 1)

    def test_reference_bound_to_checkpoint(self):
        config = study.verify_reference(study.REFERENCE)
        self.assertEqual(config['training']['lr'], 1e-4)
        bad = json.loads(json.dumps(config))
        bad['training']['batch_size'] = 32
        with self.assertRaises(ValueError):
            study.validate_reference_config(bad)

    def test_decoder(self):
        sentences = ['a b c d', 'a b c e', 'x y z']
        self.assertEqual(study.select([1., 1., 1.], sentences), [0, 2])
        self.assertEqual(study.select([-3.], ['only sentence']), [0])
        with self.assertRaises(ValueError):
            study.select([float('nan')], ['only sentence'])

    def test_position_isolation_and_reload(self):
        graph = Data(x=torch.randn(3, 784), edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
                     edge_weight=torch.ones(4))
        changed = graph.clone()
        changed.x[:, 768:] += 5
        for mode, width, head_width in [('early', 784, 512), ('late', 768, 528), ('none', 768, 512)]:
            model = study.Scorer(mode).eval()
            self.assertEqual(model.conv1.in_channels, width)
            self.assertEqual(model.skip.in_features, width)
            self.assertEqual(model.head[0].in_features, head_width)
            captured = []
            handle = model.conv1.register_forward_pre_hook(lambda m, args: captured.append(args[0].detach().clone()))
            first, second = model(graph), model(changed)
            handle.remove()
            if mode != 'early':
                self.assertTrue(torch.equal(captured[0], captured[1]))
            if mode == 'none':
                self.assertTrue(torch.equal(first, second))
            else:
                self.assertFalse(torch.equal(first, second))
            model.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(sum(p.numel() for p in study.Scorer('early').parameters()), 534273)

    def test_synthetic_training_and_finite_boundary(self):
        graph = Data(x=torch.randn(3, 784), edge_index=torch.tensor([[0, 1], [1, 2]]), edge_weight=torch.ones(2))
        for mode in ('early', 'late', 'none'):
            model = study.Scorer(mode)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(graph), torch.tensor([1., 0., 1.]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            study.require_finite(torch.tensor([float('inf')]), 'fixture')


    @unittest.skipUnless(RESULTS, 'Use --results after the full study completes')
    def test_completed_result_integrity(self):
        output = study.OUTPUT
        completion = study.read(output / 'completion.json')
        self.assertEqual(completion['status'], 'completed')
        self.assertFalse(completion['test_evaluated'])
        self.assertTrue(completion['reference_checkpoint_unchanged'])
        self.assertEqual(completion['documents'], 10972)
        self.assertEqual(study.sha256(output / 'checksums.json'), completion['checksums_sha256'])
        self.assertEqual(study.sha256(output / 'protocol.json'), completion['protocol_sha256'])
        for name, expected in study.read(output / 'checksums.json').items():
            self.assertEqual(study.sha256(output / name), expected, name)
        manifest = study.read(output / 'split_manifest.json')
        locked = study.read(ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json')
        for split in ('train', 'dev', 'test'):
            self.assertEqual(manifest[split], locked[split])
        self.assertEqual(len(manifest['train']), 116663)
        matrices = {}
        for name in completion['configurations']:
            path = output / name
            matrix = study.np.load(path / 'document_metrics.npy', allow_pickle=False)
            self.assertEqual(matrix.shape, (10972, len(study.METRICS)))
            self.assertTrue(study.np.isfinite(matrix).all())
            matrices[name] = matrix
            with gzip.open(path / 'predictions_logits.jsonl.gz', 'rt', encoding='utf-8') as stream:
                rows = [json.loads(line) for line in stream]
            self.assertEqual([row['id'] for row in rows], manifest['dev'])
            for ordinal, row in enumerate(rows):
                self.assertEqual(row['selected_sentences'], sorted(set(row['selected_sentences'])))
                self.assertTrue(1 <= len(row['selected_sentences']) <= 2)
                self.assertTrue(study.np.array_equal(matrix[ordinal], [row['metrics'][key] for key in study.METRICS]))
            if name in study.VARIANTS:
                saved = study.read(path / 'summary.json')
                self.assertEqual(saved['epochs'], 10)
                checkpoint = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
                self.assertEqual(checkpoint['config'], study.read(path / 'config.json'))
                self.assertEqual(checkpoint['epoch'], saved['best_epoch'])
                model = study.Scorer(saved['position_mode'])
                model.load_state_dict(checkpoint['state_dict'], strict=True)
                self.assertTrue(all(torch.isfinite(t).all() for t in model.state_dict().values()))
                for metric in ('rouge1_f1', 'rouge2_f1', 'rougeL_f1'):
                    self.assertLessEqual(abs(matrix[:, study.METRICS.index(metric)].mean() - saved['dev_metrics'][metric]), 1e-12)
        protocol = study.read(output / 'protocol.json')
        self.assertEqual(study.sha256(study.REFERENCE / 'best.pt'), protocol['reference_checkpoint_sha256'])
        self.assertEqual(study.sha256(study.BUNDLE / 'bundle_manifest.json'), protocol['bundle_manifest_sha256'])
        self.assertEqual(study.sha256(ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json'), protocol['locked_manifest_sha256'])
        for filename, expected in protocol['sources'].items():
            self.assertEqual(study.sha256(ROOT / filename), expected)
        for filename, expected in protocol['reference_files'].items():
            self.assertEqual(study.sha256(study.REFERENCE / filename), expected)
        self.assertEqual(study.read(output / 'E024-baseline/reproduction.json')['status'], 'passed')
        with (output / 'paired_bootstrap.csv').open(encoding='utf-8', newline='') as stream:
            contrasts = [row for row in csv.DictReader(stream) if row['metric'] == 'rouge1_f1']
        self.assertEqual(len(contrasts), 8)
        rng = study.np.random.default_rng(42)
        draws = rng.integers(0, 10972, size=(2000, 10972))
        index = study.METRICS.index('rouge1_f1')
        for row in contrasts:
            delta = matrices[row['configuration']][:, index] - matrices[row['comparator']][:, index]
            sampled = study.np.concatenate([delta[draws[start:start+50]].mean(axis=1) for start in range(0, 2000, 50)])
            self.assertAlmostEqual(float(row['delta']), float(delta.mean()), places=12)
            self.assertAlmostEqual(float(row['low']), float(study.np.quantile(sampled, .025)), places=12)
            self.assertAlmostEqual(float(row['high']), float(study.np.quantile(sampled, .975)), places=12)
        document = (ROOT / 'EXPERIMENTS.md').read_text(encoding='utf-8')
        block = document.split('<!-- FULL-COHORT-LEAD-BIAS:BEGIN -->')[1].split('<!-- FULL-COHORT-LEAD-BIAS:END -->')[0]
        self.assertNotIn('Pending completion', block)
        for name, matrix in matrices.items():
            self.assertIn(name, block)
            self.assertIn(f'{100 * matrix[:, index].mean():.4f}', block)

if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
