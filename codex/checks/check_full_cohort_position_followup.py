"""Checks for learned late position, historical E027 reuse and document PE dropout."""
import importlib.util
from pathlib import Path
import unittest
import csv
import gzip
import json
import sys
from unittest.mock import patch
import torch
from torch_geometric.data import Data, Batch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('followup', ROOT / 'codex/experiments/full_cohort_position_followup.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def graph():
    return Data(x=torch.randn(3, 784), edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
                edge_weight=torch.ones(4), sentence_position=torch.arange(3))


RESULTS = '--results' in sys.argv
if RESULTS:
    sys.argv.remove('--results')


class PositionChecks(unittest.TestCase):
    def test_table_learns_and_clamps(self):
        for mode in ('learned-early', 'learned-late'):
            model = study.PositionScorer(mode, 8)
            self.assertTrue(torch.equal(model.position_embedding.weight.detach(), study.sinusoidal(8)))
            data = graph(); data.sentence_position[-1] = 100
            initial = model.position_embedding.weight.detach().clone()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(data), torch.tensor([0., 1., 0.]))
            loss.backward()
            gradient = model.position_embedding.weight.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)
            self.assertGreater(float(gradient[-1].abs().sum()), 0)
            optimizer.step()
            self.assertFalse(torch.equal(initial, model.position_embedding.weight.detach()))
            data.sentence_position[0] = -1
            with self.assertRaises(ValueError):model(data)

    def test_document_dropout_and_eval(self):
        a, b = graph(), graph()
        data = Batch.from_data_list([a,b]); original = data.x.clone()
        self.assertEqual(data.sentence_position.tolist(), [0,1,2,0,1,2])
        model = study.PositionScorer('dropout30', 8).train()
        captured = []
        handle = model.conv1.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().clone()))
        with patch.object(study.torch,'rand',return_value=torch.tensor([.1,.9])):
            model(data)
        self.assertTrue(torch.equal(captured[0][:,:768], original[:,:768]))
        self.assertEqual(int(captured[0][:3,768:].count_nonzero()),0)
        self.assertTrue(torch.equal(captured[0][3:,768:],original[3:,768:]))
        self.assertTrue(torch.equal(data.x, original))
        model.eval()
        with patch.object(study.torch,'rand') as random:
            model(data);random.assert_not_called()
        self.assertTrue(torch.equal(captured[-1], original))
        handle.remove()

    def test_late_gcn_content_only_and_strict_reload(self):
        model = study.PositionScorer('learned-late', 8).eval(); data=graph()
        self.assertEqual(model.conv1.in_channels,768)
        self.assertEqual(model.skip.in_features,768)
        self.assertEqual(model.head[0].in_features,528)
        self.assertFalse(any('gate' in name for name,_ in model.named_parameters()))
        model.load_state_dict(model.state_dict(),strict=True)
        first=model(data)
        data.x[:,768:]+=100
        self.assertTrue(torch.equal(first,model(data)))

    def test_historical_e027_reconstruction(self):
        checkpoint=torch.load(study.E027/'best.pt',map_location='cpu',weights_only=True)
        model=study.PositionScorer('learned-early',checkpoint['config']['position_encoding']['num_embeddings'])
        model.load_state_dict(checkpoint['state_dict'],strict=True)
        self.assertEqual(sum(p.numel() for p in model.parameters()),540769)
        self.assertEqual(study.read(study.E027/'training_summary.json')['status'],'completed')
        saved = study.verify_e027(study.base.verify_reference(study.base.REFERENCE), study.read(study.base.BUNDLE/'split_manifest.json'))
        self.assertEqual(saved['position_encoding']['num_embeddings'],406)


    @unittest.skipUnless(RESULTS, 'Use --results after the two training runs finish')
    def test_completed_results(self):
        out=study.OUTPUT
        done=study.read(out/'completion.json');protocol=study.read(out/'protocol.json')
        self.assertEqual(done['status'],'completed')
        self.assertTrue(done['original_results_unchanged'])
        self.assertFalse(done['test_evaluated']);self.assertFalse(done['gate_used'])
        self.assertEqual(study.sha256(out/'protocol.json'),done['protocol_sha256'])
        self.assertEqual(study.sha256(out/'checksums.json'),done['checksums_sha256'])
        for name,expected in study.read(out/'checksums.json').items():
            self.assertEqual(study.sha256(out/name),expected)
        for name,expected in protocol['protected_existing'].items():
            self.assertEqual(study.sha256(name),expected)
        for name,expected in protocol['sources'].items():
            self.assertEqual(study.sha256(ROOT/name),expected)
        manifest=study.read(out/'split_manifest.json')
        locked=study.read(ROOT/'datasets/locks/liputan6_train_116663/split_manifest.json')
        for split in ('train','dev','test'):self.assertEqual(manifest[split],locked[split])
        count=study.read(out/'position_table.json')['num_embeddings']
        matrices={name:study.comparator_matrices(name) for name in ('E024-baseline','E057-late-position')}
        for name in study.COMPARATORS:
            folder=out/name
            versions={text:study.np.load(folder/f'document_metrics_{text}.npy',allow_pickle=False) for text in ('raw','cleaned')}
            matrices[name]=versions
            for matrix in versions.values():
                self.assertEqual(matrix.shape,(10972,len(study.base.METRICS)))
                self.assertTrue(study.np.isfinite(matrix).all())
            self.assertTrue(study.np.array_equal(versions['raw'][:,9:],versions['cleaned'][:,9:]))
            with gzip.open(folder/'predictions_logits.jsonl.gz','rt',encoding='utf-8') as stream:
                predictions=[json.loads(line) for line in stream]
            self.assertEqual([r['id'] for r in predictions],manifest['dev'])
            for i,row in enumerate(predictions):
                for text in ('raw','cleaned'):
                    self.assertTrue(study.np.array_equal(versions[text][i],[row[f'{text}_metrics'][k] for k in study.base.METRICS]))
            if name=='E027-learned-early':
                self.assertEqual(study.read(folder/'evaluation.json')['historical_reproduction'],'passed')
                path=study.E027;mode='learned-early';saved=study.read(path/'training_summary.json')
            else:
                path=folder;saved=study.read(path/'summary.json');mode=saved['position_mode']
                self.assertEqual(saved['epochs'],10)
                for filename,expected in saved['artifact_sha256'].items():self.assertEqual(study.sha256(path/filename),expected)
                if mode=='learned-late':self.assertGreater(saved['position_table_change_l2'],0)
            checkpoint=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
            self.assertEqual(checkpoint['config'],study.read(path/'config.json'))
            self.assertEqual(checkpoint['epoch'],saved['best_epoch'])
            model=study.PositionScorer(mode,count);model.load_state_dict(checkpoint['state_dict'],strict=True)
            self.assertTrue(all(torch.isfinite(t).all() for t in model.state_dict().values()))
            for metric in ('rouge1_f1','rouge2_f1','rougeL_f1'):
                self.assertLessEqual(abs(versions['raw'][:,study.base.METRICS.index(metric)].mean()-saved['dev_metrics'][metric]),1e-12)
        with (out/'paired_bootstrap.csv').open(encoding='utf-8',newline='') as stream:
            intervals=[r for r in csv.DictReader(stream) if r['metric']=='rouge1_f1']
        self.assertEqual(len(intervals),6)
        draws=study.np.random.default_rng(42).integers(0,10972,size=(2000,10972))
        for row in intervals:
            delta=matrices[row['configuration']][row['text']][:,2]-matrices[row['comparator']][row['text']][:,2]
            samples=study.np.concatenate([delta[draws[start:start+50]].mean(axis=1) for start in range(0,2000,50)])
            for key,expected in (('delta',delta.mean()),('low',study.np.quantile(samples,.025)),('high',study.np.quantile(samples,.975))):
                self.assertLessEqual(abs(float(row[key])-expected),1e-12)
        text=(ROOT/'EXPERIMENTS.md').read_text(encoding='utf-8').split('<!-- POSITION-FOLLOWUP:BEGIN -->')[1].split('<!-- POSITION-FOLLOWUP:END -->')[0]
        self.assertIn('Status: completed',text)
        for name,versions in matrices.items():
            self.assertIn(name,text)
            self.assertIn(f'{100*versions["raw"][:,2].mean():.4f}',text)
            self.assertIn(f'{100*versions["cleaned"][:,2].mean():.4f}',text)

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
