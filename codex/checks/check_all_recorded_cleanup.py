"""Check overview cleanup columns and frozen legacy model extraction."""
import importlib.util
from pathlib import Path
import unittest
import csv
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'codex/maintenance'))
from annotate_experiment_labels import strip_label_columns
spec=importlib.util.spec_from_file_location('all_cleanup',ROOT/'codex/audits/cleanup_all_recorded_experiments.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


RESULTS = '--results' in sys.argv
if RESULTS:sys.argv.remove('--results')


class OverviewChecks(unittest.TestCase):
    def test_add_columns_preserve_original_and_missing_rows(self):
        text='# Record\n\n| Experiment | Changes from parent | Status | ROUGE-1 | ROUGE-2 | ROUGE-L | Train + dev time |\n|---|---|---|---:|---:|---:|---|\n| [E001](#e001) | Old baseline | Completed | 29.4242 | 14.3966 | 23.9066 | 00:10:00 |\n| [E011](#e011) | Future run | Not run | — | — | — | — |\n\n## Unrelated\nPreserve me.\n'
        results={'E001':{'status':'completed','cleaned':{'rouge1_f1':.30,'rouge2_f1':.15,'rougeL_f1':.24}}}
        updated=audit.update_overview(text,results,{})
        self.assertIn('Clean R1',updated)
        self.assertIn('| 29.4242 | 14.3966 | 23.9066 | 30.0000 | 15.0000 | 24.0000 |',updated)
        self.assertIn('| Not run | — | — | — | — | — | — | — |',updated)
        self.assertTrue(updated.endswith('## Unrelated\nPreserve me.\n'))
        self.assertEqual(audit.update_overview(updated,results,{}),updated)

    def test_catalog_is_complete(self):
        self.assertEqual(set(audit.catalog()),audit.EXPECTED_LABELS)
        self.assertEqual(len(audit.EXPECTED_LABELS),41)

    def test_legacy_classes_load_exact_saved_weights(self):
        for experiment in ('E001','E007'):
            folder=ROOT/'runs'/experiment/'s42'
            model,selector=audit.legacy_model(folder,'cpu')
            self.assertEqual(model.conv1.in_channels,768)
            self.assertEqual(model.head[0].in_features,512 if experiment=='E007' else 256)
            chosen=selector(audit.torch.tensor([1.,1.,1.]),['a b c','a b c','x y z'],2,True)
            self.assertEqual(chosen,[0,2])


    @unittest.skipUnless(RESULTS,'Use --results after the catalog audit finishes')
    def test_completed_scores_and_overview(self):
        out=audit.OUTPUT
        done=audit.read(out/'completion.json')
        self.assertEqual(done['status'],'completed')
        self.assertEqual(done['configurations'],41)
        self.assertEqual(done['completed_training_configurations'],38)
        self.assertTrue(done['no_training']);self.assertFalse(done['test_evaluated'])
        self.assertEqual(set(done['inference_reconstructed']),{f'E{i:03d}' for i in range(1,8)})
        self.assertEqual(audit.sha256(out/'checksums.json'),done['checksums_sha256'])
        for name,expected in audit.read(out/'checksums.json').items():self.assertEqual(audit.sha256(out/name),expected)
        for name,expected in audit.read(out/'provenance.json')['protected_inputs'].items():self.assertEqual(audit.sha256(name),expected)
        results=audit.read(out/'results.json');self.assertEqual(set(results),audit.EXPECTED_LABELS)
        with (out/'metrics.csv').open(encoding='utf-8',newline='') as stream:csv_rows=list(csv.DictReader(stream))
        self.assertEqual(len(csv_rows),82)
        text=(ROOT/'EXPERIMENTS.md').read_text(encoding='utf-8')
        section=text.split('## 1. All Experiments at a Glance')[1].split('## 2.')[0]
        for name,result in results.items():
            values=audit.np.load(out/f'{name.replace(" ","_")}.npz',allow_pickle=False)
            for version,key in (('raw','raw'),('cleaned','cleaned')):
                matrix=values[key]
                self.assertEqual(matrix.shape,(10972,9));self.assertTrue(audit.np.isfinite(matrix).all())
                means=matrix.mean(axis=0)
                row=next(r for r in csv_rows if r['experiment']==name and r['text']==version)
                for index,metric in enumerate(audit.METRICS):
                    self.assertLessEqual(abs(means[index]-result[version][metric]),1e-12)
                    self.assertLessEqual(abs(means[index]-float(row[metric])),1e-12)
                self.assertIn(f'{100*means[2]:.4f}',section)
                self.assertIn(f'{100*means[5]:.4f}',section)
                self.assertIn(f'{100*means[8]:.4f}',section)
            self.assertEqual(int(values['changed'].sum()),result['changed_documents'])
            self.assertIn(name,section)
            if result['raw_prediction_reconstructed']:
                self.assertTrue(Path(result['prediction_evidence']).is_file())
        self.assertNotIn('Launched 26 Oct 2026; input validation',section)
        self.assertIn('Clean R1',section)
        numeric_view=strip_label_columns(text)
        self.assertEqual(audit.update_overview(numeric_view,results,{}),numeric_view)
        tests=text.split('## 5. Held-Out Test Results')[1].split('## 6.')[0]
        self.assertNotIn('Clean R1',tests)

if __name__=='__main__':unittest.main()
