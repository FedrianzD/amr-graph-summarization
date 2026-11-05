"""Verify training-label attribution and preserve every existing numeric cell."""
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('labels',ROOT/'codex/maintenance/annotate_experiment_labels.py')
labels=importlib.util.module_from_spec(spec);spec.loader.exec_module(labels)
CONFIGS={
 'E001':{'oracle':{'algorithm':'greedy-best-improvement','max_sentences':None}},
 'E007':{'oracle':{'algorithm':'greedy-best-improvement','max_sentences':2}},
 'E024':{'oracle':{'algorithm':'greedy-best-improvement','max_sentences':2}},
 'E021':{'oracle':{'algorithm':'canonical-extractive_summary','max_sentences':None}},
 'E056':{'oracle':{'algorithm':'canonical-extractive_summary','max_sentences':None}},
 'E059':{'oracle':{'algorithm':'greedy-best-improvement','max_sentences':2}}}


class LabelChecks(unittest.TestCase):
    def test_source_and_planned_labels(self):
        self.assertIn('uncapped',labels.training_label('E001',CONFIGS))
        self.assertIn('max 2',labels.training_label('E024-baseline',CONFIGS))
        for name in ('E021','E056-dataset-labels'):
            self.assertIn('Original dataset',labels.training_label(name,CONFIGS))
            self.assertIn('extractive_summary',labels.training_label(name,CONFIGS))
        self.assertEqual(labels.training_label('LEAD-2',CONFIGS),'No training')
        self.assertTrue(labels.training_label('E011',CONFIGS).startswith('Planned:'))
        self.assertTrue(labels.training_label('E045',CONFIGS).startswith('Planned:'))
        with self.assertRaises(ValueError):labels.training_label('E999',CONFIGS)

    def test_table_roundtrip_and_idempotency(self):
        text='Intro\n\n| Experiment | Status | Raw R1 | Clean R1 |\n|---|---|---:|---:|\n| [E021](#e021) | Completed | 34.5616 | 35.0000 |\n| [E011](#e011) | Not run | — | — |\n\n| Configuration | R1 F1 |\n|---|---:|\n| E059-learned-late-position | 34.8560 |\n\nEnd\n'
        result=labels.annotate_tables(text,CONFIGS)
        self.assertIn('| Experiment | Training labels | Status',result)
        self.assertIn('Original dataset',result)
        self.assertIn('| 34.5616 | 35.0000 |',result)
        self.assertEqual(labels.strip_label_columns(result),text)
        self.assertEqual(labels.annotate_tables(result,CONFIGS),result)


if __name__=='__main__':unittest.main()
