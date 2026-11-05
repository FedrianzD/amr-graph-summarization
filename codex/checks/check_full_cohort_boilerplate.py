"""Checks for the conservative saved-summary boilerplate experiment."""
import importlib.util
from pathlib import Path
import unittest
import csv
import gzip
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('clean_study', ROOT / 'codex/audits/postprocess_full_cohort_lead_bias.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


RESULTS = '--results' in sys.argv
if RESULTS:
    sys.argv.remove('--results')


class CleanerChecks(unittest.TestCase):
    def test_canonical_prefix_and_punctuation_variants(self):
        for prefix in ('Liputan6 . com , Jakarta : ', 'Liputan6.com, Jakarta: ', ' liputan6 . COM , JAKARTA : '):
            self.assertEqual(study.clean_sentence(prefix + 'Isi berita.', 0), 'Isi berita.')

    def test_preserve_other_cities_and_nonprefix_mentions(self):
        for text in ('Liputan6 . com , Bandung : Isi berita.', 'Berita Liputan6.com, Jakarta: berikutnya.', 'Jakarta : Isi berita.'):
            self.assertEqual(study.clean_sentence(text, 0), text)
        text = 'Liputan6 . com , Jakarta : Isi berita.'
        self.assertEqual(study.clean_sentence(text, 1), text)

    def test_prefix_only_and_empty_content(self):
        text = 'Liputan6 . com , Jakarta : '
        self.assertEqual(study.clean_sentence(text, 0), text)
        self.assertEqual(study.clean_sentence('', 0), '')

    def test_selection_and_order_unchanged(self):
        sentences = ['Liputan6 . com , Jakarta : Kalimat satu.', 'Kalimat dua.', 'Kalimat tiga.']
        chosen = [0, 2]
        self.assertEqual(study.render(sentences, chosen, False), 'Liputan6 . com , Jakarta : Kalimat satu. Kalimat tiga.')
        self.assertEqual(study.render(sentences, chosen, True), 'Kalimat satu. Kalimat tiga.')
        self.assertEqual(chosen, [0, 2])
        self.assertEqual(study.render(sentences, [2], True), 'Kalimat tiga.')

    def test_paired_bootstrap_preserves_document_pairs(self):
        before = study.np.zeros((4, 9))
        after = before + .125
        result = study.paired_deltas(before, after, study.np.array([[0, 1, 1, 3], [3, 3, 0, 2]]))
        for row in result:
            self.assertEqual((row['delta'], row['low'], row['high']), (.125, .125, .125))


    @unittest.skipUnless(RESULTS, 'Use --results after rescoring completes')
    def test_completed_comparison(self):
        output = study.OUTPUT
        done = study.read(output / 'completion.json')
        self.assertEqual(done['status'], 'completed')
        self.assertTrue(done['original_results_unchanged'])
        self.assertEqual(study.sha256(output / 'checksums.json'), done['checksums_sha256'])
        for name, expected in study.read(output / 'checksums.json').items():
            self.assertEqual(study.sha256(output / name), expected)
        manifest = study.read(study.STUDY / 'split_manifest.json')
        documents = []
        for doc in manifest['dev']:
            data = study.read(study.SOURCE / f'{doc}.json')
            documents.append(([' '.join(t) for t in data['clean_article']], ' '.join(' '.join(t) for t in data['clean_summary'])))
        with (output / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
            means = list(csv.DictReader(stream))
        with (output / 'paired_bootstrap.csv').open(encoding='utf-8', newline='') as stream:
            intervals = list(csv.DictReader(stream))
        draws = study.np.random.default_rng(42).integers(0, 10972, size=(2000, 10972))
        for name in done['configurations']:
            with gzip.open(study.STUDY / name / 'predictions_logits.jsonl.gz', 'rt', encoding='utf-8') as stream:
                old = [json.loads(line) for line in stream]
            with gzip.open(output / f'{name}.jsonl.gz', 'rt', encoding='utf-8') as stream:
                new = [json.loads(line) for line in stream]
            self.assertEqual([r['id'] for r in new], manifest['dev'])
            arrays = study.np.load(output / f'{name}.npz', allow_pickle=False)
            raw, clean = arrays['raw'], arrays['cleaned']
            self.assertEqual(raw.shape, (10972, 9))
            self.assertEqual(raw.shape, clean.shape)
            self.assertTrue(study.np.isfinite(raw).all() and study.np.isfinite(clean).all())
            for i, (a, b) in enumerate(zip(old, new)):
                self.assertEqual(a['selected_sentences'], b['selected_sentences'])
                self.assertEqual(a['summary'], b['raw_summary'])
                self.assertEqual(study.render(documents[i][0], b['selected_sentences'], True), b['cleaned_summary'])
                self.assertTrue(study.np.array_equal(raw[i], [b['raw_metrics'][k] for k in study.METRICS]))
                self.assertTrue(study.np.array_equal(clean[i], [b['cleaned_metrics'][k] for k in study.METRICS]))
                self.assertTrue(all(abs(raw[i,j]-a['metrics'][k]) <= 1e-12 for j,k in enumerate(study.METRICS)))
                if i % 500 == 0:
                    for text, actual in ((b['raw_summary'], raw[i]), (b['cleaned_summary'], clean[i])):
                        scores = study.SCORER.score(documents[i][1], text)
                        expected = [v for r in ('rouge1', 'rouge2', 'rougeL') for v in (scores[r].precision, scores[r].recall, scores[r].fmeasure)]
                        self.assertTrue(study.np.allclose(actual, expected, rtol=0, atol=1e-12))
            for text, array in (('raw', raw), ('cleaned', clean)):
                row = next(r for r in means if r['configuration'] == name and r['text'] == text)
                self.assertEqual(int(row['changed_documents']), sum(r['changed'] for r in new))
                self.assertTrue(all(abs(float(row[k])-array[:,j].mean()) <= 1e-12 for j,k in enumerate(study.METRICS)))
            delta = clean[:,2] - raw[:,2]
            samples = study.np.concatenate([delta[draws[start:start+50]].mean(axis=1) for start in range(0, 2000, 50)])
            row = next(r for r in intervals if r['configuration'] == name and r['metric'] == 'rouge1_f1')
            for key, expected in (('delta', delta.mean()), ('low', study.np.quantile(samples, .025)), ('high', study.np.quantile(samples, .975))):
                self.assertLessEqual(abs(float(row[key])-expected), 1e-12)

if __name__ == '__main__':
    unittest.main()
