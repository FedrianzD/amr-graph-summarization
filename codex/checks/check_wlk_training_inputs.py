"""Exercise WLK replacement with source/order/corruption failures on tiny inputs."""
import hashlib
import json
from pathlib import Path
import sqlite3
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/liputan6'))
from lock_training_dataset import digest, ordered_hash
from wlk_training_inputs import WLKInputs


def write(path, obj):
    path.write_text(json.dumps(obj))


class WLKInputChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = {'train': ['1'], 'dev': ['2'], 'test': ['3']}
        self.report = {'source_root': str(self.root), 'database_root': str(self.root),
                       'code_sha256': {}, 'splits': {}}
        self.matrix = np.array([[0, .25], [.25, 0]], dtype=np.float32)
        lock = {}
        for split, doc in (('train', '1'), ('dev', '2')):
            (self.root / split).mkdir()
            source = self.root / split / f'{doc}.json'
            write(source, {'clean_article': [['first'], ['second']]})
            rows = [[i, f'{doc}_{i}', f'# ::id {doc}_{i}\n(a / alpha)'] for i in range(2)]
            db = sqlite3.connect(self.root / f'{split}.sqlite')
            db.execute('CREATE TABLE graphs(split TEXT,doc_id TEXT,sent_idx INTEGER,sentence_id TEXT,amr_penman TEXT)')
            db.executemany('INSERT INTO graphs VALUES(?,?,?,?,?)', [(split, doc, *r) for r in rows])
            db.commit()
            db.close()
            h = hashlib.sha256()
            for row in rows:
                h.update(json.dumps(row, ensure_ascii=False, separators=(',', ':')).encode() + b'\n')
            record = dict(doc_id=doc, sentence_count=2, source_json_sha256=digest(source),
                          amr_rows_sha256=h.hexdigest(), matrix_sha256=hashlib.sha256(self.matrix.tobytes()).hexdigest())
            receipt = self.root / f'{split}_inputs.jsonl'
            receipt.write_text(json.dumps(record) + '\n')
            archive = self.root / f'{split}.npz'
            np.savez_compressed(archive, **{doc: self.matrix})
            info = dict(documents=1, inputs_sha256=digest(receipt), npz_sha256=digest(archive))
            for field in ('source_json', 'amr_rows'):
                info[f'{field}_ordered_sha256'] = ordered_hash([record[f'{field}_sha256']])
                if split == 'train':
                    lock[f'{field}_ordered_sha256'] = info[f'{field}_ordered_sha256']
            self.report['splits'][split] = info
        write(self.root / 'lock.json', lock)
        write(self.root / 'split_manifest.json', self.manifest)
        self.report.update(manifest_sha256=digest(self.root / 'split_manifest.json'),
                           lock_sha256=digest(self.root / 'lock.json'))
        write(self.root / 'build_report.json', self.report)
        # Cohort-lock behavior is separately tested against the real 116,663 IDs.
        self.verifier = patch('wlk_training_inputs.load_locked_train_ids')
        self.verifier.start()
        self.inputs = WLKInputs(self.root, self.manifest)

    def tearDown(self):
        self.inputs.close()
        self.verifier.stop()
        self.temp.cleanup()

    def test_exact_replacement_and_complete_consumption(self):
        out = self.root / 'output'
        out.mkdir()
        with self.assertRaisesRegex(ValueError, 'Not every'):
            self.inputs.finish(out)
        for split, doc in (('train', '1'), ('dev', '2')):
            np.testing.assert_array_equal(self.inputs.matrix(split, doc, ['first', 'second']), self.matrix)
        self.inputs.finish(out)
        self.assertTrue((out / 'wlk_consumption.json').is_file())
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.inputs.matrix('train', '1', ['first', 'second'])

    def test_sentence_order(self):
        with self.assertRaisesRegex(ValueError, 'sentence order'):
            self.inputs.matrix('train', '1', ['second', 'first'])

    def test_source_changed_or_missing(self):
        write(self.root / 'train/1.json', {'clean_article': [['changed']]})
        with self.assertRaisesRegex(ValueError, 'Canonical source changed'):
            self.inputs.matrix('train', '1', ['first', 'second'])
        (self.root / 'train/1.json').unlink()
        with self.assertRaises(FileNotFoundError):
            self.inputs.matrix('train', '1', ['first', 'second'])

    def test_amr_changed_and_incomplete(self):
        db = sqlite3.connect(self.root / 'train.sqlite')
        db.execute("UPDATE graphs SET amr_penman='changed' WHERE sent_idx=0")
        db.commit()
        with self.assertRaisesRegex(ValueError, 'AMR source changed'):
            self.inputs.matrix('train', '1', ['first', 'second'])
        db.execute('DELETE FROM graphs WHERE sent_idx=0')
        db.commit()
        db.close()
        with self.assertRaisesRegex(ValueError, 'Incomplete/misaligned'):
            self.inputs.matrix('train', '1', ['first', 'second'])

    def test_matrix_and_archive_corruption(self):
        self.inputs.records['train']['1']['matrix_sha256'] = 'bad'
        with self.assertRaisesRegex(ValueError, 'matrix checksum'):
            self.inputs.matrix('train', '1', ['first', 'second'])
        self.inputs.close()
        (self.root / 'train.npz').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'archive/input receipt'):
            WLKInputs(self.root, self.manifest)

    def test_cohort_order_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'cohorts/order'):
            WLKInputs(self.root, {**self.manifest, 'train': ['9']})

    def test_rematch_no_verbatlas_policy_and_receipt(self):
        upstream = self.root / 'source_snapshot/upstream'
        upstream.mkdir(parents=True)
        from rematch_metric import DEFAULT_SOURCE, EXPECTED
        for name in EXPECTED:
            shutil.copy2(DEFAULT_SOURCE / name, upstream / name)
        self.report.update(metric='rematch-no-verbatlas', policy={'verbatlas': False},
            upstream={'verbatlas': False, 'mapping_file_loaded': False, 'files': EXPECTED})
        write(self.root / 'build_report.json', self.report)
        inputs = WLKInputs(self.root, self.manifest)
        try:
            for split, doc in (('train', '1'), ('dev', '2')):
                np.testing.assert_array_equal(inputs.matrix(split, doc, ['first', 'second']), self.matrix)
            out = self.root / 'rematch_output'
            out.mkdir()
            receipt = inputs.finish(out)
            self.assertEqual(receipt['metric'], 'rematch-no-verbatlas')
            self.assertTrue((out / 'rematch_consumption.json').is_file())
            self.assertFalse((out / 'wlk_consumption.json').exists())
        finally:
            inputs.close()
        self.report['policy']['verbatlas'] = True
        write(self.root / 'build_report.json', self.report)
        with self.assertRaisesRegex(ValueError, 'no-VerbAtlas policy mismatch'):
            WLKInputs(self.root, self.manifest)


if __name__ == '__main__':
    unittest.main()
