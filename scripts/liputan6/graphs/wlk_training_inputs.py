"""Verified WLK/REMATCH adjacency replacement for frozen sentence-feature bundles."""
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import zipfile

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402
project_layout.add_script_dirs()

from build_wlk_adjacency import validate_matrix
from lock_training_dataset import digest, load_locked_train_ids, ordered_hash


class WLKInputs:
    def __init__(self, root, manifest):
        self.root = Path(root).resolve()
        load_locked_train_ids(manifest_path=self.root / 'split_manifest.json')
        self.manifest = json.loads((self.root / 'split_manifest.json').read_text())
        if self.manifest != manifest:
            raise ValueError('WLK and feature-bundle cohorts/order differ')
        self.report = json.loads((self.root / 'build_report.json').read_text())
        self.metric = self.report.get('metric', 'wlk')
        if self.metric not in ('wlk', 'rematch-no-verbatlas'):
            raise ValueError(f'Unsupported adjacency metric: {self.metric}')
        self.prefix = 'wlk' if self.metric == 'wlk' else 'rematch'
        if self.metric == 'rematch-no-verbatlas':
            if (self.report['policy']['verbatlas'] is not False
                    or self.report['upstream']['verbatlas'] is not False
                    or self.report['upstream']['mapping_file_loaded'] is not False):
                raise ValueError('REMATCH no-VerbAtlas policy mismatch')
            for name, expected in self.report['upstream']['files'].items():
                if digest(self.root / 'source_snapshot/upstream' / name) != expected:
                    raise ValueError(f'REMATCH upstream snapshot changed: {name}')
        self.lock = json.loads((self.root / 'lock.json').read_text())
        load_locked_train_ids(self.root)
        for name, field in (('split_manifest.json', 'manifest_sha256'), ('lock.json', 'lock_sha256')):
            if digest(self.root / name) != self.report[field]:
                raise ValueError(f'WLK provenance checksum mismatch: {name}')
        for name, expected in self.report['code_sha256'].items():
            if digest(self.root / 'source_snapshot' / name) != expected:
                raise ValueError(f'WLK generator snapshot changed: {name}')
        self.archives, self.records, self.databases = {}, {}, {}
        self.consumed = {'train': set(), 'dev': set()}
        self.source = Path(self.report['source_root'])
        self.database_root = Path(self.report['database_root'])
        try:
            for split in ('train', 'dev'):
                info = self.report['splits'][split]
                inputs = self.root / f'{split}_inputs.jsonl'
                archive = self.root / f'{split}.npz'
                if digest(inputs) != info['inputs_sha256'] or digest(archive) != info['npz_sha256']:
                    raise ValueError(f'WLK archive/input receipt changed: {split}')
                with inputs.open() as stream:
                    records = [json.loads(line) for line in stream]
                if [r['doc_id'] for r in records] != manifest[split] or len(records) != info['documents']:
                    raise ValueError(f'WLK receipt IDs/order mismatch: {split}')
                for field in ('source_json', 'amr_rows'):
                    actual = ordered_hash([r[f'{field}_sha256'] for r in records])
                    if actual != info[f'{field}_ordered_sha256']:
                        raise ValueError(f'WLK input fingerprint mismatch: {split}/{field}')
                    if split == 'train' and actual != self.lock[f'{field}_ordered_sha256']:
                        raise ValueError(f'WLK inputs differ from authoritative lock: {field}')
                self.records[split] = {r['doc_id']: r for r in records}
                self.archives[split] = zipfile.ZipFile(archive)
                if self.archives[split].namelist() != [f'{doc}.npy' for doc in manifest[split]]:
                    raise ValueError(f'WLK archive membership/order mismatch: {split}')
                self.databases[split] = sqlite3.connect(
                    (self.database_root / f'{split}.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
        except BaseException:
            self.close()
            raise

    def matrix(self, split, doc_id, sentences):
        if doc_id in self.consumed[split]:
            raise ValueError(f'Duplicate WLK document consumption: {split}/{doc_id}')
        record = self.records[split][doc_id]
        n = record['sentence_count']
        raw = (self.source / split / f'{doc_id}.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != record['source_json_sha256']:
            raise ValueError(f'Canonical source changed: {split}/{doc_id}')
        canonical = json.loads(raw.decode('utf-8-sig'))['clean_article']
        if [' '.join(tokens) for tokens in canonical] != sentences or len(sentences) != n:
            raise ValueError(f'WLK/feature sentence order or text mismatch: {split}/{doc_id}')
        rows = self.databases[split].execute(
            'SELECT sent_idx,sentence_id,amr_penman FROM graphs WHERE split=? AND doc_id=? ORDER BY sent_idx',
            (split, doc_id)).fetchall()
        if [r[0] for r in rows] != list(range(n)) or any(r[1] != f'{doc_id}_{r[0]}' for r in rows):
            raise ValueError(f'Incomplete/misaligned AMRs: {split}/{doc_id}')
        h = hashlib.sha256()
        for row in rows:
            h.update(json.dumps(list(row), ensure_ascii=False, separators=(',', ':')).encode() + b'\n')
        if h.hexdigest() != record['amr_rows_sha256']:
            raise ValueError(f'AMR source changed: {split}/{doc_id}')
        with self.archives[split].open(f'{doc_id}.npy') as member:
            matrix = np.lib.format.read_array(member, allow_pickle=False)
            if member.read(1):
                raise ValueError(f'Trailing WLK matrix data: {split}/{doc_id}')
        validate_matrix(matrix, n)
        if hashlib.sha256(matrix.tobytes()).hexdigest() != record['matrix_sha256']:
            raise ValueError(f'WLK matrix checksum mismatch: {split}/{doc_id}')
        self.consumed[split].add(doc_id)
        return matrix

    def finish(self, output):
        for split in ('train', 'dev'):
            if self.consumed[split] != set(self.manifest[split]):
                raise ValueError(f'Not every locked WLK matrix was consumed: {split}')
        output = Path(output)
        for name in ('build_report.json', 'lock.json', 'split_manifest.json'):
            shutil.copy2(self.root / name, output / f'{self.prefix}_{name}')
        if (self.root / 'source_snapshot').is_dir():
            shutil.copytree(self.root / 'source_snapshot', output / f'{self.prefix}_adjacency_source_snapshot')
        receipt = {
            'root': str(self.root), 'build_report_sha256': digest(self.root / 'build_report.json'),
            'manifest_sha256': digest(self.root / 'split_manifest.json'),
            'lock_sha256': digest(self.root / 'lock.json'),
            'splits': {s: self.report['splits'][s] for s in ('train', 'dev')},
            'source_root': str(self.source), 'database_root': str(self.database_root),
            'verification': 'Every canonical article, ordered AMR row fingerprint, sentence order, matrix shape/value/hash verified; exact locked cohorts',
        }
        receipt['metric'] = self.metric
        (output / f'{self.prefix}_consumption.json').write_text(json.dumps(receipt, indent=2) + '\n')
        return receipt

    def close(self):
        for archive in self.archives.values():
            archive.close()
        for database in self.databases.values():
            database.close()
