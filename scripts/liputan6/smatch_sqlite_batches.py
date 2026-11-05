"""Standalone notebook implementation: SQLite AMRs -> resumable batched NPZ."""
import csv
import hashlib
import io
import json
import logging
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import sqlite3
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing, contextmanager
from importlib.metadata import version

import numpy as np
import pandas as pd
import penman
import smatch


def safe_id(doc_id):
    doc_id = str(doc_id)
    if not doc_id or doc_id in ('.', '..') or any(c in doc_id for c in '/\\:\x00'):
        raise ValueError(f'Unsafe document ID: {doc_id!r}')
    return doc_id


def validate(matrix, n=None):
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or (n is not None and matrix.shape != (n, n)):
        raise ValueError(f'Wrong matrix shape: {matrix.shape}; expected sentence count={n}')
    if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1+1e-5).any():
        raise ValueError('SMATCH matrix has nonfinite/out-of-range weights')
    if not np.allclose(matrix, matrix.T, atol=1e-6, rtol=0) or not np.allclose(np.diag(matrix), 0, atol=1e-7, rtol=0):
        raise ValueError('SMATCH matrix must be symmetric with zero diagonal')
    return matrix


def readonly_db(path):
    connection = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    if connection.execute("SELECT value FROM storage_metadata WHERE key='schema_version'").fetchone() != ('amr-documents-v1',):
        connection.close()
        raise ValueError('Expected parser SQLite schema amr-documents-v1')
    return connection


def expected_counts(split, source_root=None, source_table=None):
    if source_root is not None:
        paths = sorted((Path(source_root) / split).glob('*.json'))
        expected = {}
        for number, path in enumerate(paths, 1):
            document = json.loads(path.read_text(encoding='utf-8-sig'))
            count = len(document['clean_article'])
            if count < 1:
                raise ValueError(f'Empty canonical document: {path}')
            expected[safe_id(path.stem)] = count
            if number % 10000 == 0:
                print(f'ALIGNMENT {split}: {number:,} canonical documents', flush=True)
    elif source_table is not None:
        frame = pd.read_parquet(source_table, columns=['id', 'split'])
        ids = frame.loc[frame['split'] == split, 'id'].astype(str)
        pieces = ids.str.rsplit('_', n=1, expand=True)
        if pieces.shape[1] != 2:
            raise ValueError('Expected sentence IDs doc_id_sent_idx')
        pieces.columns = ['doc_id', 'index']
        pieces['index'] = pd.to_numeric(pieces['index'], errors='raise')
        if (pieces['index'] < 0).any() or (pieces['index'] % 1 != 0).any() or pieces.duplicated().any():
            raise ValueError('Invalid/duplicate source sentence indices')
        groups = pieces.groupby('doc_id')['index'].agg(['count', 'min', 'max'])
        if ((groups['min'] != 0) | (groups['max'] != groups['count']-1)).any():
            raise ValueError('Source sentence indices must be exactly 0..n-1')
        expected = {safe_id(doc): int(row['count']) for doc, row in groups.iterrows()}
    else:
        raise ValueError('Set SOURCE_ROOT or SOURCE_TABLE: SQLite alone cannot detect missing trailing sentences')
    if not expected:
        raise ValueError(f'No source alignment for {split}')
    return expected


@contextmanager
def exclusive(path):
    with path.open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.write(b'0'); lock.flush(); lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def archive_members(archive):
    result = {}
    for member in archive.infolist():
        if not member.filename.endswith('.npy') or '/' in member.filename or '\\' in member.filename:
            raise ValueError(f'Unexpected NPZ member: {member.filename}')
        doc_id = safe_id(member.filename[:-4])
        if doc_id in result:
            raise ValueError(f'Duplicate NPZ key: {doc_id}')
        result[doc_id] = member
    return result


def merged_npz(output, additions):
    """Stream old members to a new archive; replace only after full validation."""
    output = Path(output)
    handle, temporary_name = tempfile.mkstemp(prefix=output.stem + '-', suffix='.npz.tmp', dir=output.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as target:
            if output.exists():
                with zipfile.ZipFile(output) as old:
                    members = archive_members(old)
                    if set(members) & set(additions):
                        raise ValueError('Refusing to replace existing NPZ keys')
                    for member in members.values():
                        with old.open(member) as src, target.open(member.filename, 'w', force_zip64=True) as dst:
                            shutil.copyfileobj(src, dst, 1024*1024)
            for doc_id, path in additions.items():
                safe_id(doc_id)
                validate(np.load(path, allow_pickle=False))
                target.write(path, doc_id + '.npy')
        with zipfile.ZipFile(temporary) as check:
            members = archive_members(check)
            for doc_id, member in members.items():
                with check.open(member) as src:
                    validate(np.load(io.BytesIO(src.read()), allow_pickle=False))
        with temporary.open('r+b') as completed:
            os.fsync(completed.fileno())
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def compute_one(task):
    database, split, doc_id, n, stage, seed = task
    logging.getLogger('penman').setLevel(logging.ERROR)
    try:
        with closing(readonly_db(database)) as db:
            rows = db.execute('SELECT sent_idx,sentence_id,amr_penman FROM graphs WHERE split=? AND doc_id=? ORDER BY sent_idx', (split, doc_id)).fetchall()
        if [row[0] for row in rows] != list(range(n)):
            raise ValueError('Incomplete/misaligned AMR sentence indices')
        signature = hashlib.sha256(json.dumps({'rows': rows, 'seed': seed, 'iterations': smatch.iteration_num,
            'smatch_version': version('smatch'), 'penman_version': version('penman')}, sort_keys=True).encode()).hexdigest()
        stage = Path(stage)
        matrix_path, receipt = stage / f'{doc_id}.npy', stage / f'{doc_id}.json'
        recorded = json.loads(receipt.read_text()) if receipt.exists() else {}
        if matrix_path.exists() and recorded.get('signature') == signature:
            if hashlib.sha256(matrix_path.read_bytes()).hexdigest() != recorded.get('matrix_sha256'):
                raise ValueError('Pending matrix checksum mismatch')
            validate(np.load(matrix_path, allow_pickle=False), n)
            return {'doc_id': doc_id, 'status': 'reused', 'path': str(matrix_path), 'error': ''}
        strings = []
        for index, sentence_id, content in rows:
            graphs = penman.loads(content)
            if sentence_id != f'{doc_id}_{index}' or len(graphs) != 1 or not graphs[0].triples or graphs[0].top is None:
                raise ValueError(f'Invalid AMR graph/ID: {sentence_id}')
            stored_id = graphs[0].metadata.get('id')
            if stored_id is not None and stored_id != sentence_id:
                raise ValueError(f'Graph metadata ID differs: {sentence_id}')
            formatted = penman.format(penman.configure(graphs[0]))
            strings.append(' '.join(line.strip() for line in formatted.splitlines()
                                    if line.strip() and not line.lstrip().startswith('#')))
        random.seed(int(hashlib.sha256(f'{seed}/{split}/{doc_id}'.encode()).hexdigest()[:16], 16))
        matrix = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(i+1, n):
                try:
                    best, first, second = smatch.get_amr_match(strings[i], strings[j], sent_num=1)
                    matrix[i, j] = matrix[j, i] = smatch.compute_f(best, first, second)[2]
                finally:
                    smatch.match_triple_dict.clear()
        validate(matrix, n)
        temporary = matrix_path.with_suffix('.npy.tmp')
        with temporary.open('wb') as stream:
            np.save(stream, matrix, allow_pickle=False)
        validate(np.load(temporary, allow_pickle=False), n)
        os.replace(temporary, matrix_path)
        temporary_receipt = receipt.with_suffix('.json.tmp')
        temporary_receipt.write_text(json.dumps({'signature': signature,
            'matrix_sha256': hashlib.sha256(matrix_path.read_bytes()).hexdigest()}), encoding='utf-8')
        os.replace(temporary_receipt, receipt)
        return {'doc_id': doc_id, 'status': 'written', 'path': str(matrix_path), 'error': ''}
    except Exception as error:
        return {'doc_id': doc_id, 'status': 'error', 'path': '', 'error': f'{type(error).__name__}: {error}'}


def process_split(split, database, current_npz, output_root, expected, batch_documents=1000,
                  workers=1, max_documents=None, seed=42, stop_on_error=True):
    if batch_documents < 1 or workers < 1 or (max_documents is not None and max_documents < 1):
        raise ValueError('Batch size/workers/document limit must be positive')
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / f'{split}.npz'
    with exclusive(output_root / f'{split}.npz.lock'):
        if not output.exists() and current_npz is not None:
            source = Path(current_npz)
            if not source.is_file():
                raise FileNotFoundError(f'Current NPZ not found: {source}')
            temporary = output.with_suffix('.seed.tmp')
            shutil.copyfile(source, temporary)
            with zipfile.ZipFile(temporary) as archive:
                archive_members(archive)
            os.replace(temporary, output)
        existing = set()
        if output.exists():
            print(f'Validating/resuming {output}', flush=True)
            with zipfile.ZipFile(output) as archive:
                for doc_id, member in archive_members(archive).items():
                    with archive.open(member) as stream:
                        validate(np.load(io.BytesIO(stream.read()), allow_pickle=False), expected.get(doc_id))
                    existing.add(doc_id)
        with closing(readonly_db(database)) as db:
            statistics = {str(row[0]): row[1:] for row in db.execute('''SELECT doc_id,COUNT(*),COUNT(DISTINCT sent_idx),MIN(sent_idx),MAX(sent_idx),
                SUM(CASE WHEN sentence_id != doc_id || '_' || sent_idx OR length(trim(amr_penman))=0 THEN 1 ELSE 0 END)
                FROM graphs WHERE split=? GROUP BY doc_id''', (split,))}
        missing, incomplete = [], []
        for doc_id, n in expected.items():
            safe_id(doc_id)
            if doc_id in existing:
                continue
            if statistics.get(doc_id) != (n, n, 0, n-1, 0):
                incomplete.append({'doc_id': doc_id, 'expected_sentences': n, 'actual': statistics.get(doc_id)})
            else:
                missing.append(doc_id)
        missing.sort(key=lambda key: (not key.isdigit(), int(key) if key.isdigit() else key))
        if max_documents is not None:
            missing = missing[:max_documents]
        (output_root / f'incomplete_{split}.json').write_text(json.dumps(incomplete, indent=2))
        print(f'{split}: existing={len(existing):,}; missing complete={len(missing):,}; incomplete/no graphs={len(incomplete):,}', flush=True)
        stage = output_root / '.pending' / split
        stage.mkdir(parents=True, exist_ok=True)
        all_results = []
        for offset in range(0, len(missing), batch_documents):
            ids = missing[offset:offset+batch_documents]
            print(f'BATCH {offset//batch_documents+1}: computing {len(ids):,} documents', flush=True)
            tasks = [(str(database), split, doc_id, expected[doc_id], str(stage), seed) for doc_id in ids]
            if workers == 1:
                iterator = map(compute_one, tasks)
                executor = None
            else:
                # Linux notebooks inherit inline functions under fork. Windows uses serial mode.
                if os.name == 'nt':
                    raise ValueError('Windows notebook: set MAX_WORKERS=1; GCP/Kaggle support process workers')
                executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork'))
                futures = [executor.submit(compute_one, task) for task in tasks]
                iterator = (future.result() for future in as_completed(futures))
            results = []
            last_log = time.monotonic()
            try:
                for result in iterator:
                    results.append(result)
                    if len(results) == 1 or len(results) == len(ids) or time.monotonic()-last_log >= 30:
                        print(f'SMATCH batch: {len(results):,}/{len(ids):,}; errors={sum(r["status"]=="error" for r in results)}', flush=True)
                        last_log = time.monotonic()
            finally:
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=True)
            additions = {row['doc_id']: Path(row['path']) for row in results if row['status'] != 'error'}
            if additions:
                print(f'MERGE: {len(additions):,} matrices -> {output}', flush=True)
                merged_npz(output, additions)
                existing.update(additions)
                print(f'SAVED: {len(existing):,} total NPZ documents', flush=True)
            all_results.extend(results)
            with (output_root / f'build_log_{split}.jsonl').open('a', encoding='utf-8') as log:
                for result in results:
                    log.write(json.dumps(result) + '\n')
            if stop_on_error and any(row['status'] == 'error' for row in results):
                raise RuntimeError(f'{split}: batch errors; successful matrices were merged. See build_log_{split}.jsonl')
        return {'output': str(output), 'available': len(existing), 'computed': sum(r['status']=='written' for r in all_results),
                'reused_pending': sum(r['status']=='reused' for r in all_results),
                'errors': sum(r['status']=='error' for r in all_results), 'incomplete': len(incomplete)}
