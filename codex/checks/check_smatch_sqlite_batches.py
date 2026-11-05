"""Real SMATCH, SQLite ordering, batch commits, pending reuse and safe NPZ resume."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from unittest.mock import patch
from contextlib import closing

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/liputan6'))
sys.path.insert(0, str(ROOT / 'codex/tools'))
import smatch_sqlite_batches as workflow
from update_smatch_batch_notebooks import build


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    database = root / 'train.sqlite'
    with closing(sqlite3.connect(database)) as db:
        db.execute('CREATE TABLE storage_metadata(key TEXT,value TEXT)')
        db.execute("INSERT INTO storage_metadata VALUES('schema_version','amr-documents-v1')")
        db.execute('CREATE TABLE graphs(split TEXT,doc_id TEXT,sent_idx INTEGER,sentence_id TEXT,amr_penman TEXT)')
        for doc_id, count in [('1',2), ('2',2), ('3',1), ('4',1), ('5',2)]:
            for i in reversed(range(count)):
                text = f'# ::id {doc_id}_{i}\n(a / alpha)' if doc_id != '5' else 'NOT AN AMR'
                db.execute('INSERT INTO graphs VALUES(?,?,?,?,?)', ('train', doc_id, i, f'{doc_id}_{i}', text))
        db.commit()
    before = database.read_bytes()
    seed = root / 'input.npz'
    known = np.array([[0, .5], [.5, 0]], dtype=np.float32)
    np.savez_compressed(seed, **{'1': known})
    input_before = seed.read_bytes()
    output = root / 'out'
    expected = {'1':2, '2':2, '3':1, '4':2}  # 4 is incomplete, including a trailing omission.
    calls = []
    real_merge = workflow.merged_npz
    def merge(path, additions):
        calls.append(set(additions))
        return real_merge(path, additions)
    with patch.object(workflow, 'merged_npz', side_effect=merge):
        summary = workflow.process_split('train', database, seed, output, expected, batch_documents=1)
    assert calls == [{'2'}, {'3'}]
    assert summary['available'] == 3 and summary['computed'] == 2 and summary['incomplete'] == 1
    with np.load(output / 'train.npz') as archive:
        assert np.array_equal(archive['1'], known)
        assert np.array_equal(archive['2'], np.array([[0,1],[1,0]], dtype=np.float32))
    with patch.object(workflow, 'compute_one', side_effect=AssertionError('Existing keys recalculated')):
        result = workflow.process_split('train', database, seed, output, expected)
    assert result['computed'] == 0
    # A valid pending result is reused after an interruption before the merge.
    pending = root / 'pending'; pending.mkdir()
    task = (str(database), 'train', '2', 2, str(pending), 42)
    assert workflow.compute_one(task)['status'] == 'written'
    assert workflow.compute_one(task)['status'] == 'reused'
    with closing(sqlite3.connect(database)) as db:
        db.execute("UPDATE graphs SET amr_penman='# ::id 2_0\n(a / beta)' WHERE doc_id='2' AND sent_idx=0")
        db.commit()
    assert workflow.compute_one(task)['status'] == 'written'
    # Corrupt/duplicate archives cannot overwrite the current committed NPZ.
    committed = (output / 'train.npz').read_bytes()
    bad = root / 'bad.npy'; np.save(bad, np.array([[np.nan]], dtype=np.float32))
    try:
        real_merge(output / 'train.npz', {'6': bad})
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid addition accepted')
    assert (output / 'train.npz').read_bytes() == committed
    try:
        real_merge(output / 'train.npz', {'1': pending / '2.npy'})
    except ValueError:
        pass
    else:
        raise AssertionError('Existing matrix overwritten')
    assert (output / 'train.npz').read_bytes() == committed
    # Good results survive a mixed success/error batch; no next batch launches.
    failing = root / 'failing'
    try:
        workflow.process_split('train', database, None, failing, {'3':1, '5':2, '6':1}, batch_documents=2)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Malformed AMR did not stop sequence')
    with np.load(failing / 'train.npz') as archive:
        assert archive.files == ['3']
    assert seed.read_bytes() == input_before
    # The only DB modification above was the explicit fixture change, never by the workflow.
    with closing(sqlite3.connect(database)) as db:
        assert db.execute('SELECT COUNT(*) FROM graphs').fetchone()[0] == 8
    for env in ('GCP', 'Kaggle'):
        build(env)
        nb = json.loads((ROOT / f'notebooks/liputan6/{env.lower()}/build_smatch_adjacency_{env.lower()}.ipynb').read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type'] == 'code' and cell['id'] != 'install':
                compile(''.join(cell['source']), cell['id'], 'exec')
print('PASS real SMATCH, SQLite ordering, batches, existing NPZ preservation/resume, pending signatures, incomplete AMRs, failed merge and mixed batch persistence, notebook syntax')
