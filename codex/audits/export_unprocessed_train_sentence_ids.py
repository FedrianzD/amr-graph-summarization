"""Export missing training sentence IDs, excluding externally parsed documents."""
import hashlib
import json
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/liputan6/processed/analysis_data_fixed.parquet'
DATABASE = ROOT / 'data/liputan6/amr_graphs/sqlite/train.sqlite'
EXTERNAL = ROOT / 'data/liputan6/amr_graphs/parsed_article_ids.jsonl'
OUT = ROOT / 'artifacts/data-preparation/unprocessed-after-merge'


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    external = set()
    external_rows = 0
    with EXTERNAL.open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if set(row) != {'id'} or not isinstance(row['id'], str) or not row['id'].isdigit():
                raise ValueError(f'Invalid external ID at line {number}')
            external.add(row['id'])
            external_rows += 1
    frame = pd.read_parquet(SOURCE, columns=['id', 'doc_id', 'sent_idx', 'split'])
    frame = frame.loc[frame['split'].astype(str).eq('train')].copy()
    frame['id'] = frame['id'].astype(str)
    frame['doc_id'] = frame['doc_id'].astype(str)
    indices = frame['sent_idx'].astype(int)
    if (frame['id'].duplicated().any() or not indices.eq(frame['sent_idx']).all()
            or indices.lt(0).any()
            or not frame['id'].eq(frame['doc_id'] + '_' + indices.astype(str)).all()):
        raise ValueError('Invalid/duplicate source sentence IDs')
    frame['sent_idx'] = indices
    print(f'Loaded {len(frame):,} source sentences and {len(external):,} externally parsed documents', flush=True)
    with sqlite3.connect(DATABASE.resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.execute('BEGIN')
        assert db.execute('PRAGMA quick_check').fetchall() == [('ok',)]
        invalid = db.execute("""SELECT COUNT(*) FROM graphs WHERE split='train' AND
            (sentence_id != doc_id || '_' || sent_idx OR length(trim(amr_penman))=0)""").fetchone()[0]
        assert invalid == 0, f'Invalid stored rows: {invalid}'
        stored = {row[0] for row in db.execute("SELECT sentence_id FROM graphs WHERE split='train'")}
    present = frame['id'].isin(stored)
    excluded = frame['doc_id'].isin(external)
    pending = frame.loc[~present & ~excluded].sort_values(['doc_id', 'sent_idx'])
    expected = set(frame.loc[~excluded, 'id']) - stored
    assert set(pending['id']) == expected
    assert not set(pending['doc_id']) & external
    assert not set(pending['id']) & stored
    OUT.mkdir(parents=True)
    output = OUT / 'unprocessed_train_sentence_ids.jsonl'
    with output.open('w', encoding='utf-8', newline='\n') as stream:
        for sid in pending['id']:
            stream.write(json.dumps({'id': sid}) + '\n')
    # Re-read the actual export and verify exact membership, order and uniqueness.
    with output.open(encoding='utf-8') as stream:
        written = [json.loads(line)['id'] for line in stream]
    assert written == pending['id'].tolist() and len(written) == len(set(written))
    train_docs = set(frame['doc_id'])
    stored_docs = set(frame.loc[present, 'doc_id'])
    pending_docs = set(pending['doc_id'])
    report = dict(source=str(SOURCE), database=str(DATABASE), external_log=str(EXTERNAL),
        scope='Full training split sentence inventory; cohort lock unchanged',
        source_train_documents=len(train_docs), source_train_sentences=len(frame),
        stored_train_sentences=len(stored), stored_source_sentences=int(present.sum()),
        stored_ids_outside_source=len(stored - set(frame['id'])),
        external_log_rows=external_rows, external_unique_documents=len(external),
        external_duplicate_rows=external_rows-len(external),
        external_documents_in_train=len(external & train_docs),
        external_documents_outside_train=sorted(external - train_docs),
        missing_sentences_excluded_as_externally_parsed=int((~present & excluded).sum()),
        unprocessed_sentences=len(pending), unprocessed_documents=len(pending_docs),
        partially_stored_pending_documents=len(pending_docs & stored_docs),
        unstarted_pending_documents=len(pending_docs - stored_docs),
        output=str(output), output_sha256=digest(output), source_sha256=digest(SOURCE),
        external_log_sha256=digest(EXTERNAL), database_sha256=digest(DATABASE),
        policy='Existing SQLite IDs count as processed; all sentences of external-log documents are excluded. AMR semantic correctness is not assessed.')
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
