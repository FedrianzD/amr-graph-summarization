"""Audit a friend's legacy AMR export and optionally merge missing rows atomically."""
import argparse
import hashlib
import json
import logging
import sqlite3
from pathlib import Path

import penman
import torch
from penman.models.noop import NoOpModel

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'data/liputan6/amr_graphs/sqlite'
OUT = ROOT / 'artifacts/data-preparation/feature-merge'
MODEL = NoOpModel()
logging.getLogger('penman').setLevel(logging.ERROR)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--accept-known-sentence-mismatch', action='store_true',
                        help='Preserve the user-approved mismatched AMR metadata in document 296803')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    source = BASE / 'train.pt'
    database = BASE / 'train.sqlite'
    config = json.loads((ROOT / 'runs/E007/s42/config.json').read_text())
    canonical = Path(config['source_root']) / 'train'
    records = torch.load(source, map_location='cpu', weights_only=True)
    assert isinstance(records, list) and records
    report = dict(source=str(source), source_sha256=digest(source), documents=len(records),
                  graphs=0, identical=0, new_graphs=0, new_documents=0, issues=[], warnings=[])
    rows, seen = [], set()
    db = sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)
    report['before'] = db.execute("SELECT COUNT(*),COUNT(DISTINCT doc_id) FROM graphs WHERE split='train'").fetchone()
    for number, record in enumerate(records, 1):
        doc = str(record['id'])
        try:
            assert doc.isdigit() and doc not in seen, 'Invalid/duplicate document ID'
            seen.add(doc)
            sentences, graphs = record['sentences'], record['amr']
            original = json.loads((canonical / f'{doc}.json').read_text(encoding='utf-8-sig'))['clean_article']
            original = [' '.join(s) if isinstance(s, list) else s for s in original]
            assert sentences == original, 'Canonical sentence mismatch'
            assert len(sentences) == len(graphs) and graphs, 'Sentence/AMR count mismatch'
            stored = {i: (sid, text) for i, sid, text in db.execute(
                "SELECT sent_idx,sentence_id,amr_penman FROM graphs WHERE split='train' AND doc_id=?", (doc,))}
            assert all(0 <= i < len(sentences) for i in stored), 'Existing index outside canonical document'
            report['new_documents'] += not bool(stored)
            for index, (sentence, text) in enumerate(zip(sentences, graphs)):
                parsed = penman.loads(text, model=MODEL)
                assert len(parsed) == 1 and parsed[0].triples, f'Invalid graph {index}'
                graph = parsed[0]
                if graph.metadata.get('snt') != sentence:
                    if args.accept_known_sentence_mismatch and doc == '296803':
                        report['warnings'].append(dict(doc_id=doc, sent_idx=index,
                            issue='AMR sentence mismatch retained by explicit user request',
                            canonical_sentence=sentence, amr_sentence=graph.metadata.get('snt')))
                    else:
                        raise ValueError(f'AMR sentence mismatch {index}')
                # Legacy parser IDs reset within batches; list position is canonical.
                graph.metadata['id'] = sid = f'{doc}_{index}'
                serialized = penman.encode(graph, model=MODEL) + '\n'
                decoded = penman.decode(serialized, model=MODEL)
                assert (graph.top, graph.triples, graph.metadata) == (decoded.top, decoded.triples, decoded.metadata)
                report['graphs'] += 1
                if index in stored:
                    old_sid, old_text = stored[index]
                    old = penman.decode(old_text, model=MODEL)
                    assert old_sid == sid and (old.top, old.triples, old.metadata) == (graph.top, graph.triples, graph.metadata), f'Conflicting existing graph {index}'
                    report['identical'] += 1
                else:
                    rows.append(('train', doc, index, sid, serialized))
                    report['new_graphs'] += 1
        except Exception as exc:
            report['issues'].append(dict(doc_id=doc, error=str(exc)))
        if number % 1000 == 0:
            print(f'Audited {number}/{len(records)}; issues={len(report["issues"])}', flush=True)
    db.close()
    report['applied'] = False
    (OUT / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'issues'}, indent=2), flush=True)
    if report['issues']:
        print('Issues:', json.dumps(report['issues'][:10]), flush=True)
        raise ValueError('Audit failed; database unchanged. See report.json')
    if args.apply and rows:
        backup = OUT / 'train.before_merge.sqlite'
        if backup.exists():
            raise FileExistsError(backup)
        with sqlite3.connect(database) as target:
            with sqlite3.connect(backup) as saved:
                target.backup(saved)
            report['backup'] = str(backup)
            report['backup_sha256'] = digest(backup)
            target.execute('BEGIN IMMEDIATE')
            assert target.execute("SELECT COUNT(*),COUNT(DISTINCT doc_id) FROM graphs WHERE split='train'").fetchone() == tuple(report['before'])
            target.executemany('INSERT INTO graphs VALUES (?,?,?,?,?)', rows)
            for split, doc, index, sid, text in rows:
                assert target.execute('SELECT sentence_id,amr_penman FROM graphs WHERE split=? AND doc_id=? AND sent_idx=?', (split, doc, index)).fetchone() == (sid, text)
            assert target.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
        with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as final:
            report['after'] = final.execute("SELECT COUNT(*),COUNT(DISTINCT doc_id) FROM graphs WHERE split='train'").fetchone()
            assert report['after'][0] == report['before'][0] + len(rows)
            assert report['after'][1] == report['before'][1] + report['new_documents']
        report['applied'] = True
        report['database_sha256'] = digest(database)
        (OUT / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
