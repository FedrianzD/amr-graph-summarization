"""Synthetic checks for E022 cohort eligibility and parent-equivalent labels."""
import importlib.util
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile

root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('all_amr', root / 'scripts/liputan6/prepare_colab_all_amr.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
nb = json.loads((root / 'runs/E019/s42/train_gcn.source.ipynb').read_text(encoding='utf-8'))
cells = {c['id']: ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}
scope = {'__name__': '__test__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
for name in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
    exec(compile(cells[name], name, 'exec'), scope)
settings = scope['ORACLE_SETTINGS']
for sentences, reference in [(['cats eat fish', 'dogs eat meat', 'cats sleep'], 'cats eat fish cats sleep'),
                              (['same text', 'same text'], 'same text'),
                              (['nothing matches', 'other words'], 'zzz'),
                              (['one sentence'], 'one sentence')]:
    assert module.oracle(('doc', sentences, reference, settings))[1] == scope['greedy_oracle'](sentences, reference)
with tempfile.TemporaryDirectory() as temporary:
    base = Path(temporary)
    (base / 'train').mkdir()
    for doc_id in ('1', '2', '3', '4'):
        (base / 'train' / f'{doc_id}.json').write_text(json.dumps({'clean_article': [['a'], ['b']]}))
    db_path = base / 'train.sqlite'
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute('CREATE TABLE graphs (doc_id TEXT, sent_idx INTEGER, sentence_id TEXT, split TEXT)')
        for doc_id, indices in [('1', [0, 1]), ('2', [0]), ('3', [0, 2]), ('4', [0, 1]), ('99', [0, 1])]:
            db.executemany('INSERT INTO graphs VALUES (?, ?, ?, ?)',
                           [(doc_id, i, f'{doc_id}_{i}', 'train') for i in indices])
    manifest, report = module.audit({'source_root': str(base), 'train_amr_db': str(db_path)},
                                    {'train': ['4'], 'dev': ['dev'], 'test': ['test']})
    assert manifest == {'train': ['4', '1'], 'dev': ['dev'], 'test': ['test']}
    assert report['excluded'] == {'incomplete_or_misaligned': 2, 'not_canonical_train': 1}
    assert report['train_documents'] == 2 and report['additional_documents'] == 1
model = scope['model_from_config'](json.loads((root / 'runs/E019/s42/config.json').read_text()))
assert sum(p.numel() for p in model.parameters()) == 534273
print('PASS E022: exact AMR completeness; canonical train only; parent subset/order; split disjointness; greedy labels match frozen E019; 534273-parameter architecture.')
