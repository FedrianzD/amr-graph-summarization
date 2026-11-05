"""Validate local setup, provenance, shared loader and E037-E055 cell parity."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/liputan6'))
sys.path.insert(0, str(ROOT / 'codex/tools'))
from build_local_study_notebook import build
import colab_study_session as session

build()
local = json.loads((ROOT / 'notebooks/liputan6/local/train_gcn_local_e037_e055.ipynb').read_text(encoding='utf-8'))
colab = json.loads((ROOT / 'notebooks/liputan6/colab/train_gcn_colab_e037_e055.ipynb').read_text(encoding='utf-8'))
cells = {c['id']: ''.join(c['source']) for c in local['cells']}
for c in local['cells']:
    if c['cell_type'] == 'code':
        compile(cells[c['id']], c['id'], 'exec')
assert local['metadata']['kernelspec']['name'] == 'generate_amr'
assert 'google.colab' not in ''.join(cells.values())
assert 'pip' not in ''.join(cells[c['id']] for c in local['cells'] if c['cell_type'] == 'code')
experiment_cells = lambda nb: [c for c in nb['cells'] if c['id'].startswith('run-e') or c['id'].endswith('-description')]
assert experiment_cells(local) == experiment_cells(colab)
assert len(experiment_cells(local)) == 38
scope = {}
with patch.object(sys, 'prefix', 'C:/wrong-env'):
    try:
        exec(cells['local-setup'], scope)
    except RuntimeError as error:
        assert 'generate_amr' in str(error)
    else:
        raise AssertionError('Wrong kernel accepted')

# Real local paths and metadata; mock only the expensive full-cohort loader.
with tempfile.TemporaryDirectory(dir=ROOT / 'artifacts') as directory:
    results = Path(directory) / 'results'
    scope = dict(PROJECT_ROOT=ROOT, BUNDLE=ROOT/'artifacts/E022/inputs',
                 REFERENCE=ROOT/'runs/E024/smatch-s42',
                 RESULTS=results, json=json)
    with patch.object(session, 'train', return_value={'examples': {}}) as load:
        exec(cells['load-shared-data'], scope)
        load.assert_called_once()
        assert load.call_args.kwargs['load_only'] is True
        argv = load.call_args.args[0]
        assert argv[argv.index('--platform')+1] == 'local'
        assert scope['study'].platform == 'local'
    historical = results/'historical_candidates.json'
    evidence = json.loads(historical.read_text())
    assert len(evidence) == 7 and set(evidence) == {f'E{i:03d}' for i in range(30, 37)}
    evidence['E030']['parameters'] += 1
    historical.write_text(json.dumps(evidence))
    with patch.object(session, 'train') as load:
        try:
            exec(cells['load-shared-data'], scope)
        except ValueError as error:
            assert 'Historical candidate results changed' in str(error)
        else:
            raise AssertionError('Changed historical evidence accepted')
        load.assert_not_called()
print('PASS local kernel guard, syntax, 19 section parity, one shared load, local provenance and historical drift rejection')
