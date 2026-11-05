"""Verify shared graph isolation, frozen challenger timing and notebook sections."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/liputan6'))
import torch
from torch_geometric.data import Data
import colab_study_session as session
import gcn_study_variants as variants
import run_gcn_study as old
import train_colab_followups as runner

# Actual graph intervention must not change the shared original or later runs.
n = 12
a = torch.ones(n, n) - torch.eye(n)
edges = a.nonzero().T.contiguous()
graph = Data(x=torch.randn(n, 784), y=torch.zeros(n), edge_index=edges,
             edge_weight=a[edges[0], edges[1]])
examples = {s: [dict(id='one', graph=graph)] for s in ('train', 'dev')}
separate = {s: [dict(e, graph=copy.copy(e['graph'])) for e in examples[s]] for s in examples}
config = json.loads((old.REFERENCE / 'config.json').read_text())
scope = old.model_scope()
scope['study_digest'] = runner.digest
variants.configure(scope, config, old.REFERENCE, {}, 'E053', separate)
assert graph.edge_index.shape[1] == n * (n - 1)
assert separate['train'][0]['graph'].edge_index.shape[1] < graph.edge_index.shape[1]
assert separate['train'][0]['graph'].x.data_ptr() == graph.x.data_ptr()

with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    historical = {f'E{i:03d}': dict(experiment=f'E{i:03d}', parameters=1,
                  dev_metrics={'rouge1_f1': .34}) for i in range(30, 37)}
    path = root / 'historical.json'
    path.write_text(json.dumps(historical))
    shared = dict(examples=examples)
    with patch.object(session, 'train', return_value=shared) as load:
        study = session.StudySession(root/'bundle', root/'results', old.REFERENCE, path)
        load.assert_called_once()
        assert load.call_args.kwargs['load_only'] is True
    # Freeze is impossible with missing candidate completions.
    try:
        study.freeze_challenger()
    except RuntimeError:
        pass
    else:
        raise AssertionError('Premature selection accepted')
    for e in ('E037', 'E038'):
        folder = study.output/e
        folder.mkdir()
        row = dict(experiment=e, parameters=1, dev_metrics={'rouge1_f1': .35 if e == 'E038' else .34})
        (folder/'training_summary.json').write_text(json.dumps(row))
    with patch.object(study, 'verify_completed'):
        assert study.freeze_challenger()['challenger'] == 'E038'
        (study.output/'E039').mkdir()
        assert study.freeze_challenger()['challenger'] == 'E038'
        (study.output/'frozen_challenger.json').unlink()
        try:
            study.freeze_challenger()
        except RuntimeError:
            pass
        else:
            raise AssertionError('Selection after replication accepted')

nb = json.loads((ROOT/'notebooks/liputan6/colab/train_gcn_colab_e037_e055.ipynb').read_text(encoding='utf-8'))
cells = nb['cells']
load_index = next(i for i,c in enumerate(cells) if c['id'] == 'load-shared-data')
for number in range(37, 56):
    e = f'e{number:03d}'
    index = next(i for i,c in enumerate(cells) if c['id'] == f'run-{e}')
    assert index > load_index and cells[index-1]['cell_type'] == 'markdown'
    assert cells[index-1]['id'] == f'{e}-description'
    assert f"study.run('{e.upper()}')" in ''.join(cells[index]['source'])
print('PASS shared tensor reuse, graph isolation, one-time loader, challenger freeze timing, 19 experiment sections')
