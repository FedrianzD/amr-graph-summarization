"""Validate all fifteen interventions and the exported standalone notebook."""
import copy
import io
import json
import sys
import tempfile
from pathlib import Path
import contextlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/liputan6'))
sys.path.insert(0, str(ROOT / 'codex/tools'))
import torch
from torch_geometric.data import Data, Batch
import gcn_study_variants as v
import run_gcn_study as old
import train_colab_followups as runner
from build_colab_study_notebook import build

torch.set_num_threads(2)
parent = old.read(old.REFERENCE / 'config.json')
scope = old.model_scope()
scope.update(study_digest=runner.digest, DEVICE='cpu')
cells = {c['id']: ''.join(c['source']) for c in old.read(old.BUNDLE / 'train_gcn.source.ipynb')['cells'] if c['cell_type'] == 'code'}
training = v.transform_training(cells['training'].replace('    atomic_checkpoint(OUTPUT / "last.pt", checkpoint)\n', ''))
graphs = []
for n in (1, 4, 9):
    a = torch.ones(n, n) - torch.eye(n)
    edges = a.nonzero().T.contiguous()
    y = torch.zeros(n); y[0] = 1
    graphs.append(Data(x=torch.randn(n, 784), y=y, edge_index=edges, edge_weight=a[edges[0], edges[1]]))
examples = [{'id': str(i), 'graph': g, 'sentences': ['cats eat fish'] * g.num_nodes, 'reference': 'cats eat fish', 'gold': [0]} for i, g in enumerate(graphs)]
for experiment, change in v.COLAB_VARIANTS.items():
    config = copy.deepcopy(parent)
    scope['SentenceScorer'] = old.model_scope()['SentenceScorer']
    scope.update(LEARNING_RATE=1e-4, EPOCHS=10, BATCH_SIZE=16)
    data = copy.deepcopy({'train': examples, 'dev': examples})
    v.configure(scope, config, old.REFERENCE, {}, experiment, data)
    assert config['training']['lr'] == change.get('lr', 1e-4)
    assert config['model']['dropout'] == change.get('dropout', .3)
    assert config['model']['hidden'] == change.get('hidden', 256)
    assert config['training']['weight_decay'] == change.get('weight_decay', 0.)
    assert config['selection'] == parent['selection'] and config['oracle'] == parent['oracle']
    rng = torch.get_rng_state().clone()
    v.preflight(scope, config, data)
    assert torch.equal(rng, torch.get_rng_state())
    model = scope['model_from_config'](config).eval()
    assert sum(p.numel() for p in model.parameters()) == v.parameter_count(config)
    with torch.no_grad():
        assert torch.allclose(model(Batch.from_data_list(graphs)), torch.cat([model(g) for g in graphs]), atol=1e-6)
    with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        scope.update(OUTPUT=Path(temp), DEVICE='cpu', MODEL_VARIANT='layernorm', config=config,
                     train=data['train'], validation=data['dev'], BATCH_SIZE=3,
                     pos_weight=torch.tensor(1227233/215681), FROZEN_RUN=old.BUNDLE)
        exec(compile(training, experiment, 'exec'), scope)
        assert len(scope['history']) == 10
        checkpoint = torch.load(Path(temp) / 'best.pt', weights_only=True)
        scope['model_from_config'](config).load_state_dict(checkpoint['state_dict'], strict=True)
        assert all(torch.isfinite(t).all() for t in checkpoint['state_dict'].values())
    print('PASS', experiment, change)

for k in (5, 8):
    a = torch.ones(12, 12) - torch.eye(12)
    expected = torch.zeros_like(a)
    for i in range(12):
        for j in [j for j in range(12) if j != i][:k]:
            expected[i, j] = expected[j, i] = 1
    assert torch.equal(v.top3_union(a, k), expected)

# Colab paths/package versions must be portable but scientific drift must fail.
portable = copy.deepcopy(parent)
portable['features'] = {'train': ['/content/input.pt']}
portable['packages'] = {'torch': 'colab'}
check_scope = old.model_scope()
check_scope.update(LEARNING_RATE=1e-4, EXPERIMENT_ID='E041', RUN_TEST_EVALUATION=False)
runner.validate_e024_reference(check_scope, portable, old.REFERENCE,
    old.read(old.BUNDLE / 'split_manifest.json'), old.read(old.BUNDLE / 'bundle_manifest.json'), old.BUNDLE)
portable['selection']['top_k'] = 3
try:
    runner.validate_e024_reference(check_scope, portable, old.REFERENCE,
        old.read(old.BUNDLE / 'split_manifest.json'), old.read(old.BUNDLE / 'bundle_manifest.json'), old.BUNDLE)
except AssertionError:
    pass
else:
    raise AssertionError('Scientific config drift accepted')
build()
nb = json.loads((ROOT / 'notebooks/liputan6/colab/train_gcn_colab_e037_e055.ipynb').read_text(encoding='utf-8'))
for c in nb['cells']:
    if c['cell_type'] == 'code':
        compile(''.join(c['source']), c['id'], 'exec')
print('PASS fifteen ten-epoch smoke runs, strict reload, parameter counts, RNG preservation, graph ties, portable reference, notebook syntax')
