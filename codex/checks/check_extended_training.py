"""E023 changes only epoch budget; check guards and actual 20-epoch training."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('followups', ROOT / 'scripts/liputan6/train_colab_followups.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
bundle = ROOT / 'artifacts/E022/inputs'
reference = ROOT / 'runs/E022/s42'
read = lambda path: json.loads(path.read_text(encoding='utf-8'))
nb = read(bundle / 'train_gcn.source.ipynb')
cells = {c['id']: ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}
scope = {'__name__': '__e023_test__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
for name in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
    exec(compile(cells[name], name, 'exec'), scope)
config = read(reference / 'config.json')
manifest, report = read(bundle / 'split_manifest.json'), read(bundle / 'bundle_manifest.json')
for mutation in ('cohort', 'optimizer', 'trigrams'):
    wrong, wrong_scope, wrong_manifest = copy.deepcopy(config), dict(scope), copy.deepcopy(manifest)
    if mutation == 'cohort':
        wrong_manifest['train'][0], wrong_manifest['train'][1] = wrong_manifest['train'][1], wrong_manifest['train'][0]
    elif mutation == 'optimizer':
        wrong['training']['weight_decay'] = .0001
    else:
        wrong_scope['TRIGRAM_BLOCKING'] = False
    try:
        runner.configure_e023(wrong_scope, wrong, reference, wrong_manifest, report, bundle)
    except AssertionError:
        pass
    else:
        raise AssertionError(f'Unexpected acceptance of {mutation}')
updated = copy.deepcopy(config)
runner.configure_e023(scope, updated, reference, manifest, report, bundle)
assert scope['EPOCHS'] == updated['training']['epochs'] == 20
comparison = copy.deepcopy(updated)
comparison['training']['epochs'] = 10
comparison['execution'] = config['execution']
assert comparison == config
torch = scope['torch']
torch.set_num_threads(2)
from torch_geometric.data import Data
graph = Data(x=torch.randn(3, 784), edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
             edge_weight=torch.tensor([.4, .4, .6, .6]), y=torch.tensor([1., 0., 1.]))
example = {'id': 'synthetic', 'graph': graph, 'sentences': ['cats eat fish', 'dogs bark loudly', 'cats sleep'],
           'reference': 'cats eat fish cats sleep', 'gold': [0, 2]}
with tempfile.TemporaryDirectory() as temporary:
    scope.update(OUTPUT=Path(temporary), DEVICE='cpu', MODEL_VARIANT='layernorm',
                 ARCHITECTURE=updated['architecture'], FROZEN_RUN=bundle, config=updated,
                 train=[example], validation=[example], pos_weight=torch.tensor(5.690037601828626))
    training = cells['training'].replace('POSITION_DIM * HIDDEN_DIM * (3 if MODEL_VARIANT == "gatv2" else 2)',
                                         'POSITION_DIM * HIDDEN_DIM * 2')
    training = training.replace('    atomic_checkpoint(OUTPUT / "last.pt", checkpoint)\n', '')
    exec(compile(training, 'E023-synthetic-training', 'exec'), scope)
    assert len(scope['history']) == 20 and scope['history'][-1]['epoch'] == 20
    best = torch.load(Path(temporary) / 'best.pt', map_location='cpu', weights_only=True)
    scope['model_from_config'](best['config']).load_state_dict(best['state_dict'], strict=True)
    assert not (Path(temporary) / 'last.pt').exists()
    assert all(torch.isfinite(t).all() for t in best['state_dict'].values())
print('PASS E023: exact E022 cohort/protocol, only epochs 10->20, guard rejection, actual 20-epoch smoke, finite checkpoint reload.')
