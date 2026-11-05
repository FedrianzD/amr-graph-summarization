"""Validate E029 against completed E024 and the frozen E019 50k cohort."""
import copy
import importlib.util
import json
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('runner', root / 'scripts/liputan6/train_colab_followups.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
read = lambda path: json.loads(path.read_text(encoding='utf-8'))
reference = root / 'runs/E024/smatch-s42'
bundle = root / 'artifacts/E016/inputs'
config = read(root / 'runs/E019/s42/config.json')
manifest = read(bundle / 'split_manifest.json')
report = read(bundle / 'bundle_manifest.json')
nb = read(bundle / 'train_gcn.source.ipynb')
scope = {'__name__': '__e029_check__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
for cell in nb['cells']:
    if cell['cell_type'] == 'code' and cell['id'] in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
        exec(compile(''.join(cell['source']), cell['id'], 'exec'), scope)
scope['LEARNING_RATE'] = 1e-4
runner.configure_e029(scope, config, reference, manifest, report, bundle)
runner.configure_e029(scope, copy.deepcopy(config),
                      root / 'runs/E024/smatch-s42',
                      manifest, report, bundle)
assert config['training']['lr'] == 1e-4
model = scope['model_from_config'](config)
assert sum(p.numel() for p in model.parameters()) == 534273
for key, mutation in [('model', {'input_dim': 800}), ('training', {'dropout': .2})]:
    bad = copy.deepcopy(config)
    if key == 'training':
        bad['training']['batch_size'] = 32
    else:
        bad[key].update(mutation)
    try:
        runner.configure_e029(scope, bad, reference, manifest, report, bundle)
    except AssertionError:
        pass
    else:
        raise AssertionError('Configuration drift accepted')
bad_manifest = copy.deepcopy(manifest)
bad_manifest['train'] = list(reversed(bad_manifest['train']))
try:
    runner.configure_e029(scope, config, reference, bad_manifest, report, bundle)
except AssertionError:
    pass
else:
    raise AssertionError('Cohort reordering accepted')
torch = scope['torch']
torch.set_num_threads(2)
from torch_geometric.data import Data
graph = Data(x=torch.cat([torch.randn(3, 768), scope['make_position_encoding'](3, 16)], dim=1),
             edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
             edge_weight=torch.tensor([.4, .4, .6, .6]), y=torch.tensor([1., 0., 1.]))
example = {'id': 'synthetic', 'graph': graph, 'sentences': ['cats eat fish', 'dogs bark loudly', 'cats sleep'],
           'reference': 'cats eat fish cats sleep', 'gold': [0, 2]}
training = ''.join(next(c for c in nb['cells'] if c['id'] == 'training')['source'])
training = training.replace('POSITION_DIM * HIDDEN_DIM * (3 if MODEL_VARIANT == "gatv2" else 2)', 'POSITION_DIM * HIDDEN_DIM * 2')
training = training.replace('    atomic_checkpoint(OUTPUT / "last.pt", checkpoint)\n', '')
with tempfile.TemporaryDirectory() as temporary:
    scope.update(OUTPUT=Path(temporary), DEVICE='cpu', MODEL_VARIANT='layernorm',
                 ARCHITECTURE=config['architecture'], FROZEN_RUN=bundle, config=config,
                 train=[example], validation=[example], pos_weight=torch.tensor(502943 / 93579))
    exec(compile(training, 'E029-synthetic', 'exec'), scope)
    assert len(scope['history']) == 10 and scope['parameter_count'] == 534273
    best = torch.load(Path(temporary) / 'best.pt', weights_only=True, map_location='cpu')
    scope['model_from_config'](best['config']).load_state_dict(best['state_dict'], strict=True)
    assert all(torch.isfinite(t).all() for t in best['state_dict'].values())
    assert not (Path(temporary) / 'last.pt').exists()
print('PASS E029: exact ordered 50k/full dev, E024 protocol, constant1e-4, 534273 parameters, drift rejection, ten-epoch synthetic training and strict finite reload; no test.')
