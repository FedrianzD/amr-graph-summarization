"""E028 changes only standard sinusoidal position width16 ->32 from E024."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('followups', ROOT / 'scripts/liputan6/train_colab_followups.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
bundle = ROOT / 'artifacts/E022/inputs'
reference = ROOT / 'runs/E024/smatch-s42'
cells = {c['id']: ''.join(c['source']) for c in read(bundle / 'train_gcn.source.ipynb')['cells'] if c['cell_type'] == 'code'}
scope = {'__name__': '__position32_test__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
for cell in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
    exec(compile(cells[cell], cell, 'exec'), scope)
torch = scope['torch']
torch.set_num_threads(2)
scope['LEARNING_RATE'] = 1e-4
parent = read(reference / 'config.json')
manifest, report = read(bundle / 'split_manifest.json'), read(bundle / 'bundle_manifest.json')
for mutation in ('cohort', 'lr', 'dropout', 'oracle', 'test'):
    wrong, wrong_scope, wrong_manifest = copy.deepcopy(parent), dict(scope), copy.deepcopy(manifest)
    if mutation == 'cohort': wrong_manifest['train'].reverse()
    elif mutation == 'lr': wrong_scope['LEARNING_RATE'] = 3e-4
    elif mutation == 'dropout': wrong['model']['dropout'] = .1
    elif mutation == 'oracle': wrong['oracle']['max_sentences'] = None
    else: wrong_scope['RUN_TEST_EVALUATION'] = True
    try:
        runner.configure_position32(wrong_scope, wrong, reference, wrong_manifest, report, bundle)
    except AssertionError:
        pass
    else:
        raise AssertionError(f'Accepted protocol drift: {mutation}')
config = copy.deepcopy(parent)
before_rng = torch.get_rng_state().clone()
runner.configure_position32(scope, config, reference, manifest, report, bundle)
assert torch.equal(before_rng, torch.get_rng_state())
comparison = copy.deepcopy(config)
comparison['execution'] = parent['execution']
comparison['position_encoding']['dim'] = 16
comparison['model']['input_dim'] = 784
assert comparison == parent
assert scope['POSITION_DIM'] == 32 and scope['INPUT_DIM'] == 800
assert config['training'] == parent['training'] and scope['RUN_TEST_EVALUATION'] is False
assert scope['position_encoding_config']() == config['position_encoding']
for n in (0, 1, 3, 406):
    pe = scope['make_position_encoding'](n, 32)
    frequency = 10000.0 ** (-torch.arange(0, 32, 2, dtype=torch.float32) / 32)
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    assert pe.shape == (n, 32) and torch.isfinite(pe).all()
    assert torch.allclose(pe[:, 0::2], torch.sin(pos * frequency), atol=1e-5)
    assert torch.allclose(pe[:, 1::2], torch.cos(pos * frequency), atol=1e-5)
raw = torch.randn(3, 768)
x = torch.cat([raw, scope['make_position_encoding'](3, 32)], dim=1)
assert x.shape == (3, 800) and torch.equal(x[:, :768], raw)
from torch_geometric.data import Data
graph = Data(x=x, edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
             edge_weight=torch.tensor([.4, .4, .6, .6]), y=torch.tensor([1., 0., 1.]))
example = {'id': 'synthetic', 'graph': graph, 'sentences': ['cats eat fish', 'dogs bark loudly', 'cats sleep'],
           'reference': 'cats eat fish cats sleep', 'gold': [0, 2]}
training = cells['training'].replace('POSITION_DIM * HIDDEN_DIM * (3 if MODEL_VARIANT == "gatv2" else 2)',
                                     'POSITION_DIM * HIDDEN_DIM * 2')
training = training.replace('    atomic_checkpoint(OUTPUT / "last.pt", checkpoint)\n', '')
with tempfile.TemporaryDirectory() as temporary:
    scope.update(OUTPUT=Path(temporary), DEVICE='cpu', MODEL_VARIANT='layernorm',
                 ARCHITECTURE=config['architecture'], FROZEN_RUN=bundle, config=config,
                 train=[example], validation=[example], pos_weight=torch.tensor(1227233 / 215681))
    exec(compile(training, 'E028-synthetic', 'exec'), scope)
    assert len(scope['history']) == 10 and scope['parameter_count'] == 542465
    best = torch.load(Path(temporary) / 'best.pt', weights_only=True, map_location='cpu')
    scope['model_from_config'](best['config']).load_state_dict(best['state_dict'], strict=True)
    assert all(torch.isfinite(t).all() for t in best['state_dict'].values())
    assert not (Path(temporary) / 'last.pt').exists()
print('PASS E028: E024-only width change, exact cohort/protocol guards, standard position32, input800, 542465 parameters, ten-epoch smoke, finite strict checkpoint reload; no test.')
