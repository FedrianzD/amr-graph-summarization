"""E026: normalized sentence positions, unchanged E024 protocol, training smoke."""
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
scope = {'__name__': '__relative_test__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
for cell in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
    exec(compile(cells[cell], cell, 'exec'), scope)
torch = scope['torch']
torch.set_num_threads(2)
parent = read(reference / 'config.json')
manifest, report = read(bundle / 'split_manifest.json'), read(bundle / 'bundle_manifest.json')
scope['LEARNING_RATE'] = 1e-4
absolute_pe = scope['make_position_encoding']
for n in (0, 1, 2, 5, 9, 100):
    pe = runner.make_relative_position_encoding(n)
    assert pe.shape == (n, 16) and pe.dtype == torch.float32
    assert torch.isfinite(pe).all()
    positions = torch.arange(n, dtype=torch.float32).unsqueeze(1) / max(n - 1, 1)
    frequency = 10000.0 ** (-torch.arange(0, 16, 2, dtype=torch.float32) / 16)
    assert torch.allclose(pe[:, 0::2], torch.sin(positions * frequency), atol=1e-7)
    assert torch.allclose(pe[:, 1::2], torch.cos(positions * frequency), atol=1e-7)
    if n:
        assert torch.equal(pe[0], absolute_pe(1, 16)[0])
    if n > 1:
        assert torch.equal(pe[-1], runner.make_relative_position_encoding(2)[-1])
assert torch.equal(runner.make_relative_position_encoding(5)[2], runner.make_relative_position_encoding(9)[4])
assert not torch.equal(runner.make_relative_position_encoding(5)[2], absolute_pe(5, 16)[2])
for n, dim in ((-1, 16), (True, 16), (2, 3), (2, 0), (2.5, 16)):
    try:
        runner.make_relative_position_encoding(n, dim)
    except ValueError:
        pass
    else:
        raise AssertionError(f'Invalid arguments accepted: {n}, {dim}')

for mutation in ('cohort', 'lr', 'dropout', 'position', 'oracle', 'weight', 'test'):
    wrong, wrong_scope, wrong_manifest = copy.deepcopy(parent), dict(scope), copy.deepcopy(manifest)
    if mutation == 'cohort':
        wrong_manifest['train'].reverse()
    elif mutation == 'lr':
        wrong_scope['LEARNING_RATE'] = 3e-4
    elif mutation == 'dropout':
        wrong['model']['dropout'] = .2
    elif mutation == 'position':
        wrong['position_encoding']['dim'] = 32
    elif mutation == 'oracle':
        wrong['oracle']['max_sentences'] = None
    elif mutation == 'weight':
        wrong['training']['effective_pos_weight'] = 1.
    else:
        wrong_scope['RUN_TEST_EVALUATION'] = True
    try:
        runner.configure_relative_position(wrong_scope, wrong, reference, wrong_manifest, report, bundle)
    except AssertionError:
        pass
    else:
        raise AssertionError(f'Unapproved change accepted: {mutation}')

config = copy.deepcopy(parent)
before = torch.get_rng_state().clone()
runner.configure_relative_position(scope, config, reference, manifest, report, bundle)
assert torch.equal(before, torch.get_rng_state()), 'Reference validation changed initialization RNG'
comparison = copy.deepcopy(config)
comparison['execution'] = parent['execution']
comparison['position_encoding'] = parent['position_encoding']
assert comparison == parent
assert config['training']['lr'] == 1e-4 and config['training']['epochs'] == 10
assert 'lr_schedule' not in config['training'] and config['model']['input_dim'] == 784
parent_best = torch.load(reference / 'best.pt', weights_only=True, map_location='cpu')
scope['model_from_config'](parent).load_state_dict(parent_best['state_dict'], strict=True)

from torch_geometric.data import Data
raw = torch.randn(3, 768)
pe = scope['make_position_encoding'](3, 16)
x = torch.cat([raw, pe], dim=1)
assert torch.equal(x[:, :768], raw) and torch.equal(x[:, 768:], pe)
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
    exec(compile(training, 'E026-synthetic', 'exec'), scope)
    assert len(scope['history']) == 10 and scope['parameter_count'] == 534273
    best = torch.load(Path(temporary) / 'best.pt', weights_only=True, map_location='cpu')
    scope['model_from_config'](best['config']).load_state_dict(best['state_dict'], strict=True)
    assert all(torch.isfinite(t).all() for t in best['state_dict'].values())
    assert best['config']['position_encoding']['method'] == 'relative-sinusoidal'
    assert not (Path(temporary) / 'last.pt').exists()
print('PASS E026: normalized positions, empty/singleton handling, unchanged raw features/input/parameter count, E024-only position change, exact cohort/protocol guards, RNG preserved, actual ten-epoch smoke and finite strict checkpoint reload; no test.')
