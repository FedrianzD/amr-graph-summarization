"""E024/E025: exact cohort/protocol guards, paper equation, actual update LRs."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('followups', ROOT / 'scripts/liputan6/train_colab_followups.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
bundle = ROOT / 'artifacts/E022/inputs'
reference = ROOT / 'runs/E022/s42'
cells = {c['id']: ''.join(c['source']) for c in read(bundle / 'train_gcn.source.ipynb')['cells'] if c['cell_type'] == 'code'}
base_scope = {'__name__': '__lr_test__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
for name in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
    exec(compile(cells[name], name, 'exec'), base_scope)
parent = read(reference / 'config.json')
manifest, report = read(bundle / 'split_manifest.json'), read(bundle / 'bundle_manifest.json')
torch = base_scope['torch']
torch.set_num_threads(2)
checkpoint = torch.load(reference / 'best.pt', weights_only=True, map_location='cpu')
base_scope['model_from_config'](checkpoint['config']).load_state_dict(checkpoint['state_dict'], strict=True)
assert all(torch.isfinite(t).all() for t in checkpoint['state_dict'].values())
assert checkpoint['epoch'] == read(reference / 'training_summary.json')['best_epoch']

for step, expected in ((1, 2.5e-8), (1000, 2.5e-5), (4000, 1e-4), (8000, 1e-4 / math.sqrt(2))):
    assert math.isclose(runner.paper_learning_rate(step), expected, rel_tol=1e-14)
assert runner.paper_learning_rate(3999) < runner.paper_learning_rate(4000)
assert runner.paper_learning_rate(4001) < runner.paper_learning_rate(4000)
assert math.ceil(116663 / 16) * 10 == 72920
for step in (0, -1, 1.5, True):
    try:
        runner.paper_learning_rate(step)
    except ValueError:
        pass
    else:
        raise AssertionError(f'Accepted invalid step {step}')

from torch_geometric.data import Data
graph = Data(x=torch.randn(3, 784), edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
             edge_weight=torch.tensor([.4, .4, .6, .6]), y=torch.tensor([1., 0., 1.]))
example = {'id': 'synthetic', 'graph': graph, 'sentences': ['cats eat fish', 'dogs bark loudly', 'cats sleep'],
           'reference': 'cats eat fish cats sleep', 'gold': [0, 2]}
for experiment in ('E024', 'E025'):
    scope, config = dict(base_scope), copy.deepcopy(parent)
    runner.configure_learning_rate(scope, config, reference, manifest, report, bundle, experiment)
    comparison = copy.deepcopy(config)
    comparison['execution'] = parent['execution']
    comparison['training']['lr'] = parent['training']['lr']
    comparison['training'].pop('lr_schedule', None)
    assert comparison == parent
    assert config['training']['epochs'] == scope['EPOCHS'] == 10
    assert scope['LEARNING_RATE'] == 1e-4 and scope['RUN_TEST_EVALUATION'] is False
    for mutation in ('cohort', 'optimizer', 'trigrams', 'epochs', 'labels'):
        wrong, wrong_scope, wrong_manifest = copy.deepcopy(parent), dict(base_scope), copy.deepcopy(manifest)
        if mutation == 'cohort':
            wrong_manifest['train'].reverse()
        elif mutation == 'optimizer':
            wrong['training']['weight_decay'] = .0001
        elif mutation == 'trigrams':
            wrong_scope['TRIGRAM_BLOCKING'] = False
        elif mutation == 'epochs':
            wrong_scope['EPOCHS'] = 20
        else:
            wrong['oracle']['max_sentences'] = 3
        try:
            runner.configure_learning_rate(wrong_scope, wrong, reference, wrong_manifest, report, bundle, experiment)
        except AssertionError:
            pass
        else:
            raise AssertionError(f'Accepted drift: {mutation}')
    training = cells['training'].replace('POSITION_DIM * HIDDEN_DIM * (3 if MODEL_VARIANT == "gatv2" else 2)',
                                         'POSITION_DIM * HIDDEN_DIM * 2')
    training = training.replace('    atomic_checkpoint(OUTPUT / "last.pt", checkpoint)\n', '')
    if experiment == 'E025':
        training = runner.with_paper_schedule(training)
        # Small synthetic warmup spans epochs; production remains exactly 4000.
        config['training']['lr_schedule']['warmup_steps'] = 3
    seen = []
    original_step = torch.optim.Adam.step
    def recorded_step(optimizer, *args, **kwargs):
        seen.append(optimizer.param_groups[0]['lr'])
        return original_step(optimizer, *args, **kwargs)
    with tempfile.TemporaryDirectory() as temporary:
        scope.update(OUTPUT=Path(temporary), DEVICE='cpu', MODEL_VARIANT='layernorm',
                     ARCHITECTURE=config['architecture'], FROZEN_RUN=bundle, config=config,
                     EPOCHS=3, BATCH_SIZE=1, train=[example, example], validation=[example],
                     pos_weight=torch.tensor(5.690037601828626))
        torch.optim.Adam.step = recorded_step
        try:
            exec(compile(training, f'{experiment}-synthetic', 'exec'), scope)
        finally:
            torch.optim.Adam.step = original_step
        assert len(scope['history']) == 3 and len(seen) == 6
        expected = ([1e-4] * 6 if experiment == 'E024' else
                    [runner.paper_learning_rate(s, 1e-4, 3) for s in range(1, 7)])
        assert seen == expected, (seen, expected)
        if experiment == 'E025':
            assert [h['optimizer_steps'] for h in scope['history']] == [2, 4, 6]
            assert read(Path(temporary) / 'learning_rate_trace.json')[-1]['step'] == 6
        best = torch.load(Path(temporary) / 'best.pt', weights_only=True, map_location='cpu')
        scope['model_from_config'](best['config']).load_state_dict(best['state_dict'], strict=True)
        assert all(torch.isfinite(t).all() for t in best['state_dict'].values())
        assert not (Path(temporary) / 'last.pt').exists()
print('PASS E024/E025: exact E022 protocol/cohort, drift rejection, Eq6 boundary values, actual optimizer LRs, continuous epoch steps, finite strict checkpoint reload; test disabled.')
