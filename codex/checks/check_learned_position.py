"""E027: trainable sinusoidal-initialized position lookup with safe PyG batching."""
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
scope = {'__name__': '__learned_position_test__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
for cell in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
    exec(compile(cells[cell], cell, 'exec'), scope)
torch = scope['torch']
torch.set_num_threads(2)
scope['LEARNING_RATE'] = 1e-4
parent = read(reference / 'config.json')
manifest, report = read(bundle / 'split_manifest.json'), read(bundle / 'bundle_manifest.json')
from torch_geometric.data import Data, Batch

def graph(n):
    raw = torch.randn(n, 768)
    pe = scope['make_position_encoding'](n, 16)
    return Data(x=torch.cat([raw, pe], dim=1), edge_index=torch.empty((2, 0), dtype=torch.long),
                edge_weight=torch.empty(0), y=torch.tensor([float(i < 2) for i in range(n)]),
                sentence_position=torch.arange(n, dtype=torch.long))

short, longest_train, longer_dev = graph(2), graph(5), graph(9)
train = [{'graph': short}, {'graph': longest_train}]
config = copy.deepcopy(parent)
old_factory = scope['model_from_config']
rng = torch.get_rng_state().clone()
runner.configure_learned_position(scope, config, reference, manifest, report, bundle, train)
assert torch.equal(rng, torch.get_rng_state()), 'Configuration changed initialization RNG'
assert config['position_encoding']['num_embeddings'] == 5  # not nine from dev
assert config['position_encoding']['additional_parameters'] == 80
comparison = copy.deepcopy(config)
comparison['execution'] = parent['execution']
comparison['position_encoding'] = parent['position_encoding']
comparison['architecture'] = parent['architecture']
assert comparison == parent
assert config['training'] == parent['training'] and config['model'] == parent['model']
assert config['training']['lr'] == 1e-4 and scope['RUN_TEST_EVALUATION'] is False
for mutation in ('cohort', 'lr', 'dropout', 'labels', 'test'):
    wrong, wrong_scope, wrong_manifest = copy.deepcopy(parent), dict(scope), copy.deepcopy(manifest)
    if mutation == 'cohort':
        wrong_manifest['train'].reverse()
    elif mutation == 'lr':
        wrong_scope['LEARNING_RATE'] = 3e-4
    elif mutation == 'dropout':
        wrong['model']['dropout'] = .1
    elif mutation == 'labels':
        wrong['oracle']['max_sentences'] = None
    else:
        wrong_scope['RUN_TEST_EVALUATION'] = True
    try:
        runner.configure_learned_position(wrong_scope, wrong, reference, wrong_manifest, report, bundle, train)
    except AssertionError:
        pass
    else:
        raise AssertionError(f'Accepted protocol drift: {mutation}')

torch.manual_seed(42)
base = old_factory(parent).eval()
base_rng = torch.get_rng_state().clone()
torch.manual_seed(42)
model = scope['model_from_config'](config).eval()
assert torch.equal(base_rng, torch.get_rng_state()), 'Table initialization consumed RNG'
for key, value in base.state_dict().items():
    assert torch.equal(value, model.state_dict()[key])
assert torch.equal(model.position_embedding.weight, scope['make_position_encoding'](5, 16))
assert model.position_embedding.weight.requires_grad
assert sum(p.numel() for p in model.parameters()) == 534273 + 80
assert torch.allclose(base(longest_train), model(longest_train), atol=1e-7)

batch = Batch.from_data_list([short, longest_train])
assert batch.sentence_position.tolist() == [0, 1, 0, 1, 2, 3, 4]
before_x = batch.x.clone()
with torch.no_grad():
    combined = model(batch)
    separate = torch.cat([model(short), model(longest_train)])
    assert torch.allclose(combined, separate, atol=1e-6)
    assert model(graph(1)).shape == (1,)
    assert model(longer_dev).shape == (9,)  # no truncation or out-of-range lookup
assert torch.equal(batch.x, before_x), 'Forward mutated cached features'
seen = []
hook = model.position_embedding.register_forward_pre_hook(lambda module, args: seen.append(args[0].clone()))
model(longer_dev)
hook.remove()
assert seen[0].tolist() == [0, 1, 2, 3, 4, 4, 4, 4, 4]
for bad in ('missing', 'negative', 'dtype'):
    invalid = short.clone()
    if bad == 'missing':
        del invalid.sentence_position
    elif bad == 'negative':
        invalid.sentence_position[0] = -1
    else:
        invalid.sentence_position = invalid.sentence_position.float()
    try:
        model(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError(f'Accepted invalid positions: {bad}')
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
initial_table = model.position_embedding.weight.detach().clone()
loss = torch.nn.functional.binary_cross_entropy_with_logits(model(short), short.y)
loss.backward()
grad = model.position_embedding.weight.grad
assert torch.isfinite(grad).all() and grad[:2].abs().sum() > 0
assert grad[2:].count_nonzero() == 0
optimizer.step()
assert not torch.equal(initial_table, model.position_embedding.weight)

sentences = ['cats eat fish', 'dogs bark loudly', 'cats sleep', 'birds fly', 'fish swim']
example = {'id': 'synthetic', 'graph': longest_train, 'sentences': sentences,
           'reference': 'cats eat fish dogs bark loudly', 'gold': [0, 1]}
training = cells['training'].replace('POSITION_DIM * HIDDEN_DIM * (3 if MODEL_VARIANT == "gatv2" else 2)',
                                     'POSITION_DIM * HIDDEN_DIM * 2')
training = training.replace('    atomic_checkpoint(OUTPUT / "last.pt", checkpoint)\n', '')
training = runner.with_learned_position_parameter_count(training)
with tempfile.TemporaryDirectory() as temporary:
    scope.update(OUTPUT=Path(temporary), DEVICE='cpu', MODEL_VARIANT='layernorm',
                 FROZEN_RUN=bundle, config=config, train=[example], validation=[example],
                 pos_weight=torch.tensor(1227233 / 215681))
    exec(compile(training, 'E027-synthetic', 'exec'), scope)
    assert len(scope['history']) == 10 and scope['parameter_count'] == 534353
    best = torch.load(Path(temporary) / 'best.pt', weights_only=True, map_location='cpu')
    restored = scope['model_from_config'](best['config'])
    restored.load_state_dict(best['state_dict'], strict=True)
    assert all(torch.isfinite(t).all() for t in restored.state_dict().values())
    assert not (Path(temporary) / 'last.pt').exists()
print('PASS E027: train-only table size, unchanged E024 protocol, identical initial GCN RNG/weights/logits, trainable table gradient/update, safe PyG positions, overflow without truncation, ten-epoch smoke, strict finite checkpoint reload; test disabled.')
