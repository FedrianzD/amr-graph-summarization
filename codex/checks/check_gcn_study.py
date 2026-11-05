"""Loss mathematics, graph interventions, model isolation, complete smoke runs and queue rules."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/liputan6'))
import torch
from torch_geometric.data import Batch, Data
import gcn_study_variants as variants
import run_gcn_study as queue
import train_colab_followups as runner

torch.set_num_threads(2)
scope = queue.model_scope()
parent = queue.read(queue.REFERENCE / 'config.json')
manifest = queue.read(queue.BUNDLE / 'split_manifest.json')
report = queue.read(queue.BUNDLE / 'bundle_manifest.json')
scope.update(LEARNING_RATE=1e-4, study_digest=runner.digest)
runner.validate_e024_reference(scope, copy.deepcopy(parent), queue.REFERENCE, manifest, report, queue.BUNDLE)
z = torch.tensor([.3, -.2, .8, -1.], requires_grad=True)
y = torch.tensor([1., 0., 1., 0.])
ptr = torch.tensor([0, 1, 4])
weight = torch.tensor(2.)
softplus = lambda value: math.log1p(math.exp(value))
node_losses = [2 * softplus(-.3), softplus(-.2), 2 * softplus(-.8), softplus(-1.)]
manual_bce = sum(node_losses) / 4
manual_doc = (node_losses[0] + sum(node_losses[1:]) / 3) / 2
manual_pair = (softplus(-.2 - .8) + softplus(-1. - .8)) / 2
manual_list = (0. + math.log(math.exp(-.2) + math.exp(.8) + math.exp(-1.)) - .8) / 2
for experiment, objective, aux in [('E030', manual_doc, 0.), ('E031', manual_bce + .2 * manual_pair, manual_pair), ('E032', manual_bce + .2 * manual_list, manual_list)]:
    total, bce, auxiliary = variants.loss_components(z, y, ptr, weight, variants.settings(experiment)['loss'])
    assert abs(total.item() - objective) < 1e-6
    assert abs(bce.item() - manual_bce) < 1e-6
    assert abs(auxiliary.item() - aux) < 1e-6
    total.backward(retain_graph=True)
    assert torch.isfinite(z.grad).all()
for experiment in ('E031', 'E032'):
    for targets in (torch.zeros(4), torch.ones(4)):
        total, _, auxiliary = variants.loss_components(z, targets, ptr, weight, variants.settings(experiment)['loss'])
        assert torch.isfinite(total)
        if not targets.any() or experiment == 'E031':
            assert auxiliary.item() == 0
        total.backward(retain_graph=True)

# Deterministic tie-breaking and symmetric union, using an independent Python reference.
a = torch.ones(7, 7)
a.fill_diagonal_(0)
expected = torch.zeros_like(a)
for i in range(7):
    selected = sorted((j for j in range(7) if j != i and a[i, j] > 0), key=lambda j: (-float(a[i, j]), j))[:3]
    for j in selected:
        expected[i, j] = expected[j, i] = a[i, j]
assert torch.equal(variants.top3_union(a), expected)
assert variants.top3_union(torch.zeros(1, 1)).count_nonzero() == 0
assert torch.equal(a, torch.ones(7, 7) - torch.eye(7))
asymmetric = a.clone()
asymmetric[0, 1] = .1
try:
    variants.top3_union(asymmetric)
except ValueError:
    pass
else:
    raise AssertionError('Asymmetric input accepted')

def graph(n):
    adjacency = torch.ones(n, n) - torch.eye(n)
    edges = adjacency.nonzero().T.contiguous()
    target = torch.zeros(n)
    target[0] = 1
    return Data(x=torch.cat([torch.randn(n, 768), scope['make_position_encoding'](n, 16)], -1),
                edge_index=edges, edge_weight=adjacency[edges[0], edges[1]], y=target)

g1, g2 = graph(3), graph(1)
batch = Batch.from_data_list([g1, graph(4)])
before_edges = batch.edge_index.clone()
first = variants.drop_edges(batch, .2, torch.Generator().manual_seed(91))
second = variants.drop_edges(batch, .2, torch.Generator().manual_seed(91))
assert torch.equal(first.edge_index, second.edge_index) and torch.equal(batch.edge_index, before_edges)
assert torch.equal(first.edge_weight, torch.ones_like(first.edge_weight))
support = {(int(i), int(j)) for i, j in first.edge_index.T}
assert all((j, i) in support for i, j in support)
assert all(batch.batch[i] == batch.batch[j] for i, j in support)
assert variants.drop_edges(batch, 1., torch.Generator()).edge_index.numel() == 0

cells = {c['id']: ''.join(c['source']) for c in queue.read(queue.BUNDLE / 'train_gcn.source.ipynb')['cells'] if c['cell_type'] == 'code'}
training = variants.transform_training(cells['training'].replace('    atomic_checkpoint(OUTPUT / "last.pt", checkpoint)\n', ''))
example = lambda ident, g: {'id': ident, 'graph': g, 'sentences': ['cats eat fish'] + ['dogs bark loudly'] * (g.num_nodes - 1), 'reference': 'cats eat fish', 'gold': [0]}
examples = {'train': [example('one', g1), example('two', g2)], 'dev': [example('one', g1), example('two', g2)]}
for experiment in variants.CANDIDATES + ('E039',):
    config = copy.deepcopy(parent)
    config['execution'].update(experiment=experiment, parent='E024', test_evaluated=False)
    scope['SentenceScorer'] = queue.model_scope()['SentenceScorer']
    scope['study_digest'] = runner.digest
    variants.configure(scope, config, queue.REFERENCE, manifest, experiment, copy.deepcopy(examples))
    queue.validate_config(config, experiment)
    model = scope['model_from_config'](config).eval()
    assert sum(p.numel() for p in model.parameters()) == variants.parameter_count(config)
    with torch.no_grad():
        combined = model(Batch.from_data_list([g1, g2]))
        assert torch.allclose(combined, torch.cat([model(g1), model(g2)]), atol=1e-6)
        if experiment == 'E034':
            assert torch.equal(model(g1), model(g1))
    model.train()
    model(Batch.from_data_list([g1, g2])).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if experiment == 'E039':
        torch.manual_seed(123)
        original = scope['SentenceScorer'](**parent['model'], variant='layernorm').eval()
        torch.manual_seed(123)
        replicated = scope['model_from_config'](config).eval()
        assert all(torch.equal(original.state_dict()[k], replicated.state_dict()[k]) for k in original.state_dict())
        assert torch.allclose(original(g1), replicated(g1), atol=1e-6)
    with tempfile.TemporaryDirectory() as temporary:
        scope.update(OUTPUT=Path(temporary), DEVICE='cpu', MODEL_VARIANT='layernorm', config=config,
                     train=examples['train'], validation=examples['dev'], BATCH_SIZE=2,
                     pos_weight=torch.tensor(1227233 / 215681), FROZEN_RUN=queue.BUNDLE)
        exec(compile(training, experiment + '-synthetic', 'exec'), scope)
        assert len(scope['history']) == 10
        checkpoint = torch.load(Path(temporary) / 'best.pt', map_location='cpu', weights_only=True)
        scope['model_from_config'](config).load_state_dict(checkpoint['state_dict'], strict=True)
        assert not (Path(temporary) / 'last.pt').exists()
        assert all(torch.isfinite(t).all() for t in checkpoint['state_dict'].values())
        assert 'train_bce_loss' in scope['history'][-1] and 'bce_loss' in scope['history'][-1]

results = {key: {'experiment': key, 'parameters': 1, 'dev_metrics': {'rouge1_f1': .34}} for key in variants.CANDIDATES}
assert queue.choose_challenger(results) == 'E030'
results['E038']['dev_metrics']['rouge1_f1'] = .35
assert queue.choose_challenger(results) == 'E038'
results['E037']['dev_metrics']['rouge1_f1'] = .35
results['E037']['parameters'] = 2
assert queue.choose_challenger(results) == 'E038'
try:
    queue.choose_challenger({})
except ValueError:
    pass
else:
    raise AssertionError('Premature challenger selection')
for key in variants.CANDIDATES:
    original, repeat = variants.settings(key), variants.settings('E040', key)
    repeat['seed'] = repeat['graph']['generator_seed'] = 42
    assert original == repeat
print('PASS E030-E040: independent loss formulas, invalid/empty ranking cases, symmetric graphs/dropout, batch isolation, baseline equivalence, ten-epoch smoke/reload for ten models, frozen challenger rules.')
