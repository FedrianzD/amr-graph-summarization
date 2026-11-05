"""Validate the exact frozen model source used for E019/E020 on Colab."""
import json
from pathlib import Path
import torch
from torch_geometric.data import Data, Batch

root = Path(__file__).resolve().parents[2]
nb = json.loads((root / 'artifacts/E016/inputs/train_gcn.source.ipynb').read_text(encoding='utf-8'))
scope = {'__name__': '__followup_check__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
for cell in nb['cells']:
    if cell['cell_type'] == 'code' and cell['id'] in ('imports', 'configuration', 'model-evaluation'):
        exec(compile(''.join(cell['source']), cell['id'], 'exec'), scope)
torch.manual_seed(731)
edges = torch.tensor([[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0]])
graph = Data(x=torch.randn(3, 784), edge_index=edges,
             edge_weight=torch.tensor([.1, .1, .5, .5, .9, .9]))
singleton = Data(x=torch.randn(1, 784), edge_index=torch.empty((2, 0), dtype=torch.long),
                 edge_weight=torch.empty(0))
for variant, expected in [('layernorm', 534273), ('gatv2', 534785)]:
    model = scope['SentenceScorer'](input_dim=784, variant=variant).eval()
    assert sum(p.numel() for p in model.parameters()) == expected
    # Execute the actual portable training preflight, including its count guard.
    # Stop before optimizer/data loading; this catches the E020 launch regression.
    training = ''.join(next(c for c in nb['cells'] if c['id'] == 'training')['source'])
    runner_source = (root / 'scripts/liputan6/train_colab_followups.py').read_text(encoding='utf-8')
    start = runner_source.index('    training = cells["training"]')
    end = runner_source.index('    (output / "executed_training.py")', start)
    import textwrap
    preflight = {'cells': {'training': training}}
    exec(textwrap.dedent(runner_source[start:end]), preflight)
    training = preflight['training']
    assert 'atomic_checkpoint(OUTPUT / "last.pt"' not in training
    guard = training[training.index('model = model_from_config'):training.index('atomic_json(OUTPUT / "model_parameters.json"')]
    check_scope = dict(scope, config={'architecture': scope['ARCHITECTURES'][variant],
                                    'model': {'input_dim': 784, 'hidden': 256, 'dropout': .3, 'baseline': False}},
                       DEVICE='cpu', MODEL_VARIANT=variant, POSITION_DIM=16, HIDDEN_DIM=256, FROZEN_RUN=True)
    exec(guard, check_scope)
    assert check_scope['parameter_count'] == expected
    torch.testing.assert_close(model(Batch.from_data_list([graph, singleton])),
                               torch.cat([model(graph), model(singleton)]), rtol=1e-5, atol=1e-5)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(graph), torch.tensor([1., 0., 1.]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if variant == 'layernorm':
        normalized = model.norm1(model.conv1(graph.x, edges, edge_weight=graph.edge_weight))
        torch.testing.assert_close(normalized.mean(-1), torch.zeros(3), atol=1e-6, rtol=0)
    else:
        weighted = graph.clone()
        weighted.edge_weight.requires_grad_(True)
        model(weighted).sum().backward()
        assert torch.isfinite(weighted.edge_weight.grad).all()
        assert weighted.edge_weight.grad.abs().sum() > 0
    config = {'architecture': scope['ARCHITECTURES'][variant],
              'model': {'input_dim': 784, 'hidden': 256, 'dropout': .3, 'baseline': False}}
    restored = scope['model_from_config'](config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(graph), model(graph))
    print(f'PASS {variant}: {expected} parameters, batch isolation, singleton, finite gradients, reload')
