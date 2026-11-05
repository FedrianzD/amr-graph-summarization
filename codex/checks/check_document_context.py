"""Check document isolation and gradient flow for the position16 context scorer."""
import json
from pathlib import Path
import torch
from torch_geometric.data import Data, Batch

root = Path(__file__).resolve().parents[2]
nb = json.loads((root / 'notebooks/liputan6/local/train_gcn.ipynb').read_text(encoding='utf-8'))
cells = {c['id']: ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}
scope = {'__name__': '__context_test__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
for name in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
    exec(compile(cells[name], name, 'exec'), scope)
torch.manual_seed(42)
model = scope['SentenceScorer'](input_dim=784, dropout=0.0, variant='context')
assert sum(p.numel() for p in model.parameters()) == 598785
edges = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
a = Data(x=torch.randn(2, 784), edge_index=edges, edge_weight=torch.ones(2))
b = Data(x=torch.randn(3, 784), edge_index=edges, edge_weight=torch.ones(2))
model.eval()
single = model(a)
combined = model(Batch.from_data_list([a, b]))
torch.testing.assert_close(single, combined[:2], rtol=1e-5, atol=1e-6)
b.x *= 100
changed = model(Batch.from_data_list([a, b]))
torch.testing.assert_close(single, changed[:2], rtol=1e-5, atol=1e-6)
model.train()
loss = torch.nn.functional.binary_cross_entropy_with_logits(model(a), torch.tensor([1., 0.]))
loss.backward()
assert torch.isfinite(loss)
assert model.head[0].weight.grad[:, 512:].abs().sum() > 0
assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
print('PASS: 598785 parameters; document context is isolated per graph in a batch; context head receives finite gradients')
