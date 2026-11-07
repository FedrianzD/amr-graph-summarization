"""E030-E040 interventions; reusable checkpoint factory and training hooks."""
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402
project_layout.add_script_dirs()
from project_layout import run_file  # noqa: E402

IDS = tuple(f'E{i:03d}' for i in range(30, 41))
CANDIDATES = IDS[:9]
E041_E055_VARIANTS = {
    'E041': {'lr': 5e-5}, 'E042': {'lr': 7.5e-5},
    'E043': {'lr': 1.5e-4}, 'E044': {'lr': 2e-4},
    'E045': {'dropout': .2}, 'E046': {'dropout': .4},
    'E047': {'weight_decay': 1e-5}, 'E048': {'weight_decay': 1e-4},
    'E049': {'weight_decay': 5e-4},
    'E050': {'listwise_weight': .05}, 'E051': {'listwise_weight': .1},
    'E052': {'listwise_weight': .5},
    'E053': {'neighbors': 5}, 'E054': {'neighbors': 8},
    'E055': {'hidden': 384},
}


def settings(experiment, challenger=None):
    if experiment in E041_E055_VARIANTS:
        policy = settings('E024')
        change = E041_E055_VARIANTS[experiment]
        policy.update(candidate=experiment, lr=change.get('lr', 1e-4))
        for key in ('dropout', 'weight_decay', 'hidden'):
            if key in change:
                policy[key] = change[key]
        if 'listwise_weight' in change:
            policy['loss'] = {'method': 'bce-listwise', 'auxiliary_weight': change['listwise_weight']}
        if 'neighbors' in change:
            policy['graph'].update(method='topk-union', neighbors=change['neighbors'])
        return policy
    candidate = experiment
    if experiment == 'E039':
        candidate = 'E024'
    if experiment == 'E040':
        if challenger not in CANDIDATES:
            raise ValueError('E040 requires a frozen E030-E038 challenger')
        candidate = challenger
    return {'candidate': candidate, 'seed': 123 if experiment in ('E039', 'E040') else 42,
            'loss': {'method': {'E030': 'document-bce', 'E031': 'bce-pairwise',
                                'E032': 'bce-listwise'}.get(candidate, 'node-bce'),
                     'auxiliary_weight': .2 if candidate in ('E031', 'E032') else 0.},
            'graph': {'method': 'top3-union' if candidate == 'E033' else 'dropedge' if candidate == 'E034' else 'stored-smatch',
                      'drop_probability': .2 if candidate == 'E034' else 0.,
                      'generator_seed': 123 if experiment in ('E039', 'E040') else 42},
            'scoring_inputs': 'h1-h2-projection' if candidate == 'E035' else 'h1-h2',
            'hidden': 512 if candidate == 'E036' else 256,
            'dropout': .1 if candidate == 'E037' else .3,
            'weight_decay': .001 if candidate == 'E038' else 0.}


def loss_components(logits, labels, ptr, pos_weight, policy):
    per_node = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight, reduction='none')
    bce = per_node.mean()
    method = policy['method']
    auxiliary = logits.sum() * 0.
    base = bce
    if method != 'node-bce':
        terms = []
        offsets = ptr.detach().cpu().tolist()
        for start, end in zip(offsets, offsets[1:]):
            z, y = logits[start:end], labels[start:end]
            if method == 'document-bce':
                terms.append(per_node[start:end].mean())
            elif method == 'bce-pairwise':
                positive, negative = z[y > .5], z[y <= .5]
                if positive.numel() and negative.numel():
                    terms.append(F.softplus(negative[:, None] - positive[None, :]).mean())
            elif method == 'bce-listwise':
                positive = y > .5
                if positive.any():
                    terms.append(-F.log_softmax(z, dim=0)[positive].mean())
            else:
                raise ValueError(f'Unknown loss: {method}')
        average = torch.stack(terms).mean() if terms else auxiliary
        if method == 'document-bce':
            base = average
        else:
            auxiliary = average
    return base + policy['auxiliary_weight'] * auxiliary, bce, auxiliary


def top3_union(adjacency, k=3):
    if not isinstance(k, int) or k < 1:
        raise ValueError('Neighbor count must be a positive integer')
    if not torch.allclose(adjacency, adjacency.T, atol=1e-6, rtol=0):
        raise ValueError('top3 requires symmetric SMATCH')
    n = adjacency.shape[0]
    eligible = adjacency > 0
    eligible.fill_diagonal_(False)
    scores = adjacency.masked_fill(~eligible, -float('inf'))
    neighbors = torch.argsort(scores, descending=True, stable=True, dim=1)[:, :min(k, max(n - 1, 0))]
    support = torch.zeros_like(eligible)
    support.scatter_(1, neighbors, True)
    support &= eligible
    support |= support.T.clone()
    return adjacency * support


def drop_edges(data, probability, generator):
    edges = data.edge_index
    off = edges[0] != edges[1]
    keys = torch.minimum(edges[0, off], edges[1, off]) * data.num_nodes + torch.maximum(edges[0, off], edges[1, off])
    unique, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    retained = (torch.rand(unique.numel(), generator=generator) >= probability).to(edges.device)
    keep = ~off
    keep[off] = retained[inverse]
    result = copy.copy(data)
    result.edge_index = edges[:, keep]
    result.edge_weight = data.edge_weight[keep]
    return result


def parameter_count(config):
    h, inputs = config['model']['hidden'], config['model']['input_dim']
    extra = .5 * h * h if config['study']['scoring_inputs'] == 'h1-h2-projection' else 0
    return int(2 * inputs * h + 2 * h * h + 7 * h + 1 + extra)


def install_model(scope):
    base = scope['SentenceScorer']

    class StudyScorer(base):
        def __init__(self, config):
            super().__init__(**config['model'], variant='layernorm')
            self.policy = config['study']
            self.edge_generator = torch.Generator().manual_seed(self.policy['graph']['generator_seed'])
            h = config['model']['hidden']
            if self.policy['scoring_inputs'] == 'h1-h2-projection':
                self.head = nn.Sequential(nn.Linear(3 * h, h // 2), nn.ReLU(), nn.Linear(h // 2, 1))

        def forward(self, data):
            if self.training and self.policy['graph']['method'] == 'dropedge':
                data = drop_edges(data, self.policy['graph']['drop_probability'], self.edge_generator)
            x, edges, weights = data.x, data.edge_index, data.edge_weight
            projection = self.skip(x)
            h1 = F.dropout(F.relu(self.norm1(self.conv1(x, edges, edge_weight=weights))), p=self.dropout, training=self.training)
            h2 = F.dropout(self.norm2(self.conv2(h1, edges, edge_weight=weights) + projection), p=self.dropout, training=self.training)
            values = [h1, h2]
            if self.policy['scoring_inputs'] == 'h1-h2-projection':
                values.append(projection)
            return self.head(torch.cat(values, dim=-1)).squeeze(-1)

    scope['model_from_config'] = lambda config: StudyScorer(config)
    scope['study_loss'] = loss_components
    scope['study_parameter_count'] = parameter_count


def configure(scope, config, reference, manifest, experiment, examples, challenger_record=None):
    # The caller validates E024 protocol/cohort before any intervention.
    challenger = None
    if experiment == 'E040':
        record = json.loads(Path(challenger_record).read_text())
        challenger = record['challenger']
        assert record['frozen_before_replication'] is True
    policy = settings(experiment, challenger)
    config['study'] = policy
    config['model']['hidden'] = scope['HIDDEN_DIM'] = policy['hidden']
    config['model']['dropout'] = scope['DROPOUT'] = policy['dropout']
    config['training']['weight_decay'] = scope['WEIGHT_DECAY'] = policy['weight_decay']
    config['training']['seed'] = scope['SEED'] = policy['seed']
    if 'lr' in policy:
        config['training']['lr'] = scope['LEARNING_RATE'] = policy['lr']
    config['architecture'] = scope['ARCHITECTURE'] = 'residual-gcn-concat-layernorm-study-v1'
    config['document_context']['head_input_dim'] = policy['hidden'] * (3 if policy['scoring_inputs'] == 'h1-h2-projection' else 2)
    if policy['graph']['method'] in ('top3-union', 'topk-union'):
        for split in ('train', 'dev'):
            for example in examples[split]:
                graph = example['graph']
                a = torch.zeros(graph.num_nodes, graph.num_nodes)
                a[graph.edge_index[0], graph.edge_index[1]] = graph.edge_weight
                a = top3_union(a, policy['graph'].get('neighbors', 3))
                graph.edge_index = a.nonzero().T.contiguous()
                graph.edge_weight = a[graph.edge_index[0], graph.edge_index[1]]
    config['execution'].update(reference_config_sha256=scope['study_digest'](run_file(reference, 'config.json')),
        initialization='from scratch; no parent weights', intervention=policy,
        comparison='E024', challenger_record_sha256=scope['study_digest'](Path(challenger_record)) if challenger_record else None)
    scope['random'].seed(scope['SEED'])
    scope['np'].random.seed(scope['SEED'])
    torch.manual_seed(scope['SEED'])
    torch.cuda.manual_seed_all(scope['SEED'])
    install_model(scope)


def transform_training(source):
    start = source.index('expected_counts = ')
    end = source.index('atomic_json(OUTPUT / "model_parameters.json"', start)
    source = source[:start] + ('if parameter_count != study_parameter_count(config):\n'
        '    raise ValueError("Study parameter count mismatch")\n') + source[end:]
    replacements = {
        '    total_loss = total_nodes = 0': '    total_loss = total_nodes = 0\n    bce_sum = aux_sum = objective_sum = 0.\n    batches_seen = 0',
        '        loss = F.binary_cross_entropy_with_logits(logits, batch.y, pos_weight=pos_weight)':
            '        loss, bce_loss, auxiliary_loss = study_loss(logits, batch.y, batch.ptr, pos_weight, config["study"]["loss"])\n'
            '        bce_sum += bce_loss.item() * batch.num_nodes\n'
            '        aux_sum += auxiliary_loss.item()\n'
            '        objective_sum += loss.item()\n'
            '        batches_seen += 1',
        '    history.append({"epoch": epoch, "train_loss": total_loss / total_nodes, **metrics})':
            '    metrics["bce_loss"] = metrics["loss"]\n'
            '    history.append({"epoch": epoch, "train_loss": objective_sum / batches_seen,\n'
            '                    "train_bce_loss": bce_sum / total_nodes,\n'
            '                    "train_auxiliary_loss": aux_sum / batches_seen, **metrics})',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f'Frozen training hook changed: {old}')
        source = source.replace(old, new)
    return source


def preflight(scope, config, examples):
    """Exercise largest document and a full batch without consuming training RNG."""
    from torch_geometric.data import Batch
    train = examples['train']
    largest = max(train, key=lambda e: e['graph'].num_nodes)
    representative = train[:config['training']['batch_size']]
    worst = [largest] + [e for e in representative if e is not largest][:15]
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        model = scope['model_from_config'](config).to(scope['DEVICE'])
        optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['lr'])
        for items in ([largest], representative, worst):
            batch = Batch.from_data_list([e['graph'] for e in items]).to(scope['DEVICE'])
            optimizer.zero_grad(set_to_none=True)
            total, _, _ = loss_components(model(batch), batch.y, batch.ptr,
                torch.tensor(config['training']['effective_pos_weight'], device=scope['DEVICE']), config['study']['loss'])
            if not torch.isfinite(total):
                raise ValueError('Nonfinite preflight loss')
            total.backward()
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise ValueError('Nonfinite preflight gradient')
            optimizer.step()
        del model, optimizer, batch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
