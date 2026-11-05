"""Fixed full-cohort M1 label/position study; all results stay in one run folder.

conda run --no-capture-output --name generate_amr python codex/experiments/full_cohort_lead_bias.py
Existing completed stages are reusable only after checksum/protocol verification.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import gzip
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
from rouge_score import rouge_scorer
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/liputan6'))
import train_colab_followups as backend
from lock_training_dataset import load_locked_train_ids

BUNDLE = ROOT / 'artifacts/E022/inputs'
REFERENCE = ROOT / 'runs/E024/smatch-s42'
SOURCE = ROOT / 'data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical'
OUTPUT = ROOT / 'runs/full-cohort-lead-bias'
VARIANTS = {'E056-dataset-labels': ['E056', 'early', 'provided'],
            'E057-late-position': ['E057', 'late', 'oracle'],
            'E058-no-position': ['E058', 'none', 'oracle']}
SCORER = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
METRICS = [f'{r}_{part}' for r in ('rouge1', 'rouge2', 'rougeL') for part in ('precision', 'recall', 'f1')]
for label in ('oracle', 'provided'):
    METRICS += [f'{label}_{part}' for part in ('precision', 'recall', 'f1', 'exact_set')]
METRICS += ['sentence_count', 'lead12_frequency', 'lead12_correct_oracle', 'lead12_correct_provided']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_finite(values, message):
    require(bool(torch.isfinite(values).all()), f'Nonfinite {message}')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    return backend.digest(Path(path))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def csv_write(path, rows):
    rows = list(rows)
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_labels(values, count):
    require(isinstance(values, list) and all(type(i) is int and 0 <= i < count for i in values), 'Invalid provided labels')
    require(len(values) == len(set(values)), 'Duplicate provided labels')
    return sorted(values)


def select(logits, sentences):
    require(len(logits) == len(sentences) > 0 and all(math.isfinite(v) for v in logits), 'Invalid sentence logits')
    ranked = sorted(range(len(sentences)), key=lambda i: (-logits[i], i))
    chosen, used = [], set()
    for index in ranked:
        tokens = sentences[index].lower().split()
        trigrams = set(zip(tokens, tokens[1:], tokens[2:]))
        if used.intersection(trigrams):
            continue
        chosen.append(index)
        used.update(trigrams)
        if len(chosen) == 2:
            break
    return sorted(chosen)


class Scorer(nn.Module):
    def __init__(self, mode):
        super().__init__()
        require(mode in ('early', 'late', 'none'), 'Unknown position mode')
        self.mode = mode
        width = 784 if mode == 'early' else 768
        # Preserve E024 module creation order and names, including initialization.
        self.conv1 = GCNConv(width, 256, cached=False, add_self_loops=True, normalize=True)
        self.conv2 = GCNConv(256, 256, cached=False, add_self_loops=True, normalize=True)
        self.skip = nn.Linear(width, 256, bias=False)
        self.head = nn.Sequential(nn.Linear(528 if mode == 'late' else 512, 128), nn.ReLU(), nn.Linear(128, 1))
        self.norm1 = nn.LayerNorm(256, eps=1e-5)
        self.norm2 = nn.LayerNorm(256, eps=1e-5)

    def forward(self, data):
        require(data.x.ndim == 2 and data.x.shape[1] == 784, 'Expected content768 + position16')
        x = data.x if self.mode == 'early' else data.x[:, :768]
        h1 = F.relu(self.norm1(self.conv1(x, data.edge_index, edge_weight=data.edge_weight)))
        h1 = F.dropout(h1, p=.3, training=self.training)
        h2 = self.norm2(self.conv2(h1, data.edge_index, edge_weight=data.edge_weight) + self.skip(x))
        h2 = F.dropout(h2, p=.3, training=self.training)
        z = torch.cat([h1, h2], dim=-1)
        if self.mode == 'late':
            z = torch.cat([z, data.x[:, 768:]], dim=-1)
        return self.head(z).squeeze(-1)


def frozen_scope():
    scope = {'__name__': '__full_cohort_study__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
    notebook = read(BUNDLE / 'train_gcn.source.ipynb')
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code' and cell['id'] in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
            exec(compile(''.join(cell['source']), f'frozen#{cell["id"]}', 'exec'), scope)
    return scope


def seed_everything():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def validate_reference_config(config):
    expected = {'epochs': 10, 'batch_size': 16, 'lr': 1e-4, 'weight_decay': 0.,
                'gradient_clip': 1., 'patience': 0, 'seed': 42, 'requested_pos_weight': None}
    require(all(config['training'].get(k) == v for k, v in expected.items()), 'E024 training protocol drift')
    require('lr_schedule' not in config['training'], 'Unexpected reference schedule')
    require(config['model'] == {'input_dim': 784, 'hidden': 256, 'dropout': .3, 'baseline': False}, 'E024 model drift')
    require(config['architecture'] == 'residual-gcn-concat-layernorm-v1', 'E024 architecture drift')
    require(config['selection'] == {'top_k': 2, 'block_trigrams': True}, 'E024 selection drift')
    require(config['graph_policy'] == {'method': 'stored-smatch'}, 'E024 graph drift')
    require(config['position_encoding'] == {'method': 'sinusoidal', 'dim': 16, 'raw_input_dim': 768,
            'base': 10000., 'start_index': 0, 'scope': 'per-document'}, 'E024 position drift')
    require(config['oracle']['algorithm'] == 'greedy-best-improvement' and
            config['oracle']['max_sentences'] == 2 and config['oracle']['metric'] == 'rouge1_f1' and
            config['oracle']['use_stemmer'] is False, 'E024 oracle drift')
    require(config['checkpoint_metric'] == 'dev_macro_rouge1_f1', 'E024 checkpoint-selection drift')


def verify_reference(path):
    config = read(path / 'config.json')
    validate_reference_config(config)
    checkpoint = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
    summary, history = read(path / 'training_summary.json'), read(path / 'history.json')
    require(checkpoint['config'] == config, 'Reference checkpoint/config mismatch')
    require(summary['status'] == 'completed' and summary['experiment'] == 'E024', 'Incomplete reference')
    require(checkpoint['epoch'] == summary['best_epoch'] and checkpoint['dev_metrics'] == summary['dev_metrics'], 'Reference summary mismatch')
    require([h['epoch'] for h in history] == list(range(1, 11)), 'Incomplete reference history')
    require(max(h['rouge1_f1'] for h in history) == summary['dev_metrics']['rouge1_f1'], 'Reference checkpoint not best validation R1')
    return config


def load_inputs(output):
    load_locked_train_ids(manifest_path=BUNDLE / 'split_manifest.json')
    manifest = read(BUNDLE / 'split_manifest.json')
    require(manifest == read(REFERENCE / 'split_manifest.json'), 'E024 manifest mismatch')
    reference = verify_reference(REFERENCE)
    require(reference['execution']['bundle_manifest_sha256'] == sha256(BUNDLE / 'bundle_manifest.json'), 'E024 input bundle changed')
    require(reference['training']['epochs'] == 10 and reference['training']['seed'] == 42, 'Unexpected E024 training protocol')
    sources = {str(p.relative_to(ROOT)): sha256(p) for p in (
        Path(__file__), Path(backend.__file__), BUNDLE / 'train_gcn.source.ipynb', REFERENCE / 'executed_training.py')}
    protocol = {'study': 'full-cohort-lead-bias', 'seed': 42, 'variants': VARIANTS,
                'sources': sources, 'reference_checkpoint_sha256': sha256(REFERENCE / 'best.pt'),
                'reference_files': {name: sha256(REFERENCE / name) for name in
                                    ('config.json', 'training_summary.json', 'history.json', 'dev_predictions.jsonl')},
                'bundle_manifest_sha256': sha256(BUNDLE / 'bundle_manifest.json'),
                'consumed_manifest_sha256': sha256(BUNDLE / 'split_manifest.json'),
                'locked_manifest_sha256': sha256(ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json'),
                'packages': {name: version(name) for name in ('torch', 'torch-geometric', 'numpy', 'rouge-score')},
                'device': torch.cuda.get_device_name(), 'cpu_threads': torch.get_num_threads(),
                'test_evaluated': False, 'full_cohort': True, 'decoder': reference['selection'],
                'interpretation': 'Single seed; full dev used for checkpoint selection and comparison; test previously viewed, not evaluated here.'}
    protocol_path = output / 'protocol.json'
    if protocol_path.exists():
        require(read(protocol_path) == protocol, 'Study protocol changed; preserve existing results and investigate')
    else:
        require(not output.exists(), 'Existing unrecognized output is preserved')
        output.mkdir(parents=True)
        write(protocol_path, protocol)
        shutil.copy2(Path(__file__), output / 'study.source.py')
        shutil.copy2(Path(backend.__file__), output / 'loader.source.py')
        shutil.copy2(BUNDLE / 'split_manifest.json', output / 'split_manifest.json')
    loaded = backend.main(['--bundle', str(BUNDLE), '--output', str(output / 'input-verification'),
                           '--experiment', 'E030', '--platform', 'local', '--reference-run', str(REFERENCE)], load_only=True)
    examples = loaded['examples']
    oracle_positive = sum(len(e['gold']) for e in examples['train'])
    oracle_negative = sum(e['graph'].num_nodes for e in examples['train']) - oracle_positive
    require(oracle_positive == reference['training']['positive_labels'] and
            oracle_negative == reference['training']['negative_labels'], 'E024 oracle training targets changed')
    labels = {'method': 'canonical-extractive_summary', 'cap': None, 'splits': {}, 'statistics': {}}
    for split in ('train', 'dev'):
        records, counts = {}, {'positive': 0, 'negative': 0, 'documents': len(examples[split]), 'empty': 0, 'over_two': 0, 'disagree_with_oracle': 0}
        for ordinal, example in enumerate(examples[split], 1):
            graph = example['graph']
            require_finite(graph.x, 'features')
            require_finite(graph.edge_weight, 'edge weights')
            require(bool((graph.edge_weight >= 0).all()), 'Negative edge weights')
            path = SOURCE / split / f'{example["id"]}.json'
            raw = path.read_bytes()
            source = json.loads(raw.decode('utf-8-sig'))
            sentences = [' '.join(tokens) for tokens in source['clean_article']]
            reference_text = ' '.join(' '.join(tokens) for tokens in source['clean_summary'])
            require(sentences == example['sentences'] and reference_text == example['reference'], f'Canonical text mismatch: {split}/{example["id"]}')
            gold = validate_labels(source['extractive_summary'], len(sentences))
            records[example['id']] = {'gold': gold, 'source_sha256': hashlib.sha256(raw).hexdigest()}
            counts['positive'] += len(gold)
            counts['negative'] += len(sentences) - len(gold)
            counts['empty'] += not gold
            counts['over_two'] += len(gold) > 2
            counts['disagree_with_oracle'] += gold != example['gold']
            if ordinal % 20000 == 0 or ordinal == len(examples[split]):
                print(f'CANONICAL {split}: {ordinal}/{len(examples[split])} verified', flush=True)
        labels['splits'][split] = records
        labels['statistics'][split] = counts
    label_path = output / 'provided_labels.json'
    if label_path.exists():
        require(read(label_path) == labels, 'Canonical provided labels/source bytes changed')
    else:
        write(label_path, labels)
    for split in ('train', 'dev'):
        require([e['id'] for e in examples[split]] == manifest[split], 'Loaded ID order changed')
    return examples, labels, reference, protocol


def train_variant(output, name, spec, examples, labels, reference, scope):
    experiment, mode, label_source = spec
    path = output / name
    protocol_sha = sha256(output / 'protocol.json')
    if (path / 'summary.json').exists():
        summary = read(path / 'summary.json')
        require(summary['status'] == 'completed' and summary['protocol_sha256'] == protocol_sha, 'Changed completed run')
        require(sha256(path / 'best.pt') == summary['checkpoint_sha256'], 'Changed completed checkpoint')
        checkpoint = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
        require(checkpoint['config'] == read(path / 'config.json'), 'Completed configuration changed')
        require(checkpoint['epoch'] == summary['best_epoch'] and checkpoint['dev_metrics'] == summary['dev_metrics'], 'Completed checkpoint metadata mismatch')
        require([h['epoch'] for h in read(path / 'history.json')] == list(range(1, 11)), 'Incomplete completed history')
        for filename, expected in summary['artifact_sha256'].items():
            require(sha256(path / filename) == expected, f'Completed artifact changed: {filename}')
        print(f'REUSE {name}: verified completed checkpoint', flush=True)
        return
    require(not path.exists(), f'Incomplete run preserved for review: {path}')
    path.mkdir()
    train, dev = examples['train'], examples['dev']
    if label_source == 'provided':
        replaced = {}
        for split in ('train', 'dev'):
            replaced[split] = []
            for original in examples[split]:
                graph = copy.copy(original['graph'])
                gold = labels['splits'][split][original['id']]['gold']
                graph.y = torch.zeros_like(graph.y)
                graph.y[gold] = 1
                replaced[split].append(dict(original, graph=graph, gold=gold))
        train, dev = replaced['train'], replaced['dev']
    positive = sum(len(e['gold']) for e in train)
    negative = sum(e['graph'].num_nodes for e in train) - positive
    require(positive > 0 and negative > 0, 'Degenerate training supervision')
    config = copy.deepcopy(reference)
    config['execution'] = {'experiment': experiment, 'parent': 'E024', 'initialization': 'from scratch; no parent weights',
                           'test_evaluated': False, 'protocol_sha256': protocol_sha, 'position_mode': mode,
                           'label_source': label_source, 'runner_sha256': sha256(__file__),
                           'consumed_manifest_sha256': sha256(output / 'split_manifest.json')}
    config['training'].update(positive_labels=positive, negative_labels=negative, effective_pos_weight=negative / positive)
    config['features'] = str(BUNDLE)
    config['position_encoding'] = dict(reference['position_encoding'], injection=mode)
    config['model']['input_dim'] = 784 if mode == 'early' else 768
    config['architecture'] = f'e024-{mode}-position'
    if label_source == 'provided':
        config['oracle'] = {'algorithm': 'canonical-extractive_summary', 'max_sentences': None,
                            'labels_sha256': sha256(output / 'provided_labels.json')}
    write(path / 'config.json', config)
    seed_everything()
    local = dict(scope)
    local.update(config=config, model_from_config=lambda saved: Scorer(saved['execution']['position_mode']),
                 OUTPUT=path, DEVICE='cuda', train=train, validation=dev,
                 pos_weight=torch.tensor(negative / positive, dtype=torch.float32, device='cuda'),
                 FROZEN_RUN=None, MODEL_VARIANT='layernorm', ARCHITECTURE=config['architecture'],
                 EPOCHS=10, BATCH_SIZE=16, LEARNING_RATE=1e-4, WEIGHT_DECAY=0., GRADIENT_CLIP=1.,
                 SEED=42, PATIENCE=0, TOP_K=2, TRIGRAM_BLOCKING=True, LOG_EVERY=1000)
    training = (REFERENCE / 'executed_training.py').read_text(encoding='utf-8')
    write(path / 'provenance.json', {'protocol_sha256': protocol_sha, 'training_loop_sha256': sha256(REFERENCE / 'executed_training.py'),
                                    'provided_labels_sha256': sha256(output / 'provided_labels.json'),
                                    'parameter_count_guard': 'Recorded explicitly; architecture dimensions covered by regression checks'})
    (path / 'executed_training.py').write_text(training, encoding='utf-8')
    started = time.monotonic()
    print(f'TRAIN START {name}: {len(train)} documents, pos_weight={negative / positive:.6f}', flush=True)
    exec(compile(training, str(path / 'executed_training.py'), 'exec'), local)
    checkpoint = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
    model = Scorer(mode)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    for value in model.state_dict().values():
        require_finite(value, 'checkpoint')
    write(path / 'summary.json', {'status': 'completed', 'experiment': experiment, 'position_mode': mode,
                                 'label_source': label_source, 'protocol_sha256': protocol_sha,
                                 'checkpoint_sha256': sha256(path / 'best.pt'), 'best_epoch': checkpoint['epoch'],
                                 'dev_metrics': checkpoint['dev_metrics'], 'epochs': len(local['history']),
                                 'parameters': sum(p.numel() for p in model.parameters()),
                                 'artifact_sha256': {filename: sha256(path / filename) for filename in
                                                    ('config.json', 'history.json', 'dev_predictions.jsonl', 'executed_training.py', 'provenance.json')},
                                 'elapsed_seconds': time.monotonic() - started, 'test_evaluated': False})
    del local, model, checkpoint
    torch.cuda.empty_cache()
    print(f'TRAIN COMPLETE {name}', flush=True)


@torch.inference_mode()
def predict(model, examples):
    # Match the original evaluator's per-document GPU execution exactly.
    model.eval()
    for example in examples:
        logits = model(example['graph'].clone().to('cuda'))
        require_finite(logits, 'evaluation logits')
        yield logits.cpu().tolist()


def vector(example, indices, provided):
    summary = ' '.join(example['sentences'][i] for i in indices)
    rouge = SCORER.score(example['reference'], summary)
    result = [v for key in ('rouge1', 'rouge2', 'rougeL') for v in (rouge[key].precision, rouge[key].recall, rouge[key].fmeasure)]
    chosen = set(indices)
    for gold in (example['gold'], provided):
        hits = len(chosen.intersection(gold))
        precision = hits / len(chosen) if chosen else 0.
        recall = hits / len(gold) if gold else 0.
        result += [precision, recall, 2 * hits / (len(chosen) + len(gold)) if chosen or gold else 0., float(chosen == set(gold))]
    lead = chosen == {0, 1}
    result += [len(chosen), float(lead), float(lead and set(example['gold']) == {0, 1}), float(lead and set(provided) == {0, 1})]
    return np.array(result, dtype=float), summary


def evaluate_one(output, name, dev, labels, path=None, mode='early', baseline=False):
    destination = output / name
    destination.mkdir(exist_ok=True)
    values = []
    previous = None
    if baseline:
        previous = [json.loads(line) for line in (REFERENCE / 'dev_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        require([r['id'] for r in previous] == [e['id'] for e in dev], 'Historical prediction order mismatch')
    if path is None:
        logits_rows = (None for _ in dev)
    else:
        checkpoint = torch.load(path / 'best.pt', map_location='cuda', weights_only=True)
        model = Scorer(mode).cuda()
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        logits_rows = predict(model, dev)
    target = destination / 'predictions_logits.jsonl.gz'
    with gzip.open(target.with_suffix('.gz.tmp'), 'wt', encoding='utf-8') as stream:
        for ordinal, (example, logits) in enumerate(zip(dev, logits_rows)):
            indices = list(range(min(2, len(example['sentences'])))) if logits is None else select(logits, example['sentences'])
            provided = labels['splits']['dev'][example['id']]['gold']
            metrics, summary = vector(example, indices, provided)
            if baseline:
                old = previous[ordinal]
                require(indices == old['selected_sentences'] and summary == old['summary'], f'E024 selection reproduction failed: {example["id"]}')
                for metric in ('rouge1_f1', 'rouge2_f1', 'rougeL_f1'):
                    require(abs(metrics[METRICS.index(metric)] - old[metric]) <= 1e-12, 'E024 document ROUGE mismatch')
            values.append(metrics)
            stream.write(json.dumps({'id': example['id'], 'selected_sentences': indices, 'summary': summary,
                                     'oracle_labels': example['gold'], 'provided_labels': provided, 'logits': logits,
                                     'metrics': dict(zip(METRICS, metrics.tolist()))}, ensure_ascii=False, allow_nan=False) + '\n')
            if (ordinal + 1) % 2000 == 0 or ordinal + 1 == len(dev):
                print(f'EVALUATE {name}: {ordinal + 1}/{len(dev)}', flush=True)
    os.replace(target.with_suffix('.gz.tmp'), target)
    matrix = np.stack(values)
    require(np.isfinite(matrix).all(), 'Nonfinite document metrics')
    if baseline:
        expected = read(REFERENCE / 'training_summary.json')['dev_metrics']
        for metric in ('rouge1_f1', 'rouge2_f1', 'rougeL_f1'):
            require(abs(matrix[:, METRICS.index(metric)].mean() - expected[metric]) <= 1e-12, 'E024 aggregate ROUGE mismatch')
        write(destination / 'reproduction.json', {'status': 'passed', 'documents': len(dev), 'rouge_tolerance': 1e-12,
                                                 'reference_checkpoint_sha256': sha256(REFERENCE / 'best.pt'),
                                                 'checkpoint_location': str(REFERENCE), 'weights_copied': False})
    np.save(destination / 'document_metrics.npy', matrix, allow_pickle=False)
    write(destination / 'evaluation.json', {'documents': len(dev), 'metrics': METRICS,
                                          'prediction_sha256': sha256(target), 'matrix_sha256': sha256(destination / 'document_metrics.npy'),
                                          'checkpoint_sha256': sha256(path / 'best.pt') if path else None,
                                          'test_evaluated': False})
    if path:
        del model, checkpoint
        torch.cuda.empty_cache()
    return matrix


def groups(dev):
    masks = {'all': np.ones(len(dev), dtype=bool)}
    counts = np.array([len(e['gold']) for e in dev])
    for count in sorted(set(counts.tolist())):
        masks[f'oracle_count_{count}'] = counts == count
    exact = np.array([e['gold'] == [0, 1] for e in dev])
    masks.update(oracle_exact_12=exact, oracle_not_exact_12=~exact,
                 oracle_later_only=np.array([bool(e['gold']) and not set(e['gold']).intersection({0, 1}) for e in dev]),
                 oracle_mixed=np.array([bool(set(e['gold']).intersection({0, 1})) and bool(set(e['gold']) - {0, 1}) for e in dev]))
    return masks


def aggregate(matrix, mask):
    selected = matrix[mask]
    result = dict(zip(METRICS, selected.mean(axis=0).tolist()))
    lead = result['lead12_frequency']
    result['lead12_precision_oracle'] = result['lead12_correct_oracle'] / lead if lead else None
    result['lead12_precision_provided'] = result['lead12_correct_provided'] / lead if lead else None
    return result


def report(output, matrices, dev, labels):
    rows = []
    for name, matrix in matrices.items():
        for group, mask in groups(dev).items():
            if mask.any():
                rows.append({'configuration': name, 'group': group, 'documents': int(mask.sum()), **aggregate(matrix, mask)})
    csv_write(output / 'metrics.csv', rows)
    intervals = []
    # Identical bootstrap resamples for every paired model contrast.
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(dev), size=(2000, len(dev)))
    for name, matrix in matrices.items():
        for comparator in ('E024-baseline', 'LEAD-2'):
            if name == comparator:
                continue
            delta = matrix - matrices[comparator]
            for index, metric in enumerate(METRICS):
                sampled = np.empty(2000)
                for start in range(0, 2000, 50):
                    sampled[start:start + 50] = delta[draws[start:start + 50], index].mean(axis=1)
                intervals.append({'configuration': name, 'comparator': comparator, 'metric': metric,
                                  'delta': float(delta[:, index].mean()), 'low': float(np.quantile(sampled, .025)),
                                  'high': float(np.quantile(sampled, .975)), 'documents': len(dev), 'replicates': 2000, 'seed': 42})
    csv_write(output / 'paired_bootstrap.csv', intervals)
    overall = [row for row in rows if row['group'] == 'all']
    lines = ['# Full-cohort LEAD-bias study (M1 / SMATCH)', '',
             '116,663 training / 10,972 validation documents; seed 42. No test evaluation in this study.', '',
             '| Configuration | R1 F1 | R2 F1 | RL F1 | Oracle sentence F1 | Provided sentence F1 | LEAD-2 % |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in overall:
        lines.append('| ' + row['configuration'] + ' | ' + ' | '.join(f'{100 * row[key]:.4f}' for key in
            ('rouge1_f1', 'rouge2_f1', 'rougeL_f1', 'oracle_f1', 'provided_f1', 'lead12_frequency')) + ' |')
    lines += ['', '## Interpretation', '',
              'Full validation data selected the checkpoints and is reused for these comparisons. Results and bootstrap intervals are exploratory and conditional on one training seed.',
              'Provided labels are retained without a two-sentence cap, while every learned decoder retains its original maximum of two sentences. Selection scores against both target sets are reported separately.',
              'E056 changes labels and the training-derived class weight. E057/E058 change model capacity as well as position access; parameter counts are recorded in their summaries.',
              'Fewer LEAD-2 selections alone is not improved summary quality. Prior test scores were already viewed; this study makes no claim of an untouched test.', '',
              'All metric CSVs use 0–1 scales; this table uses 0–100. Per-document logits and predictions are compressed JSONL.', '',
              '## Training and labels', '', json.dumps(labels['statistics'], indent=2), '']
    for name in VARIANTS:
        summary = read(output / name / 'summary.json')
        lines.append(f'- {name}: epoch {summary["best_epoch"]}, {summary["parameters"]:,} parameters, {summary["elapsed_seconds"]:.1f} seconds.')
    lines += ['', '## Paired ROUGE-1 differences', '']
    for row in intervals:
        if row['metric'] == 'rouge1_f1':
            lines.append(f'- {row["configuration"]} minus {row["comparator"]}: {100*row["delta"]:+.4f} [{100*row["low"]:+.4f}, {100*row["high"]:+.4f}].')
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    begin, end = '<!-- FULL-COHORT-LEAD-BIAS:BEGIN -->', '<!-- FULL-COHORT-LEAD-BIAS:END -->'
    main = ROOT / 'EXPERIMENTS.md'
    content = main.read_text(encoding='utf-8')
    block = '\n'.join([begin, '', '## Full-cohort M1 LEAD-bias study', '',
                       '[Full report](runs/full-cohort-lead-bias/report.md). All results below are validation scores, seed 42; checkpoints selected on this same validation cohort.', '',
                       *lines[4:4 + 2 + len(overall)], '',
                       'E056: dataset-provided labels (all retained); E057: late position; E058: no position. All other training settings follow E024.',
                       'Single-seed exploratory comparison; no test evaluation. See the report for paired bootstrap intervals and supervision differences.', '', end])
    if begin in content:
        require(content.count(begin) == content.count(end) == 1, 'Malformed experiment report block')
        content = content[:content.index(begin)] + block + content[content.index(end) + len(end):]
    else:
        content += '\n\n' + block + '\n'
    main.write_text(content, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    require(output == OUTPUT.resolve(), 'This fixed study writes only its agreed run folder')
    require(torch.cuda.is_available(), 'CUDA GPU required; no CPU training fallback')
    torch.set_num_threads(4)
    started = time.monotonic()
    data, labels, reference, protocol = load_inputs(output)
    scope = frozen_scope()
    dev = data['dev']
    baseline = evaluate_one(output, 'E024-baseline', dev, labels, REFERENCE, 'early', baseline=True)
    lead = evaluate_one(output, 'LEAD-2', dev, labels)
    matrices = {'LEAD-2': lead, 'E024-baseline': baseline}
    for name, spec in VARIANTS.items():
        train_variant(output, name, spec, data, labels, reference, scope)
        matrices[name] = evaluate_one(output, name, dev, labels, output / name, spec[1])
    require(sha256(REFERENCE / 'best.pt') == protocol['reference_checkpoint_sha256'], 'Reference checkpoint changed during study')
    for filename, expected in protocol['reference_files'].items():
        require(sha256(REFERENCE / filename) == expected, f'Reference artifact changed during study: {filename}')
    report(output, matrices, dev, labels)
    files = {str(p.relative_to(output)): sha256(p) for p in output.rglob('*') if p.is_file() and p.name not in ('checksums.json', 'completion.json') and p.suffix != '.log'}
    write(output / 'checksums.json', files)
    write(output / 'completion.json', {'status': 'completed', 'elapsed_seconds': time.monotonic() - started,
                                      'configurations': list(matrices), 'documents': len(dev),
                                      'checksums_sha256': sha256(output / 'checksums.json'),
                                      'protocol_sha256': sha256(output / 'protocol.json'),
                                      'reference_checkpoint_unchanged': sha256(REFERENCE / 'best.pt') == protocol['reference_checkpoint_sha256'],
                                      'test_evaluated': False, 'finished_utc': datetime.now(timezone.utc).isoformat()})
    print('FULL-COHORT LEAD-BIAS STUDY COMPLETE; EXPERIMENTS.md updated', flush=True)


if __name__ == '__main__':
    main()
