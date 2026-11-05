"""E024 full-cohort oracle-score audit and validation-selected threshold decoding.

No training. Always retain the highest-scoring sentence; accept at most one
additional legacy trigram-compatible sentence if its sigmoid score >= threshold.
"""
from collections import Counter
from datetime import datetime, timezone
import csv
import gzip
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import random
import sys
import time
import zipfile

import numpy as np
from rouge_score import rouge_scorer
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/liputan6'))
from lock_training_dataset import load_locked_train_ids
from postprocess_full_cohort_lead_bias import render

REFERENCE = ROOT / 'runs/E024/smatch-s42'
BUNDLE = ROOT / 'artifacts/E022/inputs'
OUTPUT = ROOT / 'runs/E024/oracle-threshold-study'
GRID = [i / 10 for i in range(11)]
ROUGE = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
METRICS = [f'{r}_{v}' for r in ('rouge1', 'rouge2', 'rougeL') for v in ('precision', 'recall', 'f1')]
METRICS += ['oracle_precision', 'oracle_recall', 'oracle_f1', 'exact_set',
            'sentence_count', 'lead12_frequency', 'lead12_correct']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sigmoid(logits):
    values = np.asarray(logits, dtype=np.float64)
    require(values.ndim == 1 and np.isfinite(values).all(), 'Invalid logits')
    return np.exp(-np.logaddexp(0, -values))


def decode(logits, sentences, threshold=0):
    scores = sigmoid(logits)
    require(len(scores) == len(sentences) > 0 and np.isfinite(threshold) and 0 <= threshold <= 1,
            'Invalid sentences or threshold')
    chosen, used = [], set()
    for index in sorted(range(len(scores)), key=lambda i: (-float(logits[i]), i)):
        if chosen and scores[index] < threshold:
            continue
        tokens = sentences[index].lower().split()
        trigrams = set(zip(tokens, tokens[1:], tokens[2:]))
        if used.intersection(trigrams):
            continue
        chosen.append(index)
        used.update(trigrams)
        if len(chosen) == 2:
            break
    return sorted(chosen)


def histogram(scores):
    values = np.asarray(scores)
    require(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), 'Invalid sigmoid scores')
    return np.histogram(values, bins=np.array(GRID))[0]


def choose_threshold(scores):
    require(len(scores) == len(GRID) and np.isfinite(scores).all(), 'Invalid validation grid')
    return GRID[int(np.argmax(scores))]


def vector(sentences, selected, gold, reference, clean=False):
    text = render(sentences, selected, clean)
    scores = ROUGE.score(reference, text)
    result = [v for r in ('rouge1', 'rouge2', 'rougeL')
              for v in (scores[r].precision, scores[r].recall, scores[r].fmeasure)]
    hits = len(set(selected) & set(gold))
    result += [hits / len(selected), hits / len(gold) if gold else 0.,
               2 * hits / (len(selected) + len(gold)), float(set(selected) == set(gold)),
               len(selected), float(set(selected) == {0, 1}), float(set(selected) == set(gold) == {0, 1})]
    return np.array(result, dtype=np.float64)


def csv_write(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_model(config):
    notebook = read(REFERENCE / 'train_gcn.source.ipynb')
    cells = {c['id']: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}
    scope = {'__name__': 'e024_threshold_frozen', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
    for cell in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
        exec(compile(cells[cell], f'frozen-e024#{cell}', 'exec'), scope)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    require(torch.cuda.is_available(), 'Expected original CUDA inference environment')
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    checkpoint = torch.load(REFERENCE / 'best.pt', map_location='cpu', weights_only=True)
    require(checkpoint['epoch'] == 8 and checkpoint['config'] == config, 'Checkpoint/config mismatch')
    model = scope['model_from_config'](config).to('cuda').eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    require(all(torch.isfinite(p).all() for p in model.parameters()), 'Nonfinite checkpoint')
    return model, scope


@torch.inference_mode()
def infer(row, model, scope):
    raw, a, sentences = row['embeddings'], row['adjacency'], row['sentences']
    n = len(sentences)
    require(n > 0 and raw.shape == (n, 768) and a.shape == (n, n), 'Invalid sentence-node mapping')
    require(bool(torch.isfinite(raw).all() and torch.isfinite(a).all()), 'Nonfinite graph input')
    require(bool(torch.allclose(a, a.T, atol=1e-5, rtol=0)), 'Asymmetric graph')
    edges = a.nonzero().T.contiguous()
    graph = scope['Data'](x=torch.cat([raw, scope['make_position_encoding'](n, 16)], -1),
                          edge_index=edges, edge_weight=a[edges[0], edges[1]])
    logits = model(graph.to('cuda')).cpu().tolist()
    require(np.isfinite(logits).all(), 'Nonfinite inference logits')
    require(decode(logits, sentences) == scope['select_sentences'](torch.tensor(logits), sentences, top_k=2, block_trigrams=True),
            'Legacy decoder mismatch')
    return logits


def check_gold(gold, n):
    require(isinstance(gold, list) and gold == sorted(set(gold)) and len(gold) <= 2
            and all(type(i) is int and 0 <= i < n for i in gold), 'Invalid oracle labels')


def evaluate(rows, saved, policies, model, scope, split):
    raw, cleaned, predictions = [], [], []
    start = time.monotonic()
    for number, row in enumerate(rows, 1):
        doc_id, sentences, gold, reference = row['id'], row['sentences'], row['gold'], row['reference']
        check_gold(gold, len(sentences))
        logits = row.get('logits')
        if logits is None:
            logits = infer(row, model, scope)
        baseline = decode(logits, sentences)
        old = saved[doc_id]
        require(baseline == old['selected_sentences'] and render(sentences, baseline, False) == old['summary'],
                f'Historical {split} selection mismatch: {doc_id}')
        require(gold == old['gold_sentences'], f'Historical {split} oracle mismatch: {doc_id}')
        base_vector = vector(sentences, baseline, gold, reference)
        require(all(abs(base_vector[METRICS.index(f'{r}_f1')] - old[f'{r}_f1']) < 1e-12
                    for r in ('rouge1', 'rouge2', 'rougeL')), f'Historical ROUGE mismatch: {doc_id}')
        top1 = [max(range(len(logits)), key=lambda i: (logits[i], -i))]
        cache = {tuple(baseline): (base_vector, vector(sentences, baseline, gold, reference, True))}
        if top1 != baseline:
            cache[tuple(top1)] = (vector(sentences, top1, gold, reference), vector(sentences, top1, gold, reference, True))
        selections = [decode(logits, sentences, t) for t in policies]
        require(all(tuple(s) in cache for s in selections), 'Threshold changed legacy compatible candidate')
        raw.append([cache[tuple(s)][0] for s in selections])
        cleaned.append([cache[tuple(s)][1] for s in selections])
        predictions.append({'id': doc_id, 'sentences': sentences, 'reference': reference, 'oracle_labels': gold,
                            'logits': logits, 'baseline_selected': baseline,
                            'policy_selections': selections})
        if number % 2000 == 0:
            print(f'EVALUATE {split} {number:,} | {time.monotonic() - start:.0f}s', flush=True)
    return np.asarray(raw).transpose(1, 0, 2), np.asarray(cleaned).transpose(1, 0, 2), predictions


def aggregate(raw, cleaned, thresholds, split):
    result = []
    for index, threshold in enumerate(thresholds):
        for variant, matrix in [('raw', raw), ('cleaned', cleaned)]:
            means = matrix[index].mean(axis=0)
            detail = dict(zip(METRICS, means.tolist()))
            counts = matrix[index, :, METRICS.index('sentence_count')]
            lead = means[METRICS.index('lead12_frequency')]
            result.append({'split': split, 'threshold': threshold, 'variant': variant,
                           **detail, 'one_sentence_fraction': float((counts == 1).mean()),
                           'two_sentence_fraction': float((counts == 2).mean()),
                           'lead12_precision': detail['lead12_correct'] / lead if lead else None})
    return result


def main():
    require(not OUTPUT.exists(), f'Preserve existing output: {OUTPUT}')
    OUTPUT.mkdir(parents=True)
    started = time.monotonic()
    inputs = {}

    def protect(path, expected=None):
        digest = sha256(path)
        require(expected is None or digest == expected, f'Input checksum mismatch: {path}')
        inputs[str(path.relative_to(ROOT))] = digest
        return digest

    load_locked_train_ids(manifest_path=BUNDLE / 'split_manifest.json')
    manifest = read(BUNDLE / 'split_manifest.json')
    lock_path = ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json'
    locked_manifest = read(lock_path)
    require(all(manifest[s] == locked_manifest[s] for s in ('train', 'dev', 'test')), 'Cohort lock mismatch')
    require(manifest == read(REFERENCE / 'split_manifest.json'), 'E024 cohort mismatch')
    config, report = read(REFERENCE / 'config.json'), read(BUNDLE / 'bundle_manifest.json')
    require(config['oracle']['algorithm'] == 'greedy-best-improvement' and config['oracle']['max_sentences'] == 2,
            'Unexpected E024 oracle')
    for path in [lock_path, BUNDLE / 'split_manifest.json', REFERENCE / 'split_manifest.json', Path(__file__),
                 ROOT / 'codex/checks/check_e024_oracle_threshold.py',
                 ROOT / 'codex/audits/postprocess_full_cohort_lead_bias.py']:
        protect(path)
    for name in ('best.pt', 'config.json', 'training_summary.json', 'history.json', 'train_gcn.source.ipynb',
                 'dev_predictions.jsonl', 'test_predictions.jsonl', 'test_metrics.json', 'test_evaluation.json'):
        protect(REFERENCE / name)
    protect(BUNDLE / 'bundle_manifest.json', config['execution']['bundle_manifest_sha256'])
    reproduction_path = ROOT / 'runs/full-cohort-lead-bias/E024-baseline/reproduction.json'
    protect(reproduction_path)
    require(sha256(REFERENCE / 'best.pt') == read(reproduction_path)['reference_checkpoint_sha256'],
            'Historical E024 checkpoint identity mismatch')
    require(version('rouge-score') == config['oracle']['rouge_score_version'], 'ROUGE version changed')
    for name, info in report['files'].items():
        protect(BUNDLE / name, info['sha256'])
    protocol = {'checkpoint_sha256': inputs[str((REFERENCE / 'best.pt').relative_to(ROOT))],
                'threshold_grid': GRID, 'minimum_sentences': 1, 'maximum_sentences': 2,
                'threshold_rule': 'sigmoid >= threshold; always retain highest raw logit; legacy trigram blocking',
                'tie_break': 'lower sentence index; source-order output',
                'selection': 'highest raw validation macro ROUGE-1 F1; exact ties choose smallest threshold',
                'score': 'float64 sigmoid of logits; not calibrated probabilities',
                'oracle': config['oracle'], 'seed': 42,
                'cohort_sizes': {s: len(manifest[s]) for s in manifest if s in ('train', 'dev', 'test')},
                'packages': {p: version(p) for p in ('torch', 'torch-geometric', 'numpy', 'rouge-score')},
                'hardware': torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
                'test_selection_warning': 'Previously viewed test; no test tuning; exploratory comparison'}
    write(OUTPUT / 'protocol.json', protocol)
    model, scope = load_model(config)
    saved_dev = {r['id']: r for r in map(json.loads, (REFERENCE / 'dev_predictions.jsonl').read_text(encoding='utf-8').splitlines())}
    require(list(saved_dev) == manifest['dev'], 'Historical dev order mismatch')
    train_records, dev_rows, positive, negative = {}, {}, [], []
    train_counts, counts_by_label = Counter(), {1: [], 2: []}
    all_ids = {'train': set(manifest['train']), 'dev': set(manifest['dev'])}
    parent = read(BUNDLE / 'parent_config.json')
    require(parent['oracle'] == config['oracle'], 'Bundle oracle definition differs from E024')
    count = 0
    for part in report['parts']:
        split = part['split']
        require(split in all_ids, 'Unexpected bundle split')
        path = BUNDLE / part['name']
        protect(path, part['sha256'])
        require(path.stat().st_size == part['bytes'], 'Bundle size mismatch')
        rows = torch.load(path, map_location='cpu', weights_only=True)
        require(len(rows) == part['documents'], 'Bundle document count mismatch')
        for row in rows:
            doc_id = row['id']
            destination = train_records if split == 'train' else dev_rows
            require(doc_id in all_ids[split] and doc_id not in destination, f'Duplicate or unknown ID: {doc_id}')
            check_gold(row['gold'], len(row['sentences']))
            signature = hashlib.sha256(json.dumps({'sentences': row['sentences'], 'reference': row['reference'],
                        'settings': parent['oracle']}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            require(signature == row['oracle_signature'], 'Oracle signature mismatch')
            logits = infer(row, model, scope)
            if split == 'train':
                scores = sigmoid(logits)
                mask = np.zeros(len(scores), dtype=bool)
                mask[row['gold']] = True
                positive.extend(scores[mask].tolist())
                negative.extend(scores[~mask].tolist())
                k = len(row['gold'])
                train_counts[k] += 1
                if k:
                    counts_by_label[k].extend(scores[mask].tolist())
                train_records[doc_id] = {'id': doc_id, 'oracle_labels': row['gold'], 'logits': logits}
                count += 1
            else:
                dev_rows[doc_id] = {'id': doc_id, 'sentences': row['sentences'], 'reference': row['reference'],
                                    'gold': row['gold'], 'logits': logits}
        del rows
        print(f'INFERENCE {part["name"]}: training={count:,}, validation={len(dev_rows):,}', flush=True)
    require(set(train_records) == all_ids['train'] and set(dev_rows) == all_ids['dev'], 'Missing locked documents')
    require(len(positive) == report['train_labels']['positive'] and len(negative) == report['train_labels']['negative'],
            'E024 training-label totals mismatch')
    with gzip.open(OUTPUT / 'train-logits.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for doc_id in manifest['train']:
            stream.write(json.dumps(train_records[doc_id], ensure_ascii=False, allow_nan=False) + '\n')
    del train_records

    def describe(values):
        return {'count': len(values), 'min': float(np.min(values)), 'max': float(np.max(values)),
                'mean': float(np.mean(values)), 'median': float(np.median(values)),
                'percentiles_5_25_75_95': np.percentile(values, [5, 25, 75, 95]).tolist()} if len(values) else {'count': 0}

    train_stats = {'documents': count, 'oracle_count_documents': {str(k): train_counts[k] for k in (0, 1, 2)},
                   'mean_oracle_sentences': len(positive) / count, 'positive_sentences': len(positive),
                   'negative_sentences': len(negative), 'positive_scores': describe(positive),
                   'negative_scores': describe(negative), 'positive_histogram': histogram(positive).tolist(),
                   'negative_histogram': histogram(negative).tolist(),
                   'positive_scores_by_oracle_count': {str(k): describe(v) for k, v in counts_by_label.items()}}
    write(OUTPUT / 'training-statistics.json', train_stats)
    csv_write(OUTPUT / 'training-oracle-counts.csv', [{'oracle_sentences': k, 'documents': train_counts[k],
              'fraction': train_counts[k] / count} for k in (0, 1, 2)])
    csv_write(OUTPUT / 'training-score-bins.csv', [{'lower': i / 10, 'upper': (i + 1) / 10,
              'interval': 'closed at 1.0' if i == 9 else 'left-closed, right-open',
              'oracle_sentences': train_stats['positive_histogram'][i],
              'nonoracle_sentences': train_stats['negative_histogram'][i],
              'oracle_fraction': train_stats['positive_histogram'][i] / len(positive)} for i in range(10)])
    del positive, negative, counts_by_label
    dev_raw, dev_clean, dev_predictions = evaluate([dev_rows[i] for i in manifest['dev']], saved_dev, GRID, model, scope, 'dev')
    del dev_rows
    expected_dev = read(REFERENCE / 'training_summary.json')['dev_metrics']
    require(all(abs(dev_raw[0, :, METRICS.index(f'{r}_f1')].mean() - expected_dev[f'{r}_f1']) < 1e-12
                for r in ('rouge1', 'rouge2', 'rougeL')), 'Aggregate validation reproduction failed')
    best = choose_threshold(dev_raw[:, :, METRICS.index('rouge1_f1')].mean(axis=1))
    best_index = GRID.index(best)
    write(OUTPUT / 'threshold_locked.json', {'threshold': best, 'chosen_utc': datetime.now(timezone.utc).isoformat(),
          'criterion': protocol['selection'], 'dev_raw_rouge1_f1': float(dev_raw[best_index, :, 2].mean()),
          'test_inference_started': False, 'test_scores_used_for_selection': False})
    print(f'THRESHOLD LOCKED from validation: {best:.1f}', flush=True)
    np.savez_compressed(OUTPUT / 'dev-metrics.npz', raw=dev_raw, cleaned=dev_clean)
    for p in dev_predictions:
        p['threshold_selected'] = p['policy_selections'][best_index]
    with gzip.open(OUTPUT / 'dev-predictions.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for p in dev_predictions:
            stream.write(json.dumps(p, ensure_ascii=False, allow_nan=False) + '\n')
    result_rows = aggregate(dev_raw, dev_clean, GRID, 'dev')
    csv_write(OUTPUT / 'validation-thresholds.csv', result_rows)

    # Only the locked policy and baseline access test. No test threshold sweep.
    historical = read(REFERENCE / 'test_evaluation.json')
    data = ROOT / 'data/liputan6'
    feature_path, matrix_path = data / 'features/test.pt', data / 'adjacency_matrices/test.npz'
    expected_files = {Path(p).name: digest for p, digest in historical['input_file_sha256'].items()}
    protect(feature_path, expected_files['test.pt'])
    protect(matrix_path, expected_files['test.npz'])
    features = {}
    wanted = set(manifest['test'])
    for row in torch.load(feature_path, map_location='cpu', weights_only=True):
        doc_id = str(row['id'])
        if doc_id in wanted:
            require(doc_id not in features, 'Duplicate test features')
            features[doc_id] = row['embeddings'].float().contiguous()
    require(set(features) == set(manifest['test']), 'Missing test features')
    saved_test = {r['id']: r for r in map(json.loads, (REFERENCE / 'test_predictions.jsonl').read_text(encoding='utf-8').splitlines())}
    require(list(saved_test) == manifest['test'], 'Historical test order mismatch')
    identity_hash = hashlib.sha256()

    def test_rows():
        with zipfile.ZipFile(matrix_path) as archive:
            for doc_id in manifest['test']:
                source_bytes = (data / 'source/Liputan6/liputan6/liputan6_data/canonical/test' / f'{doc_id}.json').read_bytes()
                source = json.loads(source_bytes.decode('utf-8-sig'))
                raw = features.pop(doc_id)
                adjacency = np.load(io.BytesIO(archive.read(doc_id + '.npy')), allow_pickle=False).astype(np.float32)
                identity = {'id': doc_id, 'shape': list(raw.shape), 'source': hashlib.sha256(source_bytes).hexdigest(),
                            'features': hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
                            'adjacency': hashlib.sha256(adjacency.tobytes()).hexdigest()}
                identity_hash.update(json.dumps(identity, sort_keys=True).encode())
                yield {'id': doc_id, 'sentences': [' '.join(t) for t in source['clean_article']],
                       'reference': ' '.join(' '.join(t) for t in source['clean_summary']),
                       'gold': saved_test[doc_id]['gold_sentences'], 'embeddings': raw,
                       'adjacency': torch.from_numpy(adjacency)}

    test_raw, test_clean, test_predictions = evaluate(test_rows(), saved_test, [0., best], model, scope, 'test')
    require(identity_hash.hexdigest() == historical['input_identity']['sha256'], 'Test source/features/adjacency content changed')
    require(len(test_predictions) == len(manifest['test']) == 10972, 'Test count mismatch')
    expected_test = read(REFERENCE / 'test_metrics.json')['metrics']
    require(all(abs(test_raw[0, :, METRICS.index(f'{r}_f1')].mean() - expected_test[f'{r}_f1']) < 1e-12
                for r in ('rouge1', 'rouge2', 'rougeL')), 'Aggregate test reproduction failed')
    for p in test_predictions:
        p['threshold_selected'] = p['policy_selections'][1]
    with gzip.open(OUTPUT / 'test-predictions.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for p in test_predictions:
            stream.write(json.dumps(p, ensure_ascii=False, allow_nan=False) + '\n')
    np.savez_compressed(OUTPUT / 'test-metrics.npz', raw=test_raw, cleaned=test_clean)
    result_rows += aggregate(test_raw, test_clean, [0., best], 'test')
    csv_write(OUTPUT / 'metrics.csv', result_rows)
    table = ['| Split / decoder | Raw R1 | Raw R2 | Raw RL | Cleaned R1 | Cleaned R2 | Cleaned RL | Mean sentences | One-sentence % |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for split, raw, clean, selected_index in [('Validation', dev_raw, dev_clean, best_index), ('Test', test_raw, test_clean, 1)]:
        for label, index in [('Baseline', 0), (f'Threshold {best:.1f}', selected_index)]:
            numbers = [f'{100 * values[index, :, METRICS.index(f"{r}_f1")].mean():.4f}' for values in (raw, clean)
                       for r in ('rouge1', 'rouge2', 'rougeL')]
            counts = raw[index, :, METRICS.index('sentence_count')]
            table.append(f'| {split} / {label} | ' + ' | '.join(numbers) + f' | {counts.mean():.4f} | {100 * (counts == 1).mean():.2f} |')
    body = ['# E024 oracle-score audit and threshold decoding', '',
            f'Training documents: {count:,}. Mean oracle labels/document: {train_stats["mean_oracle_sentences"]:.6f}.',
            f'Oracle label counts (0/1/2): {train_counts[0]:,} / {train_counts[1]:,} / {train_counts[2]:,}.',
            f'Oracle-positive sigmoid min/max: {train_stats["positive_scores"]["min"]:.8g} / {train_stats["positive_scores"]["max"]:.8g}.',
            f'Validation-selected threshold: **{best:.1f}**. Grid 0.0–1.0 in steps of 0.1; exact ties choose the smallest threshold.',
            'Always keep the highest logit; at most two sentences; legacy trigram blocking and source order. No retraining.',
            'ROUGE is document-macro F1 × 100 here; CSV includes all ROUGE P/R/F1 and document-macro oracle selection metrics.', '',
            *table, '', '## Training score bins (uncalibrated sigmoid)', '',
            '| Score interval | Oracle sentences | Non-oracle sentences |', '| --- | ---: | ---: |']
    for i in range(10):
        body.append(f'| [{i/10:.1f}, {(i+1)/10:.1f}{"]" if i == 9 else ")"} | {train_stats["positive_histogram"][i]:,} | {train_stats["negative_histogram"][i]:,} |')
    body += ['', 'Training distributions are in-sample and cannot estimate generalization or calibration. Threshold selection uses only raw validation macro ROUGE-1, not training min/max or cleaned scores. Validation already selected the checkpoint and many experiments; test results were previously viewed. Results are exploratory, single seed. Lower LEAD-2 frequency alone is not quality improvement. No settings are adjusted using test scores.',
             'Cleanup removes only the anchored publisher/Jakarta prefix from selected source sentence 0, retaining original text if removal would empty it; references and selected indices are unchanged.',
             'All saved label indices are zero-based. Histogram bins are left-closed/right-open, except the final bin includes 1.0.', '']
    (OUTPUT / 'report.md').write_text('\n'.join(body), encoding='utf-8')
    marker = '<!-- E024-ORACLE-THRESHOLD:BEGIN -->'
    doc = ROOT / 'EXPERIMENTS.md'
    require(marker not in doc.read_text(encoding='utf-8'), 'Existing experiment section preserved')
    with doc.open('a', encoding='utf-8') as stream:
        stream.write('\n\n' + marker + '\n## E024 oracle-score threshold decoding\n\n' +
                     f'Training labels: generated greedy ROUGE-1 oracle (maximum two). Training count mean: {train_stats["mean_oracle_sentences"]:.6f}; threshold {best:.1f} selected using raw validation ROUGE-1. No retraining.\n\n' +
                     '\n'.join(table) + '\n\nSingle-seed exploratory comparison; validation and test have previously been viewed. ' +
                     '[Report and training-score distribution](runs/E024/oracle-threshold-study/report.md).\n' +
                     '<!-- E024-ORACLE-THRESHOLD:END -->\n')
    require(all(sha256(ROOT / p) == digest for p, digest in inputs.items()), 'Protected input changed')
    write(OUTPUT / 'completion.json', {'status': 'completed', 'threshold': best,
          'completed_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic() - started,
          'inputs_sha256': inputs, 'test_input_identity_sha256': identity_hash.hexdigest(),
          'outputs_sha256': {str(p.relative_to(OUTPUT)): sha256(p) for p in OUTPUT.iterdir() if p.is_file()},
          'summary': table, 'training_statistics': train_stats})
    print('\n'.join(body[:17]), flush=True)
    print('COMPLETE:', OUTPUT, flush=True)


if __name__ == '__main__':
    main()
