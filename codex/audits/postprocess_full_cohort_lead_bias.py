"""Rescore fixed full-cohort summaries after conservative Jakarta-prefix removal.

conda run --name generate_amr python codex/audits/postprocess_full_cohort_lead_bias.py
No training, inference, sentence reselection, reference cleaning, or test use.
"""
import csv
import gzip
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'runs/full-cohort-lead-bias'
OUTPUT = STUDY / 'postprocessing-liputan6-jakarta'
SOURCE = ROOT / 'data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical/dev'
PREFIX = re.compile(r'^\s*Liputan6\s*\.\s*com\s*,\s*Jakarta\s*:\s*', re.IGNORECASE)
METRICS = [f'{name}_{part}' for name in ('rouge1', 'rouge2', 'rougeL') for part in ('precision', 'recall', 'f1')]
SCORER = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def csv_write(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def clean_sentence(text, source_index):
    if source_index != 0:
        return text
    stripped = PREFIX.sub('', text, count=1)
    return stripped if stripped.strip() else text


def render(sentences, selected, clean):
    return ' '.join(clean_sentence(sentences[i], i) if clean else sentences[i] for i in selected)


def paired_deltas(before, after, draws):
    require(before.shape == after.shape and before.shape[1] == len(METRICS), 'Metric shape mismatch')
    require(np.isfinite(before).all() and np.isfinite(after).all(), 'Nonfinite document scores')
    result = []
    delta = after - before
    for index, metric in enumerate(METRICS):
        samples = np.concatenate([delta[draws[start:start + 50], index].mean(axis=1)
                                  for start in range(0, len(draws), 50)])
        result.append({'metric': metric, 'delta': float(delta[:, index].mean()),
                       'low': float(np.quantile(samples, .025)), 'high': float(np.quantile(samples, .975)),
                       'replicates': len(draws), 'seed': 42})
    return result


def main():
    started = time.monotonic()
    completion = read(STUDY / 'completion.json')
    require(completion['status'] == 'completed', 'Original study is not complete')
    require(sha256(STUDY / 'checksums.json') == completion['checksums_sha256'], 'Original checksum receipt changed')
    protected = read(STUDY / 'checksums.json')
    protected['completion.json'] = sha256(STUDY / 'completion.json')
    protected['checksums.json'] = sha256(STUDY / 'checksums.json')
    for name, expected in protected.items():
        require(sha256(STUDY / name) == expected, f'Original artifact changed: {name}')
    require(not OUTPUT.exists(), 'Preserving existing postprocessing output; choose a separate experiment for another rule')
    protocol = read(STUDY / 'protocol.json')
    require(version('rouge-score') == protocol['packages']['rouge-score'], 'ROUGE version drift')
    manifest = read(STUDY / 'split_manifest.json')
    locked = read(ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json')
    require(all(manifest[s] == locked[s] for s in ('train', 'dev', 'test')), 'Cohort lock mismatch')
    labels = read(STUDY / 'provided_labels.json')['splits']['dev']
    documents = []
    for ordinal, doc_id in enumerate(manifest['dev'], 1):
        raw = (SOURCE / f'{doc_id}.json').read_bytes()
        require(hashlib.sha256(raw).hexdigest() == labels[doc_id]['source_sha256'], f'Canonical source changed: {doc_id}')
        source = json.loads(raw.decode('utf-8-sig'))
        documents.append({'id': doc_id, 'sentences': [' '.join(tokens) for tokens in source['clean_article']],
                          'reference': ' '.join(' '.join(tokens) for tokens in source['clean_summary'])})
        if ordinal % 3000 == 0 or ordinal == len(manifest['dev']):
            print(f'SOURCE {ordinal}/{len(manifest["dev"])} verified', flush=True)
    require(len(documents) == 10972, 'Expected full locked validation cohort')
    OUTPUT.mkdir()
    shutil.copy2(Path(__file__), OUTPUT / 'postprocess.source.py')
    write(OUTPUT / 'provenance.json', {'parent_completion_sha256': protected['completion.json'],
          'parent_checksums_sha256': protected['checksums.json'], 'parent_protocol_sha256': sha256(STUDY / 'protocol.json'),
          'runner_sha256': sha256(__file__), 'prefix_regex': PREFIX.pattern, 'case_insensitive': True,
          'rule': 'Only remove the exact publisher/Jakarta prefix at the start of selected source sentence zero; retain prefix-only sentences unchanged.',
          'references_unchanged': True, 'sentence_selections_unchanged': True, 'logits_unchanged': True,
          'new_training': False, 'new_inference': False, 'test_evaluated': False, 'documents': len(documents),
          'source_fingerprints': 'Parent provided_labels.json: splits.dev[id].source_sha256',
          'packages': {name: version(name) for name in ('numpy', 'rouge-score')},
          'bootstrap': {'replicates': 2000, 'seed': 42, 'unit': 'paired documents', 'interval': 'percentile 95%'}})
    summaries, intervals = [], []
    cache = {}
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(documents), size=(2000, len(documents)))
    for name in completion['configurations']:
        with gzip.open(STUDY / name / 'predictions_logits.jsonl.gz', 'rt', encoding='utf-8') as stream:
            original = [json.loads(line) for line in stream]
        require([row['id'] for row in original] == manifest['dev'], f'Prediction order mismatch: {name}')
        before, after, lengths = [], [], []
        changed = 0
        with gzip.open(OUTPUT / f'{name}.jsonl.gz', 'wt', encoding='utf-8') as stream:
            for ordinal, (document, row) in enumerate(zip(documents, original)):
                selected = row['selected_sentences']
                require(selected == sorted(set(selected)) and 1 <= len(selected) <= 2 and
                        all(type(i) is int and 0 <= i < len(document['sentences']) for i in selected), 'Invalid saved selection')
                raw_summary = render(document['sentences'], selected, False)
                require(raw_summary == row['summary'], f'Raw summary mismatch: {name}/{document["id"]}')
                cleaned = render(document['sentences'], selected, True)
                vectors = []
                for text in (raw_summary, cleaned):
                    key = ordinal, text
                    if key not in cache:
                        scores = SCORER.score(document['reference'], text)
                        cache[key] = np.array([value for rouge in ('rouge1', 'rouge2', 'rougeL')
                                               for value in (scores[rouge].precision, scores[rouge].recall, scores[rouge].fmeasure)])
                    vectors.append(cache[key])
                raw_values, clean_values = vectors
                require(all(abs(raw_values[i] - row['metrics'][metric]) <= 1e-12 for i, metric in enumerate(METRICS)),
                        f'Original ROUGE reproduction failed: {name}/{document["id"]}')
                was_changed = raw_summary != cleaned
                changed += was_changed
                before.append(raw_values)
                after.append(clean_values)
                lengths.append([len(raw_summary.split()), len(cleaned.split())])
                stream.write(json.dumps({'id': document['id'], 'selected_sentences': selected,
                    'raw_summary': raw_summary, 'cleaned_summary': cleaned, 'changed': was_changed,
                    'raw_metrics': dict(zip(METRICS, raw_values.tolist())),
                    'cleaned_metrics': dict(zip(METRICS, clean_values.tolist()))}, ensure_ascii=False, allow_nan=False) + '\n')
        before, after = np.stack(before), np.stack(after)
        np.savez_compressed(OUTPUT / f'{name}.npz', raw=before, cleaned=after)
        for index, (variant, matrix) in enumerate((('raw', before), ('cleaned', after))):
            summaries.append({'configuration': name, 'text': variant, 'documents': len(documents),
                'changed_documents': changed, 'changed_fraction': changed / len(documents),
                'mean_whitespace_tokens': float(np.mean(lengths, axis=0)[index]),
                **dict(zip(METRICS, matrix.mean(axis=0).tolist()))})
        intervals += [dict(configuration=name, **row) for row in paired_deltas(before, after, draws)]
        print(f'RESCORE {name}: changed={changed}/{len(documents)}; R1 {100*before[:,2].mean():.4f} -> {100*after[:,2].mean():.4f}', flush=True)
    csv_write(OUTPUT / 'metrics.csv', summaries)
    csv_write(OUTPUT / 'paired_bootstrap.csv', intervals)
    lines = ['# Removing the Liputan6 / Jakarta opening prefix', '',
             'Full locked validation cohort: 10,972 articles. No training or inference. Sentence selections, logits, references and labels remain unchanged.', '',
             'The fixed rule removes only the publisher/Jakarta prefix at the start of selected source sentence 1. Other cities, later sentences and substantive Jakarta mentions are preserved. Prefix-only sentences are retained to avoid empty output.', '',
             '| Configuration | Changed docs | Raw R1 F1 | Clean R1 F1 | Delta [95% CI] | Clean R2 F1 | Clean RL F1 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name in completion['configurations']:
        raw = next(row for row in summaries if row['configuration'] == name and row['text'] == 'raw')
        clean = next(row for row in summaries if row['configuration'] == name and row['text'] == 'cleaned')
        delta = next(row for row in intervals if row['configuration'] == name and row['metric'] == 'rouge1_f1')
        lines.append(f'| {name} | {clean["changed_documents"]} | {100*raw["rouge1_f1"]:.4f} | {100*clean["rouge1_f1"]:.4f} | {100*delta["delta"]:+.4f} [{100*delta["low"]:+.4f}, {100*delta["high"]:+.4f}] | {100*clean["rouge2_f1"]:.4f} | {100*clean["rougeL_f1"]:.4f} |')
    lines += ['', '## ROUGE-1 precision and recall', '',
              '| Configuration | Raw precision | Clean precision | Raw recall | Clean recall |',
              '|---|---:|---:|---:|---:|']
    for name in completion['configurations']:
        raw, clean = [next(row for row in summaries if row['configuration'] == name and row['text'] == variant) for variant in ('raw', 'cleaned')]
        lines.append('| ' + name + ' | ' + ' | '.join(f'{100*v:.4f}' for v in (raw['rouge1_precision'], clean['rouge1_precision'], raw['rouge1_recall'], clean['rouge1_recall'])) + ' |')
    lines += ['', 'Scores in these tables use 0–100; CSV ROUGE/rate metrics use 0–1, while counts and lengths retain raw units. All scores are document-macro averages.', '',
              'Bootstrap intervals use 2,000 paired document samples, seed 42. This is a post-hoc exploratory comparison on validation data already used to select checkpoints. It does not establish improvement on an untouched test or across training seeds.',
              'Sentence-selection precision/recall/F1, exact-set accuracy and LEAD-2 selection frequency cannot change: this experiment changes text rendering only. Original study artifacts remain unchanged.', '',
              'metrics.csv reports ROUGE-1/2/L precision, recall and F1 before and after cleanup; paired_bootstrap.csv contains their paired differences. Compressed JSONL files retain both versions for every document.']
    (OUTPUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    for filename, expected in protected.items():
        require(sha256(STUDY / filename) == expected, f'Original result changed during rescoring: {filename}')
    require(sha256(ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json') == protocol['locked_manifest_sha256'], 'Authoritative lock changed')
    write(OUTPUT / 'checksums.json', {p.name: sha256(p) for p in OUTPUT.iterdir() if p.is_file() and p.name != 'checksums.json'})
    write(OUTPUT / 'completion.json', {'status': 'completed', 'documents': len(documents), 'configurations': completion['configurations'],
          'elapsed_seconds': time.monotonic() - started, 'original_results_unchanged': True, 'raw_rouge_tolerance': 1e-12,
          'checksums_sha256': sha256(OUTPUT / 'checksums.json'), 'test_evaluated': False})
    begin, end = '<!-- LIPUTAN6-POSTPROCESS:BEGIN -->', '<!-- LIPUTAN6-POSTPROCESS:END -->'
    main_path = ROOT / 'EXPERIMENTS.md'
    text = main_path.read_text(encoding='utf-8')
    require(begin not in text and end not in text, 'Preserving existing postprocessing report section')
    block = [begin, '', '## Full-cohort saved-summary boilerplate removal', '',
             '[Postprocessing report](runs/full-cohort-lead-bias/postprocessing-liputan6-jakarta/report.md). No training, inference, sentence reselection or reference cleaning. All 10,972 validation articles; exploratory post-hoc results.', '',
             *lines[6:8 + len(completion['configurations'])], '',
             'Sentence-selection metrics and LEAD-2 frequency are unchanged. Only a publisher/Jakarta prefix at the beginning of selected source sentence 1 is removed. CSVs include all ROUGE precision/recall/F1 scores and paired bootstrap intervals.', '', end]
    main_path.write_text(text + '\n\n' + '\n'.join(block) + '\n', encoding='utf-8')
    print('POSTPROCESSING COMPLETE; EXPERIMENTS.md updated', flush=True)


if __name__ == '__main__':
    main()
