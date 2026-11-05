"""Fixed-policy E024 test decoding and publisher-prefix cleanup; no tuning."""
import csv
import gzip
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'codex/audits'))
from postprocess_full_cohort_lead_bias import render

OUT = ROOT / 'runs/E024/decoding-test-cleanup'
PILOTS = ROOT / 'artifacts/E024/decoding-pilots'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(f'Preserve existing evidence: {OUT}')
    OUT.mkdir(parents=True)
    original = PILOTS / 'e024_smatch_selector_dev/source.py'
    text = original.read_text(encoding='utf-8')
    replacements = {
        "ROOT = Path(__file__).resolve().parents[2]": f'ROOT = Path({str(ROOT)!r})',
        "runs/e024-layernorm-all-amr-complete-lr1e-4-position16-s42": 'runs/E024/smatch-s42',
        'artifacts/colab_full_amr_training': 'artifacts/E022/inputs',
        "dev_output = ROOT / f'artifacts/decoding_pilots/{prefix}_dev'":
            "dev_output = ROOT / f'artifacts/E024/decoding-pilots/{prefix}_dev'",
        "output = ROOT / f'artifacts/decoding_pilots/{prefix}_{split}'":
            "output = ROOT / 'runs/E024/decoding-test-cleanup/smatch-test'",
    }
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise ValueError(f'Unexpected frozen source: {old}')
        text = text.replace(old, new)
    adapted = OUT / 'adapted_selector.py'
    adapted.write_text(text, encoding='utf-8')
    scope = {'__name__': 'fixed_test_selector', '__file__': str(adapted)}
    exec(compile(text, str(adapted), 'exec'), scope)
    sys.argv = [str(adapted), '--split', 'test', '--redundancy', 'smatch']
    scope['main']()

    manifest_path = ROOT / 'runs/E024/smatch-s42/split_manifest.json'
    manifest = read(manifest_path)
    lock = read(ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json')
    assert all(manifest[s] == lock[s] for s in ('train', 'dev', 'test'))
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    keys = ['rouge1', 'rouge2', 'rougeL']
    rows, protected = [], {str(original.relative_to(ROOT)): sha(original),
                             str(manifest_path.relative_to(ROOT)): sha(manifest_path)}
    for label, folder, method in [
        ('TF-IDF', PILOTS / 'e024_paper_selector_test', 'paper_style'),
        ('SMATCH', OUT / 'smatch-test', 'smatch_style'),
    ]:
        prediction_path = folder / 'predictions.jsonl'
        summary_path = folder / 'summary.json'
        protected[str(prediction_path.relative_to(ROOT))] = sha(prediction_path)
        protected[str(summary_path.relative_to(ROOT))] = sha(summary_path)
        summary = read(summary_path)
        raw_scores, clean_scores = [], []
        with prediction_path.open(encoding='utf-8') as stream, gzip.open(
                OUT / f'{label.lower()}-predictions.jsonl.gz', 'wt', encoding='utf-8') as target:
            for index, line in enumerate(stream):
                record = json.loads(line)
                assert record['id'] == manifest['test'][index]
                source = read(ROOT / 'data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical/test' / f"{record['id']}.json")
                sentences = [' '.join(tokens) for tokens in source['clean_article']]
                reference = ' '.join(' '.join(tokens) for tokens in source['clean_summary'])
                selection = record[method]['selected_sentences']
                raw = render(sentences, selection, False)
                cleaned = render(sentences, selection, True)
                assert raw == record[method]['summary']
                metrics = {}
                for variant, hypothesis, values in [('raw', raw, raw_scores), ('cleaned', cleaned, clean_scores)]:
                    result = scorer.score(reference, hypothesis)
                    scores = [result[k].fmeasure for k in keys]
                    assert np.isfinite(scores).all()
                    if variant == 'raw':
                        assert all(abs(scores[j] - record[method][k + '_f1']) < 1e-12 for j, k in enumerate(keys))
                    values.append(scores)
                    metrics[variant] = dict(zip(keys, scores))
                target.write(json.dumps({'id': record['id'], 'selected_sentences': selection,
                                         'raw': raw, 'cleaned': cleaned, 'metrics': metrics}, ensure_ascii=False) + '\n')
        assert len(raw_scores) == len(manifest['test']) == 10972
        raw_mean, clean_mean = np.mean(raw_scores, axis=0), np.mean(clean_scores, axis=0)
        assert all(abs(raw_mean[j] - summary['metrics'][method][k + '_f1']) < 1e-12 for j, k in enumerate(keys))
        np.savez_compressed(OUT / f'{label.lower()}-metrics.npz', raw=raw_scores, cleaned=clean_scores)
        rows.append({'decoder': label, 'documents': len(raw_scores),
                     **{f'{v}_{k}': float(m[j]) * 100 for v, m in [('raw', raw_mean), ('cleaned', clean_mean)] for j, k in enumerate(keys)}})
        print(label, rows[-1], flush=True)
    with (OUT / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = ['| Decoder | Raw R1 | Raw R2 | Raw RL | Cleaned R1 | Cleaned R2 | Cleaned RL |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        table.append('| ' + row['decoder'] + ' | ' + ' | '.join(f'{row[f"{v}_{k}"]:.4f}' for v in ('raw', 'cleaned') for k in keys) + ' |')
    report = '\n'.join(['# E024 fixed decoding: test raw and cleaned', '',
        '10,972 locked test documents; macro ROUGE F1 × 100; unchanged epoch-8 checkpoint.',
        'Policies frozen in the historical dev pilots. No tuning or retraining. Cleanup only strips the anchored publisher/Jakarta prefix from selected source sentence 0; references and selections unchanged.',
        'Test results have previously been viewed; these comparisons must not guide subsequent tuning. Length and redundancy filters both differ from the baseline, so their effects are not isolated.', '', *table, ''])
    (OUT / 'report.md').write_text(report, encoding='utf-8')
    doc = ROOT / 'EXPERIMENTS.md'
    with doc.open('a', encoding='utf-8') as stream:
        stream.write('\n\n## E024 fixed decoding — raw and cleaned test results\n\n' + '\n'.join(report.splitlines()[2:]) + '\n[Evidence and provenance](runs/E024/decoding-test-cleanup/completion.json).\n')
    assert all(sha(ROOT / path) == digest for path, digest in protected.items())
    receipt = {'status': 'completed', 'split': 'test', 'documents': 10972, 'results': rows,
               'inputs_sha256': protected, 'source_sha256': sha(Path(__file__)),
               'packages': {name: version(name) for name in ('numpy', 'rouge-score', 'torch', 'scikit-learn')},
               'outputs_sha256': {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()}}
    (OUT / 'completion.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(report, flush=True)


if __name__ == '__main__':
    main()
