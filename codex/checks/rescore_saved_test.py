"""Independently rescore saved sentence indices against canonical test references."""
import argparse
import hashlib
import json
from pathlib import Path

from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    read = lambda name: json.loads((run / name).read_text(encoding='utf-8'))
    manifest, saved = read('split_manifest.json'), read('test_metrics.json')
    predictions = [json.loads(line) for line in (run / 'test_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [row['id'] for row in predictions] == manifest['test']
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    totals = {key: 0.0 for key in ('rouge1_f1', 'rouge2_f1', 'rougeL_f1')}
    source = ROOT / 'data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical/test'
    for number, row in enumerate(predictions, 1):
        article = json.loads((source / (row['id'] + '.json')).read_text(encoding='utf-8-sig'))
        sentences = [' '.join(tokens) for tokens in article['clean_article']]
        indices = row['selected_sentences']
        assert indices == sorted(set(indices)) and 0 < len(indices) <= 2
        assert all(type(i) is int and 0 <= i < len(sentences) for i in indices)
        summary = ' '.join(sentences[i] for i in indices)
        reference = ' '.join(' '.join(tokens) for tokens in article['clean_summary'])
        assert summary == row['summary']
        for name, score in scorer.score(reference, summary).items():
            key = name + '_f1'
            assert abs(score.fmeasure - row[key]) < 1e-12
            totals[key] += score.fmeasure
        if number % 2000 == 0:
            print(f'RESCORE {number:,}/{len(predictions):,}', flush=True)
    verified = {key: value / len(predictions) for key, value in totals.items()}
    assert saved['metrics']['documents'] == len(predictions) == 10972
    assert all(abs(verified[key] - saved['metrics'][key]) < 1e-12 for key in totals)
    result = {'status': 'verified', 'documents': len(predictions), 'metrics': verified,
              'method': 'Independent ROUGE from saved sentence indices and canonical clean_summary',
              'predictions_sha256': hashlib.sha256((run / 'test_predictions.jsonl').read_bytes()).hexdigest()}
    (run / 'test_rouge_verified.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
