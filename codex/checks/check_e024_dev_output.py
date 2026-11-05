"""Independent completed-output audit; run after the full dev generation finishes."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'runs/E024/indot5-dev-output'


def load_rows(name):
    with (OUTPUT / name).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def main():
    expected = json.loads((ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json').read_text())['dev']
    details = json.loads((OUTPUT / 'run_details.json').read_text())
    assert details['status'] == 'completed', 'Run has not completed'
    selections = load_rows('dev_selected_sentences.jsonl')
    graphs = load_rows('dev_amr_inputs.jsonl')
    outputs = load_rows('dev_generated_summaries.jsonl')
    flagged = load_rows('dev_overlength_inputs.jsonl')
    assert len(expected) == 10972
    for rows in [selections, graphs, outputs]:
        assert [r['id'] for r in rows] == expected, 'Coverage/order mismatch'
    assert [r['id'] for r in flagged] == [r['id'] for r in outputs if r['input_tokens'] > 512]
    totals = {output: Counter() for output in ['generated_summary', 'selected_sentences']}
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    for selected, graph, output in zip(selections, graphs, outputs):
        assert selected['selected_indices'] == graph['selected_indices'] == output['selected_indices']
        assert selected['selected_sentences'] == output['selected_sentences']
        assert selected['extractive_summary'] == output['extractive_summary'] == ' '.join(selected['selected_sentences'])
        assert selected['reference_summary'] == output['reference_summary']
        assert output['input_tokens'] == graph['input_tokens'] == selected['input_tokens']
        assert output['exceeds_512_tokens'] == graph['exceeds_512_tokens'] == selected['exceeds_512_tokens'] == (output['input_tokens'] > 512)
        for name, key in [('generated_summary', 'generated_summary'), ('selected_sentences', 'extractive_summary')]:
            scores = scorer.score(output['reference_summary'], output[key])
            for metric, value in scores.items():
                totals[name][metric] += value.fmeasure
                if name == 'generated_summary':
                    assert abs(output['rouge_f1'][metric] - value.fmeasure) < 1e-12
    reported = json.loads((OUTPUT / 'dev_rouge_f1.json').read_text())
    result = {'documents': len(outputs), 'over_512_documents': len(flagged), 'independent_macro_f1': {}}
    for name, total in totals.items():
        result['independent_macro_f1'][name] = {k: v / len(outputs) for k, v in total.items()}
        for metric, value in result['independent_macro_f1'][name].items():
            assert abs(reported[name][metric] - value) < 1e-12, 'Reported metric mismatch'
    for name, expected_hash in details['outputs_sha256'].items():
        assert hashlib.sha256((OUTPUT / name).read_bytes()).hexdigest() == expected_hash
    source = (OUTPUT / 'generation_source.py').read_bytes()
    assert hashlib.sha256(source).hexdigest() == details['generation_identity']['runner_sha256']
    assert abs(reported['selected_sentences']['rouge1'] - 0.34991606881087983) < 1e-12
    result['status'] = 'passed'
    (OUTPUT / 'output_verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
