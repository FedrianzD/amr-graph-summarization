"""E024 TF-IDF decoding + sigmoid threshold (bin 0.1), selected on dev, applied once to test.

No training. Reuses saved E024 logits from the oracle-threshold study (verified
against the original E024 selections) and the frozen paper-style selector:
8-55 whitespace tokens, TF-IDF cosine > 0.5 to the selected summary rejects,
cap 2. New rule: the best eligible sentence is always kept; a second sentence
is accepted only if sigmoid(logit) >= threshold. Threshold 0.0 equals the
existing paper-style pilot.
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'runs/E024/oracle-threshold-study'
RUN = ROOT / 'runs/E024/smatch-s42'
OUTPUT = ROOT / 'artifacts/E024/decoding-pilots/e024_tfidf_threshold'
GRID = [i / 10 for i in range(11)]
ROUGE = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
KEYS = ('rouge1', 'rouge2', 'rougeL')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sigmoid(x):
    return float(np.exp(-np.logaddexp(0, -x)))


class Doc:
    def __init__(self, sentences, logits):
        self.sentences, self.logits = sentences, logits
        self.vectorizer = TfidfVectorizer()
        try:
            self.vectors = self.vectorizer.fit_transform(sentences)
        except ValueError as error:
            if 'empty vocabulary' not in str(error):
                raise
            self.vectors = None
        self.ranked = sorted(range(len(sentences)), key=lambda i: (-logits[i], i))

    def select(self, threshold):
        chosen = []
        for i in self.ranked:
            if len(chosen) == 2:
                break
            if not 8 <= len(self.sentences[i].split()) <= 55:
                continue
            if chosen:
                if sigmoid(self.logits[i]) < threshold:
                    continue
                if self.vectors is not None:
                    summary = ' '.join(self.sentences[j] for j in sorted(chosen))
                    if float(cosine_similarity(self.vectors[i], self.vectorizer.transform([summary]))[0, 0]) > .5:
                        continue
            chosen.append(i)
        return sorted(chosen)


def load(split):
    path = STUDY / f'{split}-predictions.jsonl.gz'
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream], sha256(path)


def evaluate(rows, thresholds, split):
    saved = {r['id']: r for r in map(json.loads, (RUN / f'{split}_predictions.jsonl').read_text(encoding='utf-8').splitlines())}
    totals = {t: np.zeros(3) for t in thresholds}
    counts = {t: np.zeros(3) for t in thresholds}  # docs with 0/1/2 sentences
    words = {t: 0 for t in thresholds}
    selections = {t: [] for t in thresholds}
    for n, row in enumerate(rows, 1):
        doc = Doc(row['sentences'], row['logits'])
        assert row['baseline_selected'] == saved[row['id']]['selected_sentences'], f"E024 selection mismatch {row['id']}"
        cache = {}
        for t in thresholds:
            sel = tuple(doc.select(t))
            if sel not in cache:
                text = ' '.join(doc.sentences[i] for i in sel)
                score = ROUGE.score(row['reference'], text)
                cache[sel] = (np.array([score[k].fmeasure for k in KEYS]), len(text.split()))
            totals[t] += cache[sel][0]
            words[t] += cache[sel][1]
            counts[t][len(sel)] += 1
            selections[t].append(list(sel))
        if n % 2000 == 0:
            print(f'{split} {n:,}', flush=True)
    N = len(rows)
    return ({t: {'rouge1_f1': totals[t][0] / N, 'rouge2_f1': totals[t][1] / N, 'rougeL_f1': totals[t][2] / N,
                 'mean_words': words[t] / N, 'docs_with_0_1_2_sentences': counts[t].astype(int).tolist(),
                 'mean_sentences': float((counts[t] * [0, 1, 2]).sum() / N)} for t in thresholds}, selections)


def main():
    assert not OUTPUT.exists(), f'Preserve existing output: {OUTPUT}'
    OUTPUT.mkdir(parents=True)
    manifest = json.loads((RUN / 'split_manifest.json').read_text(encoding='utf-8'))
    dev, dev_sha = load('dev')
    assert [r['id'] for r in dev] == manifest['dev'] and len(dev) == 10972
    dev_res, _ = evaluate(dev, GRID, 'dev')
    # Reproduce the frozen paper-style pilot (threshold 0.0 must equal it).
    pilot = json.loads((ROOT / 'artifacts/E024/decoding-pilots/e024_paper_selector_dev/summary.json').read_text(encoding='utf-8'))['metrics']['paper_style']
    assert all(abs(dev_res[0.0][k + '_f1'] - pilot[k + '_f1']) < 1e-9 for k in KEYS), 'Threshold 0.0 != paper pilot'
    best = max(GRID, key=lambda t: (round(dev_res[t]['rouge1_f1'], 12), -t))  # ties -> smallest
    lock = {'threshold': best, 'criterion': 'highest dev macro ROUGE-1 F1; ties choose smallest threshold',
            'grid': GRID, 'dev_results': {str(t): v for t, v in dev_res.items()},
            'dev_logits_sha256': dev_sha, 'test_evaluated': False}
    (OUTPUT / 'threshold_locked.json').write_text(json.dumps(lock, indent=2), encoding='utf-8')
    print('LOCKED threshold', best, flush=True)

    test, test_sha = load('test')
    assert [r['id'] for r in test] == manifest['test'] and len(test) == 10972
    test_grid = sorted({0.0, best})
    test_res, test_sel = evaluate(test, test_grid, 'test')
    pilot_t = json.loads((ROOT / 'artifacts/E024/decoding-pilots/e024_paper_selector_test/summary.json').read_text(encoding='utf-8'))['metrics']['paper_style']
    assert all(abs(test_res[0.0][k + '_f1'] - pilot_t[k + '_f1']) < 1e-9 for k in KEYS), 'Test threshold 0.0 != paper pilot'
    result = {'status': 'completed', 'threshold': best, 'dev': {str(t): v for t, v in dev_res.items()},
              'test': {str(t): v for t, v in test_res.items()}, 'dev_logits_sha256': dev_sha,
              'test_logits_sha256': test_sha, 'manifest_sha256': sha256(RUN / 'split_manifest.json'),
              'checkpoint_sha256': sha256(RUN / 'best.pt'), 'test_sweep': False}
    (OUTPUT / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (OUTPUT / 'source.py').write_bytes(Path(__file__).read_bytes())
    with gzip.open(OUTPUT / 'test_selections.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for i, row in enumerate(test):
            stream.write(json.dumps({'id': row['id'], **{str(t): test_sel[t][i] for t in test_grid}}) + '\n')
    print(f"{'thr':>5} {'R1':>8} {'R2':>8} {'RL':>8} {'sent':>6} {'words':>6}")
    for split, res in (('dev', dev_res), ('test', test_res)):
        for t, v in res.items():
            print(f"{split} {t:.1f} {100*v['rouge1_f1']:.4f} {100*v['rouge2_f1']:.4f} {100*v['rougeL_f1']:.4f} "
                  f"{v['mean_sentences']:.3f} {v['mean_words']:.2f}")


if __name__ == '__main__':
    main()
