"""Temporary E024 decoding comparison; test requires the frozen completed dev pilot."""
import argparse
import hashlib
import json
import io
import zipfile
from pathlib import Path
import sys
import time
from collections import Counter
from importlib.metadata import version

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/E024/smatch-s42'
BUNDLE = ROOT / 'artifacts/E022/inputs'
OUTPUT = ROOT / 'artifacts/E024/decoding-pilots/e024_paper_selector_dev'
sys.path.insert(0, str(ROOT / 'scripts/liputan6'))
from lock_training_dataset import load_locked_train_ids


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def paper_selection(logits, sentences, top_k=2):
    """8–55 whitespace tokens; reject cosine >0.5 to selected summary; cap2."""
    scores = logits.detach().cpu().tolist() if isinstance(logits, torch.Tensor) else list(logits)
    if len(scores) != len(sentences) or not all(np.isfinite(value) for value in scores):
        raise ValueError('Invalid sentence scores')
    vectorizer = TfidfVectorizer()
    try:
        vectors = vectorizer.fit_transform(sentences)
    except ValueError as error:
        if 'empty vocabulary' not in str(error):
            raise
        # An empty lexical vocabulary means all TF-IDF vectors would be zero.
        vectors = None
    ranked = sorted(range(len(sentences)), key=lambda i: (-scores[i], i))
    selected, decisions = [], []
    for index in ranked:
        if len(selected) == top_k:
            break
        words = len(sentences[index].split())
        if not 8 <= words <= 55:
            decisions.append({'index': index, 'status': 'length', 'words': words})
            continue
        similarity = 0.0
        if selected and vectors is not None:
            summary = ' '.join(sentences[i] for i in sorted(selected))
            similarity = float(cosine_similarity(vectors[index], vectorizer.transform([summary]))[0, 0])
        if similarity > .5:
            decisions.append({'index': index, 'status': 'redundant', 'words': words, 'similarity': similarity})
            continue
        selected.append(index)
        decisions.append({'index': index, 'status': 'selected', 'words': words, 'similarity': similarity})
    return sorted(selected), decisions


def smatch_selection(logits, sentences, adjacency, top_k=2):
    """Use maximum stored pairwise SMATCH to selected sentences; reject >0.5."""
    scores = logits.detach().cpu().tolist() if isinstance(logits, torch.Tensor) else list(logits)
    matrix = adjacency.detach().cpu().numpy() if isinstance(adjacency, torch.Tensor) else np.asarray(adjacency)
    n = len(sentences)
    if len(scores) != n or not np.isfinite(scores).all() or matrix.shape != (n,n):
        raise ValueError('Invalid SMATCH selector dimensions/scores')
    if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1+1e-5).any() or not np.allclose(matrix,matrix.T,atol=1e-5,rtol=0):
        raise ValueError('Invalid stored SMATCH weights')
    selected, decisions = [], []
    for index in sorted(range(n),key=lambda i:(-scores[i],i)):
        if len(selected) == top_k:
            break
        words = len(sentences[index].split())
        if not 8 <= words <= 55:
            decisions.append({'index':index,'status':'length','words':words})
            continue
        similarity = float(max(matrix[index,j] for j in selected)) if selected else 0.0
        if similarity > .5:
            decisions.append({'index':index,'status':'redundant','words':words,'similarity':similarity})
            continue
        selected.append(index)
        decisions.append({'index':index,'status':'selected','words':words,'similarity':similarity})
    return sorted(selected), decisions


def selector_checks():
    sentences = ['one two three four five six seven eight',
                 'one two three four five six seven eight',
                 'nine ten eleven twelve thirteen fourteen fifteen sixteen',
                 'too short', ' '.join(['long']*56)]
    selected, decisions = paper_selection([5,4,3,8,9], sentences)
    assert selected == [0,2]
    assert [row['status'] for row in decisions] == ['length','length','selected','redundant','selected']
    assert decisions[3]['similarity'] > .99
    assert paper_selection([1], ['too short'])[0] == []
    assert paper_selection([1], [' '.join(['word']*55)])[0] == [0]
    assert paper_selection([1], [' '.join(['word']*56)])[0] == []
    adjacency = np.zeros((5,5),dtype=np.float32)
    adjacency[0,1] = adjacency[1,0] = .6
    adjacency[0,2] = adjacency[2,0] = .5
    selected, decisions = smatch_selection([5,4,3,8,9],sentences,adjacency)
    assert selected == [0,2]  # Reject0.6, retain exactly0.5.
    assert [item['status'] for item in decisions] == ['length','length','selected','redundant','selected']
    assert smatch_selection([1],['too short'],np.zeros((1,1)))[0] == []
    print('PASS selector length boundaries, redundancy against summary, ranking and empty output', flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev','test'), default='dev')
    parser.add_argument('--redundancy', choices=('tfidf','smatch'), default='tfidf')
    args = parser.parse_args()
    split = args.split
    prefix = 'e024_paper_selector' if args.redundancy == 'tfidf' else 'e024_smatch_selector'
    candidate_name = 'paper_style' if args.redundancy == 'tfidf' else 'smatch_style'
    dev_output = ROOT / f'artifacts/E024/decoding-pilots/{prefix}_dev'
    output = ROOT / f'artifacts/E024/decoding-pilots/{prefix}_{split}'
    dev_pilot = read(dev_output / 'summary.json') if split == 'test' else None
    if dev_pilot:
        assert dev_pilot['status'] == 'completed' and dev_pilot['split'] == 'dev'
    selector_checks()
    if output.exists():
        raise FileExistsError(f'Existing temporary pilot preserved: {output}')
    load_locked_train_ids(manifest_path=RUN / 'split_manifest.json')
    manifest = read(RUN / 'split_manifest.json')
    assert all(read(BUNDLE / 'split_manifest.json')[s] == manifest[s] for s in ('train','dev','test'))
    protected = {name: digest(RUN / name) for name in ('best.pt','config.json','training_summary.json','history.json','split_manifest.json','dev_predictions.jsonl')}
    if split == 'test':
        for name in ('test_predictions.jsonl','test_metrics.json','test_evaluation.json'):
            protected[name] = digest(RUN / name)
        assert protected['best.pt'] == dev_pilot['checkpoint_sha256']
    config, summary = read(RUN / 'config.json'), read(RUN / 'training_summary.json')
    checkpoint = torch.load(RUN / 'best.pt', map_location='cpu', weights_only=True)
    assert summary['status'] == 'completed' and summary['best_epoch'] == checkpoint['epoch'] == 8
    assert checkpoint['config'] == config and checkpoint['dev_metrics'] == summary['dev_metrics']
    assert config['selection'] == {'top_k':2, 'block_trigrams':True}
    baseline_metrics = summary['dev_metrics'] if split == 'dev' else read(RUN/'test_metrics.json')['metrics']
    saved_predictions = [json.loads(line) for line in (RUN / f'{split}_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [row['id'] for row in saved_predictions] == manifest[split]
    saved = {row['id']: row for row in saved_predictions}
    nb = read(RUN / 'train_gcn.source.ipynb')
    cells = {cell['id']: ''.join(cell['source']) for cell in nb['cells'] if cell['cell_type'] == 'code'}
    scope = {'__name__':'temporary_decoding_pilot', 'EXPERIMENT_ID_OVERRIDE':'SMOKE'}
    for name in ('imports','configuration','data-helpers','model-evaluation'):
        exec(compile(cells[name], 'frozen-e024#'+name, 'exec'), scope)
    scope['random'].seed(42); np.random.seed(42); torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = scope['model_from_config'](config).to(scope['DEVICE']).eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    report = read(BUNDLE / 'bundle_manifest.json')
    examples, input_hashes = {}, {}
    if split == 'dev':
        for part in report['parts']:
            if part['split'] != 'dev':
                continue
            path = BUNDLE / part['name']
            sha = digest(path)
            assert path.stat().st_size == part['bytes'] and sha == part['sha256']
            input_hashes[path.name] = sha
            for row in torch.load(path, map_location='cpu', weights_only=True):
                assert row['id'] not in examples
                examples[row['id']] = row
    else:
        data = ROOT / 'data/liputan6'
        features_path, matrix_path = data/'features/test.pt', data/'adjacency_matrices/test.npz'
        for path in (features_path, matrix_path):
            input_hashes[path.name] = digest(path)
        original = read(RUN/'test_evaluation.json')
        assert input_hashes == {Path(path).name:sha for path,sha in original['input_file_sha256'].items()}
        wanted = set(manifest['test'])
        features = {}
        for row in torch.load(features_path, map_location='cpu', weights_only=True):
            doc_id = str(row['id'])
            if doc_id in wanted:
                assert doc_id not in features
                features[doc_id] = row['embeddings'].float().contiguous()
        assert set(features) == wanted
        identity_hash = hashlib.sha256()
        with zipfile.ZipFile(matrix_path) as archive:
            for number, doc_id in enumerate(manifest['test'],1):
                source_bytes = (data/'source/Liputan6/liputan6/liputan6_data/canonical/test'/f'{doc_id}.json').read_bytes()
                source = json.loads(source_bytes.decode('utf-8-sig'))
                raw = features.pop(doc_id)
                adjacency = np.load(io.BytesIO(archive.read(doc_id+'.npy')),allow_pickle=False).astype(np.float32)
                identity = {'id':doc_id,'shape':list(raw.shape),
                    'source':hashlib.sha256(source_bytes).hexdigest(),
                    'features':hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
                    'adjacency':hashlib.sha256(adjacency.tobytes()).hexdigest()}
                identity_hash.update(json.dumps(identity,sort_keys=True).encode())
                examples[doc_id] = {'sentences':[' '.join(tokens) for tokens in source['clean_article']],
                    'reference':' '.join(' '.join(tokens) for tokens in source['clean_summary']),
                    'embeddings':raw, 'adjacency':torch.from_numpy(adjacency)}
                if number % 2000 == 0:
                    print(f'LOAD locked test {number:,}/10,972',flush=True)
        assert identity_hash.hexdigest() == original['input_identity']['sha256']
    assert set(examples) == set(manifest[split]) and len(examples) == 10972
    output.mkdir(parents=True)
    (output / 'source.py').write_bytes(Path(__file__).read_bytes())
    (output / 'split_manifest.json').write_bytes((RUN / 'split_manifest.json').read_bytes())
    (output / 'train_gcn.source.ipynb').write_bytes((RUN / 'train_gcn.source.ipynb').read_bytes())
    started = time.monotonic()
    totals = {method: Counter() for method in ('baseline',candidate_name)}
    stats = {method: Counter() for method in totals}
    changed = rejected_length = rejected_redundant = 0
    predictions = []
    for number, doc_id in enumerate(manifest[split], 1):
        row = examples.pop(doc_id)
        sentences, reference, raw, adjacency = row['sentences'], row['reference'], row['embeddings'], row['adjacency']
        n = len(sentences)
        assert raw.shape == (n,768) and adjacency.shape == (n,n)
        assert torch.isfinite(raw).all() and torch.isfinite(adjacency).all()
        assert torch.allclose(adjacency, adjacency.T, atol=1e-5, rtol=0)
        edges = adjacency.nonzero().T.contiguous()
        graph = scope['Data'](x=torch.cat([raw,scope['make_position_encoding'](n,16)], -1),
            edge_index=edges, edge_weight=adjacency[edges[0],edges[1]])
        logits = model(graph.to(scope['DEVICE']))
        baseline = scope['select_sentences'](logits, sentences, **config['selection'])
        assert baseline == saved[doc_id]['selected_sentences'], f'Original selection not reproduced: {doc_id}'
        paper, decisions = (paper_selection(logits,sentences) if args.redundancy == 'tfidf'
                            else smatch_selection(logits,sentences,adjacency))
        rejected_length += sum(item['status']=='length' for item in decisions)
        rejected_redundant += sum(item['status']=='redundant' for item in decisions)
        changed += baseline != paper
        result = {'id':doc_id, 'decisions':decisions}
        for method, indices in [('baseline',baseline),(candidate_name,paper)]:
            text = ' '.join(sentences[i] for i in indices)
            metrics = {name+'_f1': score.fmeasure for name,score in scope['ROUGE'].score(reference,text).items()}
            if method == 'baseline':
                assert text == saved[doc_id]['summary']
                assert all(abs(value-saved[doc_id][key]) < 1e-12 for key,value in metrics.items())
            totals[method].update(metrics)
            stats[method][f'selected_{len(indices)}'] += 1
            stats[method]['words'] += len(text.split())
            stats[method]['sentences'] += len(indices)
            result[method] = {'selected_sentences':indices,'summary':text,**metrics}
        predictions.append(result)
        if number == 1 or number % 1000 == 0 or number == 10972:
            print(f'PILOT {split} {number:,}/10,972 | changed={changed:,} | elapsed={time.monotonic()-started:.0f}s', flush=True)
    results = {method:{key:value/10972 for key,value in values.items()} for method,values in totals.items()}
    assert all(abs(results['baseline'][key]-baseline_metrics[key]) < 1e-12 for key in results['baseline'])
    assert all(digest(RUN/name) == sha for name,sha in protected.items())
    outcome = {'status':'completed','temporary':True,'split':split,'documents':10972,'parent':'E024',
        'checkpoint_epoch':8,'checkpoint_sha256':protected['best.pt'],'test_evaluated':split=='test',
        'policy':{'ranking':'descending model logits; ties lower source index', 'word_count':'whitespace tokens',
            'min_words':8,'max_words':55,'tfidf_similarity_threshold':.5,'reject_comparison':'>',
            'tfidf_fit':'source sentences of each document only', 'tfidf_settings':str(TfidfVectorizer().get_params()),
            'redundancy_target':'concatenated currently selected sentences', 'top_k':2,'trigram_blocking':False,
            'word_budget':None, 'paper_excerpt_word_budget':'unspecified; keep E024 cap2 for this pilot'},
        'metrics':results,'difference_points':{key:100*(results[candidate_name][key]-results['baseline'][key]) for key in results['baseline']},
        'selection_statistics':{method:{**dict(values),'mean_words':values['words']/10972,
            'mean_sentences':values['sentences']/10972} for method,values in stats.items()},
        'changed_documents':changed,'rejected_length_candidates':rejected_length,'rejected_redundant_candidates':rejected_redundant,
        'elapsed_seconds':time.monotonic()-started,'input_sha256':input_hashes,'protected_e024_sha256':protected,
        'manifest_sha256':digest(RUN/'split_manifest.json'),'seed':42,'device':str(scope['DEVICE']),
        'packages':{name:version(name) for name in ('torch','torch-geometric','numpy','scikit-learn','scipy','rouge-score')}}
    if args.redundancy == 'smatch':
        for key in ('tfidf_fit','tfidf_settings','tfidf_similarity_threshold'):
            outcome['policy'].pop(key)
        outcome['policy'].update(smatch_similarity_threshold=.5,
            redundancy_target='maximum pairwise SMATCH to any selected sentence',
            smatch_source='unchanged stored document adjacency; no new graph parsing or pairwise SMATCH calculation')
    if dev_pilot:
        assert outcome['policy'] == dev_pilot['policy'], 'Test selector differs from frozen dev pilot'
        outcome['frozen_dev_pilot_sha256'] = digest(dev_output/'summary.json')
        outcome['test_input_identity_sha256'] = identity_hash.hexdigest()
    scope['atomic_jsonl'](output/'predictions.jsonl',predictions)
    scope['atomic_json'](output/'summary.json',outcome)
    lines = ['# Temporary E024 Paper-Style Sentence Selection', '',
        f'{split} evaluation; unchanged epoch8 checkpoint; no training or production configuration changes.', '',
        f'8–55 whitespace tokens; {args.redundancy} similarity >0.5 rejects redundancy; no trigram blocking. '
        'TF-IDF compares against selected summary text; SMATCH uses the maximum stored score to selected sentences. '
        'Keep E024 cap2 because the excerpt has no numerical word budget. '
        'This is an adaptation, not an exact reproduction of an unspecified paper budget/tokenizer.', '',
        f'| Selector | {split} R1 | {split} R2 | {split} RL | Mean sentences | Mean words |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method in ('baseline',candidate_name):
        lines.append('| '+method+' | '+' | '.join(f'{100*results[method][key]:.4f}' for key in ('rouge1_f1','rouge2_f1','rougeL_f1'))+
            f" | {outcome['selection_statistics'][method]['mean_sentences']:.3f} | {outcome['selection_statistics'][method]['mean_words']:.2f} |")
    lines += ['', f'Changed documents:{changed:,}/10,972. No eligible sentence:{stats[candidate_name]["selected_0"]:,}.',
        '', f'The baseline reproduces every saved E024 {split} selection and all three ROUGE metrics. '
        'Length filtering and redundancy policy both change; this comparison cannot attribute effects to one alone.', '']
    # Human-readable results are maintained in the main EXPERIMENTS.md.
    print('\n'.join(lines), flush=True)
    print(json.dumps(outcome,indent=2),flush=True)
    print(f'TEMPORARY {split.upper()} PILOT COMPLETED:',output,flush=True)


if __name__ == '__main__':
    main()
