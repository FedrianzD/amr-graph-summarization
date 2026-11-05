"""Full-cohort learned-position/dropout follow-up; preserves the completed study.

conda run --no-capture-output --name generate_amr python codex/experiments/full_cohort_position_followup.py
"""
from __future__ import annotations
import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'codex/experiments'))
sys.path.insert(0, str(ROOT / 'codex/audits'))
import full_cohort_lead_bias as base
import postprocess_full_cohort_lead_bias as cleaner

read, write, sha256, require = base.read, base.write, base.sha256, base.require
STUDY = base.OUTPUT
OUTPUT = STUDY / 'position-followup'
E027 = ROOT / 'runs/E027/s42'
VARIANTS = {'E059-learned-late-position': ['E059', 'learned-late'],
            'E060-position-dropout30': ['E060', 'dropout30']}
COMPARATORS = {'E027-learned-early': 'E024-baseline',
               'E059-learned-late-position': 'E057-late-position',
               'E060-position-dropout30': 'E024-baseline'}


def sinusoidal(count):
    require(type(count) is int and count > 0, 'Invalid training position table size')
    values = torch.zeros(count, 16, dtype=torch.float32)
    positions = torch.arange(count, dtype=torch.float32).unsqueeze(1)
    frequency = torch.exp(torch.arange(0, 16, 2, dtype=torch.float32) * -(math.log(10000.) / 16))
    values[:, 0::2] = torch.sin(positions * frequency)
    values[:, 1::2] = torch.cos(positions * frequency)
    return values


class PositionScorer(base.Scorer):
    def __init__(self, mode, count):
        require(mode in ('learned-early', 'learned-late', 'dropout30'), 'Unknown position intervention')
        super().__init__('late' if mode == 'learned-late' else 'early')
        self.position_mode = mode
        if mode.startswith('learned'):
            # Analytic initialization consumes no additional random numbers.
            self.position_embedding = nn.Embedding.from_pretrained(sinusoidal(count), freeze=False)

    def forward(self, data):
        require(data.x.ndim == 2 and data.x.shape[1] == 784, 'Expected raw768 plus position16')
        raw, position = data.x[:, :768], data.x[:, 768:]
        if self.position_mode.startswith('learned'):
            indices = getattr(data, 'sentence_position', None)
            require(indices is not None and indices.dtype == torch.long and indices.shape == (data.num_nodes,), 'Missing sentence positions')
            require(not bool((indices < 0).any()), 'Negative sentence position')
            position = self.position_embedding(indices.clamp_max(self.position_embedding.num_embeddings - 1))
        elif self.training:
            membership = getattr(data, 'batch', None)
            if membership is None:
                membership = torch.zeros(data.num_nodes, dtype=torch.long, device=raw.device)
            keep = (torch.rand(int(membership.max()) + 1, device=raw.device) >= .3).to(raw.dtype)
            position = position * keep[membership, None]
        augmented = copy.copy(data)
        augmented.x = torch.cat([raw, position], dim=1)
        return super().forward(augmented)


def protect_existing():
    protected = {}
    for folder in (STUDY, cleaner.OUTPUT):
        done = read(folder / 'completion.json')
        require(done['status'] == 'completed', f'Incomplete parent results: {folder}')
        require(sha256(folder / 'checksums.json') == done['checksums_sha256'], 'Parent checksum receipt changed')
        for name, expected in read(folder / 'checksums.json').items():
            require(sha256(folder / name) == expected, f'Changed parent artifact: {folder / name}')
            protected[str(folder / name)] = expected
        for name in ('completion.json', 'checksums.json'):
            protected[str(folder / name)] = sha256(folder / name)
    for folder, names in ((E027, ('best.pt', 'config.json', 'history.json', 'training_summary.json', 'split_manifest.json', 'dev_predictions.jsonl')),
                          (base.REFERENCE, ('best.pt', 'config.json', 'training_summary.json', 'history.json', 'dev_predictions.jsonl'))):
        for name in names:
            protected[str(folder / name)] = sha256(folder / name)
    protected[str(ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json')] = sha256(ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json')
    return protected


def verify_e027(reference, manifest):
    config, summary = read(E027 / 'config.json'), read(E027 / 'training_summary.json')
    require(read(E027 / 'split_manifest.json') == manifest, 'E027 cohort differs')
    for key in ('training', 'selection', 'oracle', 'graph_policy', 'model', 'train_documents', 'hidden_normalization', 'document_context'):
        require(config[key] == reference[key], f'E027 is not the intended position-only comparison: {key}')
    require(config['position_encoding']['method'] == 'learned-absolute' and config['position_encoding']['dim'] == 16, 'E027 position method differs')
    require(config['position_encoding']['overflow'] == 'clamp-to-final-training-bucket', 'E027 overflow differs')
    checkpoint = torch.load(E027 / 'best.pt', map_location='cpu', weights_only=True)
    require(checkpoint['config'] == config and checkpoint['epoch'] == summary['best_epoch'] and checkpoint['dev_metrics'] == summary['dev_metrics'], 'E027 checkpoint metadata mismatch')
    require(summary['status'] == 'completed' and summary['epochs'] == 10, 'E027 training incomplete')
    require([r['epoch'] for r in read(E027 / 'history.json')] == list(range(1, 11)), 'E027 history incomplete')
    model = PositionScorer('learned-early', config['position_encoding']['num_embeddings'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return config


def prepare():
    base.load_locked_train_ids(manifest_path=base.BUNDLE / 'split_manifest.json')
    parent_protocol = read(STUDY / 'protocol.json')
    for filename, expected in parent_protocol['sources'].items():
        require(sha256(ROOT / filename) == expected, f'Original implementation changed: {filename}')
    require(sha256(cleaner.__file__) == read(cleaner.OUTPUT / 'provenance.json')['runner_sha256'],
            'Cleanup implementation differs from the saved comparator')
    reference = base.verify_reference(base.REFERENCE)
    manifest = read(base.BUNDLE / 'split_manifest.json')
    e027 = verify_e027(reference, manifest)
    require(sha256(base.BUNDLE / 'bundle_manifest.json') == reference['execution']['bundle_manifest_sha256'], 'Bundle changed since E024')
    protected = protect_existing()
    sources = {str(p.relative_to(ROOT)): sha256(p) for p in
               (Path(__file__), Path(base.__file__), Path(cleaner.__file__), Path(base.backend.__file__),
                base.BUNDLE / 'train_gcn.source.ipynb', base.REFERENCE / 'executed_training.py')}
    protocol = {'study': 'full-cohort-position-followup', 'variants': VARIANTS, 'reuse': 'E027-learned-early',
                'comparators': COMPARATORS, 'seed': 42, 'epochs': 10, 'sources': sources,
                'dependency_snapshots': {
                    'base_study': str((STUDY / 'study.source.py').relative_to(ROOT)),
                    'cleanup': str((cleaner.OUTPUT / 'postprocess.source.py').relative_to(ROOT)),
                    'input_loader': str((STUDY / 'loader.source.py').relative_to(ROOT))},
                'consumed_manifest_sha256': sha256(base.BUNDLE / 'split_manifest.json'),
                'bundle_manifest_sha256': sha256(base.BUNDLE / 'bundle_manifest.json'),
                'protected_existing': protected, 'parent_provided_labels_sha256': sha256(STUDY / 'provided_labels.json'),
                'packages': {p: version(p) for p in ('torch', 'torch-geometric', 'numpy', 'rouge-score')},
                'device': torch.cuda.get_device_name(), 'cpu_threads': torch.get_num_threads(),
                'position_dropout': {'probability': .3, 'unit': 'whole document position block', 'rescale_kept': False, 'eval': 0},
                'learned_initialization': 'sinusoidal16; trainable jointly from first optimizer update',
                'table_size': 'maximum sentence count in training only; clamp overflow at evaluation',
                'test_evaluated': False, 'gate_used': False,
                'interpretation': 'Single-seed exploratory full validation; checkpoint selection on this same validation cohort.'}
    require(protocol['packages'] == parent_protocol['packages'], 'Package versions differ from the saved comparator study')
    if (OUTPUT / 'protocol.json').exists():
        require(read(OUTPUT / 'protocol.json') == protocol, 'Follow-up implementation or original artifacts changed')
    else:
        require(not OUTPUT.exists(), 'Existing unrecognized follow-up folder is preserved')
        OUTPUT.mkdir()
        write(OUTPUT / 'protocol.json', protocol)
        shutil.copy2(Path(__file__), OUTPUT / 'followup.source.py')
        shutil.copy2(base.BUNDLE / 'split_manifest.json', OUTPUT / 'split_manifest.json')
    data = base.backend.main(['--bundle', str(base.BUNDLE), '--output', str(OUTPUT / 'input-verification'),
                            '--experiment', 'E030', '--platform', 'local', '--reference-run', str(base.REFERENCE)], load_only=True)['examples']
    labels = read(STUDY / 'provided_labels.json')
    for split in ('train', 'dev'):
        require([e['id'] for e in data[split]] == manifest[split], 'Loaded document order changed')
        def verify(example):
            raw = (base.SOURCE / split / f'{example["id"]}.json').read_bytes()
            require(hashlib.sha256(raw).hexdigest() == labels['splits'][split][example['id']]['source_sha256'], f'Source changed: {example["id"]}')
            source = json.loads(raw.decode('utf-8-sig'))
            require([' '.join(t) for t in source['clean_article']] == example['sentences'] and
                    ' '.join(' '.join(t) for t in source['clean_summary']) == example['reference'], 'Source/tensor alignment changed')
            base.require_finite(example['graph'].x, 'features')
            base.require_finite(example['graph'].edge_weight, 'edges')
            require(bool((example['graph'].edge_weight >= 0).all()), 'Negative edge weight')
            return example['id']
        with ThreadPoolExecutor(max_workers=16) as pool:
            for count, doc in enumerate(pool.map(verify, data[split]), 1):
                data[split][count - 1]['graph'].sentence_position = torch.arange(len(data[split][count - 1]['sentences']), dtype=torch.long)
                if count % 20000 == 0 or count == len(data[split]):
                    print(f'VERIFY {split} {count}/{len(data[split])}', flush=True)
    count = max(e['graph'].num_nodes for e in data['train'])
    require(count == e027['position_encoding']['num_embeddings'], 'Historical E027 table differs from training-only sizing')
    positive = sum(len(e['gold']) for e in data['train'])
    negative = sum(e['graph'].num_nodes for e in data['train']) - positive
    require((positive, negative) == (reference['training']['positive_labels'], reference['training']['negative_labels']), 'Oracle targets changed')
    write(OUTPUT / 'position_table.json', {'num_embeddings': count, 'dim': 16, 'sizing_split': 'train',
           'dev_overflow_sentences': sum(max(0, e['graph'].num_nodes - count) for e in data['dev'])})
    return data, labels, reference, count, protocol


def train(name, spec, data, reference, count, scope):
    experiment, mode = spec
    path = OUTPUT / name
    protocol_sha = sha256(OUTPUT / 'protocol.json')
    if (path / 'summary.json').exists():
        summary = read(path / 'summary.json')
        require(summary['status'] == 'completed' and summary['protocol_sha256'] == protocol_sha, 'Saved run protocol differs')
        for filename, expected in summary['artifact_sha256'].items():
            require(sha256(path / filename) == expected, f'Saved artifact changed: {filename}')
        checkpoint = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
        require(checkpoint['config'] == read(path / 'config.json') and checkpoint['epoch'] == summary['best_epoch'] and checkpoint['dev_metrics'] == summary['dev_metrics'], 'Saved checkpoint metadata differs')
        require([h['epoch'] for h in read(path / 'history.json')] == list(range(1, 11)), 'Saved training incomplete')
        return
    require(not path.exists(), f'Incomplete run preserved for inspection: {path}')
    path.mkdir()
    config = copy.deepcopy(reference)
    injection = 'late' if mode == 'learned-late' else 'early'
    config['architecture'] = f'e024-{mode}-v1'
    config['model']['input_dim'] = 768 if injection == 'late' else 784
    config['document_context']['head_input_dim'] = 528 if injection == 'late' else 512
    config['position_encoding'] = dict(reference['position_encoding'], injection=injection,
        method='learned-absolute' if mode.startswith('learned') else 'sinusoidal',
        trainable=mode.startswith('learned'), training_document_dropout=.3 if mode == 'dropout30' else 0.,
        dropout_rescale_kept=False, evaluation_dropout=0.)
    if mode.startswith('learned'):
        config['position_encoding'].update(num_embeddings=count, initialization='sinusoidal16; joint backpropagation from first update',
                                           sizing='train only', overflow='clamp-to-final-training-bucket')
    config['features'] = str(base.BUNDLE)
    config['execution'] = {'experiment': experiment, 'parent': 'E057' if injection == 'late' else 'E024',
        'position_mode': mode, 'seed': 42, 'initialization': 'from scratch; no parent weights',
        'protocol_sha256': protocol_sha, 'consumed_manifest_sha256': sha256(OUTPUT / 'split_manifest.json'),
        'runner_sha256': sha256(__file__), 'test_evaluated': False, 'gate_used': False}
    write(path / 'config.json', config)
    base.seed_everything()
    local = dict(scope)
    local.update(config=config, model_from_config=lambda saved: PositionScorer(saved['execution']['position_mode'], count),
        OUTPUT=path, DEVICE='cuda', train=data['train'], validation=data['dev'],
        pos_weight=torch.tensor(reference['training']['effective_pos_weight'], dtype=torch.float32, device='cuda'),
        FROZEN_RUN=None, MODEL_VARIANT='layernorm', ARCHITECTURE=config['architecture'],
        EPOCHS=10, BATCH_SIZE=16, LEARNING_RATE=1e-4, WEIGHT_DECAY=0., GRADIENT_CLIP=1.,
        SEED=42, PATIENCE=0, TOP_K=2, TRIGRAM_BLOCKING=True, LOG_EVERY=1000,
        tqdm=lambda iterable, **kwargs: iterable)
    training = (base.REFERENCE / 'executed_training.py').read_text(encoding='utf-8')
    (path / 'executed_training.py').write_text(training, encoding='utf-8')
    start = time.monotonic()
    print(f'TRAIN START {name}: {len(data["train"])} training documents', flush=True)
    exec(compile(training, str(path / 'executed_training.py'), 'exec'), local)
    checkpoint = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
    model = PositionScorer(mode, count)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    for tensor in model.state_dict().values():
        base.require_finite(tensor, 'checkpoint')
    change = None
    if mode.startswith('learned'):
        change = float((model.position_embedding.weight.detach() - sinusoidal(count)).norm())
        require(change > 0, 'Position table was not trained')
    write(path / 'summary.json', {'status': 'completed', 'experiment': experiment, 'position_mode': mode,
        'epochs': len(local['history']), 'best_epoch': checkpoint['epoch'], 'dev_metrics': checkpoint['dev_metrics'],
        'parameters': sum(p.numel() for p in model.parameters()), 'position_table_change_l2': change,
        'protocol_sha256': protocol_sha, 'checkpoint_sha256': sha256(path / 'best.pt'),
        'artifact_sha256': {filename: sha256(path / filename) for filename in
            ('config.json', 'best.pt', 'history.json', 'dev_predictions.jsonl', 'executed_training.py')},
        'elapsed_seconds': time.monotonic() - start, 'test_evaluated': False})
    del local, checkpoint, model
    torch.cuda.empty_cache()
    print(f'TRAIN COMPLETE {name}', flush=True)


def evaluate(name, path, mode, data, labels, count, historical=False):
    folder = OUTPUT / name
    folder.mkdir(exist_ok=True)
    checkpoint = torch.load(path / 'best.pt', map_location='cuda', weights_only=True)
    model = PositionScorer(mode, count).cuda()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    previous = None
    if historical:
        previous = [json.loads(line) for line in (E027 / 'dev_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        require([r['id'] for r in previous] == [e['id'] for e in data['dev']], 'E027 historical prediction order differs')
    raw_rows, clean_rows, changed = [], [], 0
    with gzip.open(folder / 'predictions_logits.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for ordinal, (example, logits) in enumerate(zip(data['dev'], base.predict(model, data['dev']))):
            selected = base.select(logits, example['sentences'])
            raw, summary = base.vector(example, selected, labels['splits']['dev'][example['id']]['gold'])
            cleaned = cleaner.render(example['sentences'], selected, True)
            scores = base.SCORER.score(example['reference'], cleaned)
            clean = raw.copy()
            clean[:9] = [v for r in ('rouge1','rouge2','rougeL') for v in (scores[r].precision, scores[r].recall, scores[r].fmeasure)]
            if historical:
                expected = previous[ordinal]
                require(selected == expected['selected_sentences'] and summary == expected['summary'], f'E027 reproduction failed: {example["id"]}')
                require(all(abs(raw[base.METRICS.index(k)]-expected[k]) <= 1e-12 for k in ('rouge1_f1','rouge2_f1','rougeL_f1')), 'E027 per-document ROUGE differs')
            changed += cleaned != summary
            raw_rows.append(raw); clean_rows.append(clean)
            stream.write(json.dumps({'id': example['id'], 'selected_sentences': selected, 'logits': logits,
                'raw_summary': summary, 'cleaned_summary': cleaned,
                'raw_metrics': dict(zip(base.METRICS, raw.tolist())), 'cleaned_metrics': dict(zip(base.METRICS, clean.tolist()))}, ensure_ascii=False, allow_nan=False) + '\n')
            if (ordinal+1) % 3000 == 0 or ordinal+1 == len(data['dev']):
                print(f'EVALUATE {name}: {ordinal+1}/{len(data["dev"])}', flush=True)
    raw, clean = np.stack(raw_rows), np.stack(clean_rows)
    require(raw.shape == clean.shape == (10972, len(base.METRICS)) and np.isfinite(raw).all() and np.isfinite(clean).all(), 'Evaluation metrics incomplete/nonfinite')
    expected = read(path / ('training_summary.json' if historical else 'summary.json'))['dev_metrics']
    for key in ('rouge1_f1','rouge2_f1','rougeL_f1'):
        require(abs(raw[:,base.METRICS.index(key)].mean()-expected[key]) <= 1e-12, 'Saved-checkpoint ROUGE does not reproduce')
    np.save(folder / 'document_metrics_raw.npy', raw, allow_pickle=False)
    np.save(folder / 'document_metrics_cleaned.npy', clean, allow_pickle=False)
    write(folder / 'evaluation.json', {'documents': len(raw), 'checkpoint_path': str(path / 'best.pt'),
        'checkpoint_sha256': sha256(path / 'best.pt'), 'changed_documents': changed,
        'historical_reproduction': 'passed' if historical else None,
        'selection_unchanged_by_cleanup': True, 'test_evaluated': False})
    del model, checkpoint
    torch.cuda.empty_cache()
    return {'raw': raw, 'cleaned': clean}


def comparator_matrices(name):
    raw = np.load(STUDY / name / 'document_metrics.npy', allow_pickle=False)
    cleaned = raw.copy()
    with np.load(cleaner.OUTPUT / f'{name}.npz', allow_pickle=False) as saved:
        require(np.array_equal(saved['raw'], raw[:,:9]), 'Comparator raw metrics differ across studies')
        cleaned[:,:9] = saved['cleaned']
    return {'raw': raw, 'cleaned': cleaned}


def write_report(matrices, data, final):
    rows = []
    for name, versions in matrices.items():
        for text, matrix in versions.items():
            for group, mask in base.groups(data['dev']).items():
                if mask.any():
                    rows.append({'configuration': name, 'text': text, 'group': group, 'documents': int(mask.sum()), **base.aggregate(matrix, mask)})
    base.csv_write(OUTPUT / 'metrics.csv', rows)
    table = ['| Configuration | Raw R1 F1 | Clean R1 F1 | Clean R2 F1 | Clean RL F1 |', '|---|---:|---:|---:|---:|']
    for name, versions in matrices.items():
        raw, clean = versions['raw'].mean(axis=0), versions['cleaned'].mean(axis=0)
        table.append(f'| {name} | {100*raw[2]:.4f} | {100*clean[2]:.4f} | {100*clean[5]:.4f} | {100*clean[8]:.4f} |')
    lines = ['# Full-cohort trainable-position and dropout follow-up', '',
        f'Status: {"completed" if final else "in progress"}. Locked 116,663 train / 10,972 validation; seed 42. No gate, FLAG or test evaluation.', '', *table, '',
        'E027 is reused without retraining. E059 learns late position vectors jointly from sinusoidal initialization; compare against E057. E060 masks the entire fixed position block independently per document with probability 0.30 during training, without rescaling; compare against E024. At evaluation all positions are present.',
        'All selection metrics are document-macro except the separately stored historical training micro scores. Cleanup changes only the publisher/Jakarta prefix of selected source sentence 1; references, sentence choices and other text remain unchanged.',
        'ROUGE/rates use 0–1 in CSVs; this table uses 0–100. Counts retain raw units. Shared raw-validation checkpoint selection and one training seed make comparisons exploratory; changed model capacities are recorded in summaries.']
    if final:
        draws = np.random.default_rng(42).integers(0, 10972, size=(2000, 10972))
        intervals = []
        for name, comparator in COMPARATORS.items():
            for text in ('raw', 'cleaned'):
                delta = matrices[name][text] - matrices[comparator][text]
                for index, metric in enumerate(base.METRICS):
                    samples = np.concatenate([delta[draws[start:start+50],index].mean(axis=1) for start in range(0,2000,50)])
                    intervals.append({'configuration': name, 'comparator': comparator, 'text': text, 'metric': metric,
                        'delta': float(delta[:,index].mean()), 'low': float(np.quantile(samples,.025)), 'high': float(np.quantile(samples,.975)), 'replicates':2000, 'seed':42})
        base.csv_write(OUTPUT / 'paired_bootstrap.csv', intervals)
        lines += ['', '## Paired ROUGE-1 differences', '']
        for r in intervals:
            if r['metric']=='rouge1_f1':
                lines.append(f'- {r["configuration"]} minus {r["comparator"]}, {r["text"]}: {100*r["delta"]:+.4f} [{100*r["low"]:+.4f}, {100*r["high"]:+.4f}].')
    (OUTPUT / 'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    begin,end='<!-- POSITION-FOLLOWUP:BEGIN -->','<!-- POSITION-FOLLOWUP:END -->'
    main=ROOT/'EXPERIMENTS.md';content=main.read_text(encoding='utf-8')
    block='\n'.join([begin,'','## Full-cohort learned-position / dropout follow-up','',
        f'Status: {"completed" if final else "in progress"}. [Report](runs/full-cohort-lead-bias/position-followup/report.md).', '',*table,'',
        'Single seed, validation only; all configurations use the same locked cohort and decoder. E027 is reused, E059 compares with fixed late-position E057, and E060 compares with E024. Both raw and publisher-prefix-cleaned summaries are reported. No learned gate or FLAG run.', '',end])
    if begin in content:
        require(content.count(begin)==content.count(end)==1,'Malformed follow-up section')
        content=content[:content.index(begin)]+block+content[content.index(end)+len(end):]
    else:content+='\n\n'+block+'\n'
    main.write_text(content,encoding='utf-8')


def main():
    require(torch.cuda.is_available(),'CUDA GPU required')
    torch.set_num_threads(4)
    started=time.monotonic()
    data,labels,reference,count,protocol=prepare()
    scope=base.frozen_scope();scope['LOG_EVERY']=2000
    matrices={name:comparator_matrices(name) for name in ('E024-baseline','E057-late-position')}
    matrices['E027-learned-early']=evaluate('E027-learned-early',E027,'learned-early',data,labels,count,historical=True)
    write_report(matrices,data,False)
    for name,spec in VARIANTS.items():
        train(name,spec,data,reference,count,scope)
        matrices[name]=evaluate(name,OUTPUT/name,spec[1],data,labels,count)
        write_report(matrices,data,False)
    for filename,expected in protocol['protected_existing'].items():
        require(sha256(filename)==expected,f'Historical result changed: {filename}')
    write_report(matrices,data,True)
    write(OUTPUT/'checksums.json',{str(p.relative_to(OUTPUT)):sha256(p) for p in OUTPUT.rglob('*') if p.is_file() and p.name not in ('completion.json','checksums.json') and p.suffix!='.log'})
    write(OUTPUT/'completion.json',{'status':'completed','configurations':list(matrices),'documents':10972,
        'protocol_sha256':sha256(OUTPUT/'protocol.json'),'checksums_sha256':sha256(OUTPUT/'checksums.json'),
        'elapsed_seconds':time.monotonic()-started,'test_evaluated':False,'gate_used':False,
        'finished_utc':datetime.now(timezone.utc).isoformat(),'original_results_unchanged':True})
    print('POSITION FOLLOW-UP COMPLETE; EXPERIMENTS.md updated',flush=True)


if __name__=='__main__':main()
