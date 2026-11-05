"""Evaluate a frozen Colab checkpoint locally, with its saved selection protocol."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import time
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/liputan6'))


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--download-manifest', type=Path, help='Optional Drive download provenance (historical Colab runs)')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    run = args.run.resolve()
    for name in ('test_metrics.json', 'test_predictions.jsonl', 'test_evaluation.json'):
        if (run / name).exists():
            raise FileExistsError(f'Preserving existing evaluation: {run / name}')
    started = time.monotonic()
    downloads = json.loads(args.download_manifest.read_text(encoding='utf-8-sig')) if args.download_manifest else []
    provenance = []
    for row in downloads:
        path = run / row['name']
        assert path.stat().st_size == row['bytes'], path
        provenance.append(dict(name=row['name'], drive_id=row['id'], bytes=row['bytes'], sha256=sha256(path)))
    read = lambda name: json.loads((run / name).read_text(encoding='utf-8'))
    config, summary, manifest, history = [read(name) for name in
        ('config.json', 'training_summary.json', 'split_manifest.json', 'history.json')]
    experiment = summary['experiment']
    assert experiment in ('E019', 'E024') and summary['status'] == 'completed'
    lock_manifest = root / 'datasets/locks/liputan6_train_116663/split_manifest.json'
    if experiment == 'E024':
        from lock_training_dataset import load_locked_train_ids
        load_locked_train_ids(manifest_path=run / 'split_manifest.json')
    assert len(history) == summary['epochs'] == 10
    checkpoint_hash = sha256(run / 'best.pt')
    checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    assert checkpoint['config'] == config
    assert checkpoint['epoch'] == summary['best_epoch'] == max(history, key=lambda r: r['rouge1_f1'])['epoch']
    assert checkpoint['dev_metrics'] == summary['dev_metrics']
    assert config['selection'] == {'top_k': 2, 'block_trigrams': True}
    assert config['graph_policy']['method'] == 'stored-smatch'
    assert config['position_encoding']['dim'] == 16
    assert config['architecture'] == 'residual-gcn-concat-layernorm-v1'
    assert hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == config['split_manifest_sha256']
    assert not set(manifest['test']) & (set(manifest['train']) | set(manifest['dev']))
    nb = read('train_gcn.source.ipynb')
    cells = {c['id']: ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}
    scope = {'__name__': '__local_frozen_evaluation__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
    for name in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
        exec(compile(cells[name], f'frozen-source#{name}', 'exec'), scope)
    data_root = root / 'data/liputan6'
    scope.update(OUTPUT=run, SOURCE_ROOT=data_root / 'source/Liputan6/liputan6/liputan6_data/canonical',
                 ADJACENCY_ROOT=data_root / 'adjacency_matrices',
                 FEATURE_PATHS={'test': data_root / 'features/test.pt'},
                 ORACLE_SETTINGS=config['oracle'], RAW_INPUT_DIM=768, POSITION_DIM=16, INPUT_DIM=784,
                 FROZEN_RUN=root / 'runs/E019/s42')
    cache_config = json.loads((scope['FROZEN_RUN'] / 'config.json').read_text())
    assert cache_config['oracle'] == config['oracle']
    scope['random'].seed(config['training']['seed'])
    scope['np'].random.seed(config['training']['seed'])
    torch.manual_seed(config['training']['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['training']['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    assert manifest['test'] == scope['canonical_ids']('test')
    assert len(manifest['test']) == 10972
    model = scope['model_from_config'](config).to(scope['DEVICE'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    assert sum(p.numel() for p in model.parameters()) == summary['parameters'] == 534273
    assert all(torch.isfinite(p).all() for p in model.parameters())
    dev_predictions = [json.loads(line) for line in (run / 'dev_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['id'] for r in dev_predictions] == manifest['dev']
    if downloads:
        scope['atomic_json'](run / 'download_provenance.json', {
            'experiment': experiment, 'files': provenance,
            'verification': 'File sizes/hashes, strict finite checkpoint, best dev epoch, saved config/metrics, split hash and prediction IDs'})
    protected = {name: sha256(run / name) for name in ('best.pt', 'config.json', 'training_summary.json', 'history.json', 'split_manifest.json')}
    input_files = [scope['FEATURE_PATHS']['test'], scope['ADJACENCY_ROOT'] / 'test.npz']
    input_hashes = {str(path): sha256(path) for path in input_files}
    print(f'Verified {experiment} epoch {checkpoint["epoch"]}; {scope["DEVICE"]}; top-2 + trigram blocking; no training', flush=True)
    test = scope['load_split']('test', manifest['test'])
    weight = torch.tensor(config['training']['effective_pos_weight'], device=scope['DEVICE'])
    metrics, predictions = scope['evaluate'](model, test, scope['DEVICE'], weight, **config['selection'])
    assert [r['id'] for r in predictions] == manifest['test']
    assert all(0 < len(r['selected_sentences']) <= 2 for r in predictions)
    assert sha256(run / 'best.pt') == checkpoint_hash
    assert all(sha256(run / name) == value for name, value in protected.items())
    assert all(sha256(Path(path)) == value for path, value in input_hashes.items())
    scope['atomic_jsonl'](run / 'test_predictions.jsonl', predictions)
    scope['atomic_json'](run / 'test_metrics.json', {'checkpoint_epoch': checkpoint['epoch'], 'metrics': metrics})
    scope['atomic_json'](run / 'test_evaluation.json', {
        'status': 'completed', 'experiment': experiment, 'checkpoint_sha256': checkpoint_hash,
        'checkpoint_epoch': checkpoint['epoch'], 'selection': config['selection'],
        'documents': len(predictions), 'platform': 'local', 'device': str(scope['DEVICE']),
        'packages': {name: scope['version'](name) for name in config['packages']},
        'checkpoint_selection': 'best dev ROUGE-1; no test selection or training',
        'test_evaluated': True, 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds': time.monotonic()-started,
        'seed': config['training']['seed'], 'runner_sha256': sha256(Path(__file__)),
        'consumed_manifest_sha256': sha256(run / 'split_manifest.json'),
        'locked_manifest_sha256': sha256(lock_manifest) if experiment == 'E024' else None,
        'input_file_sha256': input_hashes,
        'input_identity': json.loads((run / 'test_input_identity.json').read_text()),
        'protected_training_artifact_sha256': protected,
        'device_name': torch.cuda.get_device_name() if str(scope['DEVICE']).startswith('cuda') else 'CPU'})
    print(json.dumps(metrics, indent=2), flush=True)
    print(f'LOCAL {experiment} TEST EVALUATION COMPLETED', flush=True)


if __name__ == '__main__':
    main()
