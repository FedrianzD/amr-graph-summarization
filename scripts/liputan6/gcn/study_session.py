"""Local E037-E055 study session: load verified CPU graphs once, train isolated models by notebook cell.

Also holds the helpers the session and notebook use (lock, digest, atomic save, completed-run validation).
"""
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402

project_layout.add_script_dirs()
from project_layout import run_file  # noqa: E402
from train_gcn import main as train  # noqa: E402


@contextmanager
def exclusive_lock(path):
    with path.open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.write(b'0'); lock.flush(); lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, path)


def validate(output, experiment, bundle, reference):
    import torch
    from gcn_study_variants import install_model, settings
    read = lambda name: json.loads(run_file(output, name).read_text())
    summary, config, history = read('training_summary.json'), read('config.json'), read('history.json')
    assert summary['status'] == 'completed' and summary['experiment'] == experiment
    assert summary['test_evaluated'] is False and summary['epochs'] == 10
    assert [row['epoch'] for row in history] == list(range(1, 11))
    assert f'{experiment} TRAINING COMPLETED' in (run_file(output, 'training.log')).read_text()
    challenger = config['study']['candidate'] if experiment == 'E040' else None
    assert config['study'] == settings(experiment, challenger)
    assert read('split_manifest.json') == json.loads((run_file(reference, 'split_manifest.json')).read_text())
    assert config['execution']['bundle_manifest_sha256'] == digest(bundle / 'bundle_manifest.json')
    checkpoint = torch.load(run_file(output, 'best.pt'), map_location='cpu', weights_only=True)
    assert checkpoint['config'] == config
    assert checkpoint['epoch'] == summary['best_epoch']
    assert checkpoint['dev_metrics'] == summary['dev_metrics']
    assert abs(max(row['rouge1_f1'] for row in history) - summary['dev_metrics']['rouge1_f1']) < 1e-12
    assert all(torch.isfinite(t).all() for t in checkpoint['state_dict'].values())
    nb = json.loads((run_file(output, 'train_gcn.source.ipynb')).read_text())
    cells = {c['id']: ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}
    scope = {'__name__': 'validation', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
    for cell in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
        exec(compile(cells[cell], cell, 'exec'), scope)
    install_model(scope)
    scope['model_from_config'](config).load_state_dict(checkpoint['state_dict'], strict=True)
    predictions = sum(1 for _ in (run_file(output, 'dev_predictions.jsonl')).open(encoding='utf-8'))
    assert predictions == 10972
    resources = read('training_resources.json')
    return dict(experiment=experiment, best_epoch=summary['best_epoch'],
                **{k: 100 * summary['dev_metrics'][k] for k in ('rouge1_f1', 'rouge2_f1', 'rougeL_f1')},
                parameters=summary['parameters'], elapsed_seconds=read('execution_timing.json')['worker_total_seconds'],
                peak_gpu_bytes=resources['peak_allocated_bytes'])


class StudySession:
    def __init__(self, bundle, output, reference, historical, platform='local'):
        if platform != 'local':
            raise ValueError(f'Unsupported platform: {platform}')
        self.platform = platform
        self.bundle, self.output = Path(bundle), Path(output)
        self.reference, self.historical = Path(reference), Path(historical)
        self.output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.output, prefix='.shared-load-') as temporary:
            self.data = train(self.arguments('E039', Path(temporary)), load_only=True)
        print('Shared train/dev data loaded once; models start from scratch.')

    def arguments(self, experiment, folder):
        args = ['--bundle', str(self.bundle), '--output', str(folder),
                '--experiment', experiment, '--reference-run', str(self.reference),
                '--platform', self.platform]
        if experiment == 'E040':
            args += ['--challenger-record', str(self.output / 'frozen_challenger.json')]
        return args

    def freeze_challenger(self):
        path = self.output / 'frozen_challenger.json'
        candidates = json.loads(self.historical.read_text())
        for experiment in ('E037', 'E038'):
            folder = self.output / experiment
            self.verify_completed(experiment, folder)
            candidates[experiment] = json.loads((run_file(folder, 'training_summary.json')).read_text())
        best = None
        for experiment in (f'E{i:03d}' for i in range(30, 39)):
            row = candidates[experiment]
            if (best is None or row['dev_metrics']['rouge1_f1'] > best['dev_metrics']['rouge1_f1'] + 1e-12
                    or (abs(row['dev_metrics']['rouge1_f1'] - best['dev_metrics']['rouge1_f1']) <= 1e-12
                        and (row['parameters'], experiment) < (best['parameters'], best['experiment']))):
                best = row
        record = dict(challenger=best['experiment'], frozen_before_replication=True, candidates=candidates)
        if path.exists():
            assert json.loads(path.read_text()) == record, 'Frozen challenger changed'
        else:
            if any((self.output / e).exists() for e in ('E039', 'E040')):
                raise RuntimeError('Cannot select a challenger after replication started')
            save(path, record)
        return record

    def verify_completed(self, experiment, folder):
        receipt = folder / 'completion_receipt.json'
        if not receipt.is_file():
            raise RuntimeError(f'Incomplete/existing run preserved: {folder}')
        record = json.loads(receipt.read_text())
        for name, sha in record['files'].items():
            assert digest(run_file(folder, name)) == sha, f'Changed output: {name}'
        for name in ('train_gcn.py', 'gcn_study_variants.py'):
            assert digest(run_file(folder, name)) == digest(Path(__file__).with_name(name)), 'Source drift'
        return validate(folder, experiment, self.bundle, self.reference)

    def run(self, experiment):
        if experiment not in [f'E{i:03d}' for i in range(37, 56)]:
            raise ValueError(experiment)
        with exclusive_lock(self.output / 'study.lock'):
            if experiment in ('E039', 'E040'):
                self.freeze_challenger()
            folder = self.output / experiment
            try:
                if folder.exists():
                    result = self.verify_completed(experiment, folder)
                    print('SKIP verified completed', experiment)
                else:
                    folder.mkdir()
                    save(folder / 'launch.json', dict(experiment=experiment, initialization='from scratch', test_evaluated=False))
                    try:
                        train(self.arguments(experiment, folder), shared_examples=self.data)
                    finally:
                        gc.collect()
                        torch.cuda.empty_cache()
                    result = validate(folder, experiment, self.bundle, self.reference)
                    save(folder / 'completion_receipt.json', dict(
                        files={name: digest(p) for name, p in project_layout.run_files(folder).items()}, result=result))
                results_path = self.output / 'RESULTS.json'
                results = json.loads(results_path.read_text()) if results_path.exists() else []
                results = [r for r in results if r['experiment'] != experiment] + [result]
                results.sort(key=lambda r: r['experiment'])
                save(results_path, results)
                lines = ['| Experiment | R1 | R2 | RL | Best epoch | Minutes |',
                         '|---|---:|---:|---:|---:|---:|']
                for row in results:
                    lines.append(f"| {row['experiment']} | {row['rouge1_f1']:.4f} | "
                                 f"{row['rouge2_f1']:.4f} | {row['rougeL_f1']:.4f} | "
                                 f"{row['best_epoch']} | {row['elapsed_seconds']/60:.1f} |")
                (self.output / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
                save(self.output / 'queue_status.json', dict(status='ready', completed=[r['experiment'] for r in results]))
                return result
            except BaseException as error:
                save(self.output / 'queue_status.json', dict(status='stopped', experiment=experiment, error=repr(error)))
                raise
