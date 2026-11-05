"""Sequential E041-E055 launcher. Results live on Drive; no incomplete-run retries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from contextlib import contextmanager

IDS = [f'E{i:03d}' for i in range(41, 56)]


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
    read = lambda name: json.loads((output / name).read_text())
    summary, config, history = read('training_summary.json'), read('config.json'), read('history.json')
    assert summary['status'] == 'completed' and summary['experiment'] == experiment
    assert summary['test_evaluated'] is False and summary['epochs'] == 10
    assert [row['epoch'] for row in history] == list(range(1, 11))
    assert f'{experiment} TRAINING COMPLETED' in (output / 'training.log').read_text()
    challenger = config['study']['candidate'] if experiment == 'E040' else None
    assert config['study'] == settings(experiment, challenger)
    assert read('split_manifest.json') == json.loads((reference / 'split_manifest.json').read_text())
    assert config['execution']['bundle_manifest_sha256'] == digest(bundle / 'bundle_manifest.json')
    checkpoint = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
    assert checkpoint['config'] == config
    assert checkpoint['epoch'] == summary['best_epoch']
    assert checkpoint['dev_metrics'] == summary['dev_metrics']
    assert abs(max(row['rouge1_f1'] for row in history) - summary['dev_metrics']['rouge1_f1']) < 1e-12
    assert all(torch.isfinite(t).all() for t in checkpoint['state_dict'].values())
    nb = json.loads((output / 'train_gcn.source.ipynb').read_text())
    cells = {c['id']: ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}
    scope = {'__name__': 'validation', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
    for cell in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
        exec(compile(cells[cell], cell, 'exec'), scope)
    install_model(scope)
    scope['model_from_config'](config).load_state_dict(checkpoint['state_dict'], strict=True)
    predictions = sum(1 for _ in (output / 'dev_predictions.jsonl').open(encoding='utf-8'))
    assert predictions == 10972
    resources = read('training_resources.json')
    return dict(experiment=experiment, best_epoch=summary['best_epoch'],
                **{k: 100 * summary['dev_metrics'][k] for k in ('rouge1_f1', 'rouge2_f1', 'rougeL_f1')},
                parameters=summary['parameters'], elapsed_seconds=read('execution_timing.json')['worker_total_seconds'],
                peak_gpu_bytes=resources['peak_allocated_bytes'])


def run(bundle, output, reference):
    # Runtime-local OS lock is released even if the notebook disconnects/kills us.
    lock_path = Path(tempfile.gettempdir()) / ('amr-study-' + hashlib.sha256(str(output.resolve()).encode()).hexdigest() + '.lock')
    with exclusive_lock(lock_path):
        output.mkdir(parents=True, exist_ok=True)
        results = []
        for experiment in IDS:
            folder = output / experiment
            receipt = folder / 'completion_receipt.json'
            try:
                if folder.exists():
                    if not receipt.exists():
                        raise RuntimeError(f'Incomplete/existing run preserved: {folder}. Resolve it explicitly before continuing.')
                    record = json.loads(receipt.read_text())
                    for name, sha in record['files'].items():
                        assert digest(folder / name) == sha, f'Changed output: {name}'
                    for name in ('train_colab_followups.py', 'gcn_study_variants.py'):
                        assert digest(folder / name) == digest(Path(__file__).with_name(name)), 'Notebook source differs from completed run'
                    result = validate(folder, experiment, bundle, reference)
                    print(f'SKIP verified completed {experiment}', flush=True)
                else:
                    folder.mkdir()
                    save(folder / 'launch.json', {'experiment': experiment, 'initialization': 'from scratch', 'test_evaluated': False})
                    command = [sys.executable, '-u', str(Path(__file__).with_name('train_colab_followups.py')),
                               '--bundle', str(bundle), '--output', str(folder), '--experiment', experiment,
                               '--platform', 'Colab', '--reference-run', str(reference)]
                    print(f'START {experiment}: {folder}', flush=True)
                    with (folder / 'launcher.log').open('w', encoding='utf-8') as log:
                        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                        try:
                            for line in process.stdout:
                                log.write(line); log.flush()
                                if any(s in line for s in ('Ready:', 'Verifying/loading', 'rouge1_f1', 'COMPLETED', 'Traceback', 'Error')):
                                    print(line.rstrip(), flush=True)
                            code = process.wait()
                        except BaseException:
                            process.terminate()
                            try:
                                process.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                process.kill(); process.wait()
                            raise
                    if code:
                        raise RuntimeError(f'{experiment} failed, exit {code}. See {folder}/launcher.log')
                    result = validate(folder, experiment, bundle, reference)
                    save(receipt, {'files': {p.name: digest(p) for p in folder.iterdir() if p.is_file()}, 'result': result})
                results.append(result)
                save(output / 'RESULTS.json', results)
                lines = ['| Experiment | R1 | R2 | RL | Best epoch | Parameters | Minutes |', '|---|---:|---:|---:|---:|---:|---:|']
                for r in results:
                    lines.append(f"| {r['experiment']} | {r['rouge1_f1']:.4f} | {r['rouge2_f1']:.4f} | {r['rougeL_f1']:.4f} | {r['best_epoch']} | {r['parameters']} | {r['elapsed_seconds']/60:.1f} |")
                (output / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
                save(output / 'queue_status.json', {'status': 'running', 'completed': [r['experiment'] for r in results]})
            except BaseException as error:
                save(output / 'queue_status.json', {'status': 'stopped', 'experiment': experiment, 'error': repr(error)})
                raise
        save(output / 'queue_status.json', {'status': 'completed', 'completed': IDS})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('bundle', 'output', 'reference'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.bundle, args.output, args.reference)
