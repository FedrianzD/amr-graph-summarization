"""One-shot sequential E030-E040 controller. A failed/partial launch is never retried."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
if not (ROOT / 'AGENTS.md').exists():
    ROOT = Path.cwd()  # frozen controller is stored under experiments/archive/E030/history/e030-e040-study-controller
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gcn_study_variants import CANDIDATES, IDS, install_model, parameter_count, settings
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402
project_layout.add_script_dirs()
from project_layout import run_file  # noqa: E402

REFERENCE = ROOT / 'experiments/E024/runs/smatch-s42'
BUNDLE = ROOT / 'datasets/bundles/liputan6_full_116663'
METRICS = ('rouge1_f1', 'rouge2_f1', 'rougeL_f1')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def lock(path):
    with path.open('a+b') as handle:
        handle.write(b'0')
        handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def run_path(experiment):
    return project_layout.experiment_dir(ROOT, experiment) / 'runs' / f's{123 if experiment in ("E039", "E040") else 42}'


def model_scope():
    scope = {'__name__': '__study_validation__', 'EXPERIMENT_ID_OVERRIDE': 'SMOKE'}
    for cell in read(BUNDLE / 'train_gcn.source.ipynb')['cells']:
        if cell['cell_type'] == 'code' and cell['id'] in ('imports', 'configuration', 'data-helpers', 'model-evaluation'):
            exec(compile(''.join(cell['source']), cell['id'], 'exec'), scope)
    return scope


def validate_config(config, experiment, challenger=None):
    expected = read(run_file(REFERENCE, 'config.json'))
    policy = settings(experiment, challenger)
    expected['study'] = policy
    expected['architecture'] = 'residual-gcn-concat-layernorm-study-v1'
    expected['model'].update(hidden=policy['hidden'], dropout=policy['dropout'])
    expected['document_context']['head_input_dim'] = policy['hidden'] * (3 if policy['scoring_inputs'] == 'h1-h2-projection' else 2)
    expected['training'].update(seed=policy['seed'], weight_decay=policy['weight_decay'])
    # These are execution provenance, not experimental settings.
    for key in ('execution', 'features', 'packages'):
        expected.pop(key)
    actual = {k: v for k, v in config.items() if k not in ('execution', 'features', 'packages')}
    if actual != expected:
        raise ValueError(f'{experiment} configuration differs from declared intervention')
    execution = config['execution']
    assert execution['experiment'] == experiment and execution['parent'] == 'E024'
    assert execution['test_evaluated'] is False
    assert execution['bundle_manifest_sha256'] == digest(BUNDLE / 'bundle_manifest.json')
    assert execution['reference_config_sha256'] == digest(run_file(REFERENCE, 'config.json'))
    return policy


def validate_completed(path, experiment, challenger=None, source_hashes=None, historical_sources=None):
    import torch
    summary, history, config = [read(run_file(path, file)) for file in ('training_summary.json', 'history.json', 'config.json')]
    assert summary['status'] == 'completed' and summary['experiment'] == experiment
    assert summary['epochs'] == len(history) == 10 and summary['test_evaluated'] is False
    assert [row['epoch'] for row in history] == list(range(1, 11))
    assert f'{experiment} TRAINING COMPLETED' in (run_file(path, 'training.log')).read_text(encoding='utf-8')
    assert read(run_file(path, 'split_manifest.json')) == read(BUNDLE / 'split_manifest.json')
    if experiment != 'E024':
        validate_config(config, experiment, challenger)
        if source_hashes:
            saved_source = run_file(path, 'train_colab_followups.py')
            if historical_sources is None:
                assert digest(saved_source) == source_hashes['train_colab_followups.py']
            else:
                assert experiment == 'E030', 'Line-ending recovery is restricted to completed E030'
                original = historical_sources / 'train_colab_followups.py'
                assert digest(original) == source_hashes['train_colab_followups.py']
                assert saved_source.read_text(encoding='utf-8') == original.read_text(encoding='utf-8'), 'Source content drift beyond line endings'
            assert digest(run_file(path, 'gcn_study_variants.py')) == source_hashes['gcn_study_variants.py']
    best = history[0]
    for row in history[1:]:
        if row['rouge1_f1'] > best['rouge1_f1'] + 1e-12:
            best = row
    assert best['epoch'] == summary['best_epoch']
    checkpoint = torch.load(run_file(path, 'best.pt'), map_location='cpu', weights_only=True)
    assert checkpoint['epoch'] == summary['best_epoch'] and checkpoint['config'] == config
    assert checkpoint['dev_metrics'] == summary['dev_metrics']
    for metric in METRICS:
        assert math.isfinite(summary['dev_metrics'][metric])
        assert abs(best[metric] - summary['dev_metrics'][metric]) < 1e-12
    assert all(torch.isfinite(tensor).all() for tensor in checkpoint['state_dict'].values())
    scope = model_scope()
    if experiment != 'E024':
        install_model(scope)
    model = scope['model_from_config'](config)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    assert sum(p.numel() for p in model.parameters()) == summary['parameters']
    if experiment != 'E024':
        assert summary['parameters'] == parameter_count(config)
        assert not (run_file(path, 'last.pt')).exists()
    resources, timing = read(run_file(path, 'training_resources.json')), read(run_file(path, 'execution_timing.json')) if (run_file(path, 'execution_timing.json')).exists() else {}
    return {'experiment': experiment, 'run': str(path.relative_to(ROOT)), 'best_epoch': summary['best_epoch'],
            'parameters': summary['parameters'], 'dev_metrics': summary['dev_metrics'],
            'training_dev_seconds': resources['elapsed_seconds'], 'worker_total_seconds': timing.get('worker_total_seconds'),
            'summary_sha256': digest(run_file(path, 'training_summary.json'))}


def choose_challenger(results):
    if set(results) != set(CANDIDATES):
        raise ValueError('All nine candidates must complete before selection')
    best = None
    for experiment in CANDIDATES:
        row = results[experiment]
        if best is None or row['dev_metrics']['rouge1_f1'] > best['dev_metrics']['rouge1_f1'] + 1e-12:
            best = row
        elif abs(row['dev_metrics']['rouge1_f1'] - best['dev_metrics']['rouge1_f1']) <= 1e-12:
            if (row['parameters'], experiment) < (best['parameters'], best['experiment']):
                best = row
    return best['experiment']


def paired_comparison(paths, manifest, resamples=2000, seed=20261013):
    import numpy as np
    arrays = []
    for path in paths:
        rows = [json.loads(line) for line in (run_file(path, 'dev_predictions.jsonl')).read_text(encoding='utf-8').splitlines()]
        assert [row['id'] for row in rows] == manifest['dev']
        values = np.array([[row[key] for key in METRICS] for row in rows])
        assert np.isfinite(values).all()
        summary = read(run_file(path, 'training_summary.json'))
        assert np.allclose(values.mean(0), [summary['dev_metrics'][key] for key in METRICS], atol=1e-12, rtol=0)
        arrays.append(values)
    seed42 = arrays[1] - arrays[0]
    seed123 = arrays[3] - arrays[2]
    differences = (seed42 + seed123) / 2
    rng = np.random.default_rng(seed)
    sampled = []
    for _ in range(resamples):
        indices = rng.integers(len(differences), size=len(differences))
        sampled.append(differences[indices].mean(0))
    bounds = np.quantile(np.asarray(sampled), [.025, .975], axis=0)
    return {'resamples': resamples, 'analysis_seed': seed, 'confidence': .95,
            'scope': 'paired document bootstrap of two-seed mean differences; conditional on these two training seeds',
            'metrics': {key: {'seed42_difference_x100': float(seed42[:, i].mean() * 100),
                              'seed123_difference_x100': float(seed123[:, i].mean() * 100),
                              'two_seed_mean_difference_x100': float(differences[:, i].mean() * 100),
                              'document_bootstrap_95_interval_x100': (bounds[:, i] * 100).tolist()}
                        for i, key in enumerate(METRICS)}}


def check_no_training():
    if os.name == 'nt':
        command = "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'train_gcn|train_colab_followups|run_gcn_experiments|train_gcn' } | Select-Object -ExpandProperty ProcessId"
        result = subprocess.run(['powershell', '-NoProfile', '-Command', command], capture_output=True, text=True, check=True)
        if result.stdout.strip():
            raise RuntimeError(f'Existing training process: {result.stdout.strip()}')
    else:
        raise RuntimeError('This controller is registered for local Windows execution')


def report(study, state):
    lines = ['# E030-E040 results', '', f'Status: {state["status"]}', '',
             '| Experiment | Best epoch | Dev R1 | Dev R2 | Dev RL | Parameters | Train/dev seconds | Worker seconds |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for experiment in ('E024',) + IDS:
        row = state['results'].get(experiment)
        if row:
            metrics = row['dev_metrics']
            lines.append(f'| {experiment} | {row["best_epoch"]} | ' + ' | '.join(f'{metrics[key]*100:.4f}' for key in METRICS) +
                         f' | {row["parameters"]} | {row["training_dev_seconds"]:.2f} | {row["worker_total_seconds"] if row["worker_total_seconds"] is not None else "unavailable"} |')
    if 'challenger' in state:
        lines += ['', f'Frozen challenger: {state["challenger"]}.']
    if 'comparison' in state:
        lines += ['', 'Paired comparison (differences in ROUGE points):', '', '```json', json.dumps(state['comparison'], indent=2), '```']
    rendered = '\n'.join(lines) + '\n'
    (study / 'RESULTS.md').write_text(rendered, encoding='utf-8')
    # Update only this study's reserved block; preserve unrelated experiment edits.
    document = ROOT / 'EXPERIMENTS.md'
    begin, end = '<!-- E030-E040:BEGIN -->', '<!-- E030-E040:END -->'
    if document.exists():
        content = document.read_text(encoding='utf-8')
        if content.count(begin) == content.count(end) == 1:
            left, tail = content.split(begin, 1)
            _, right = tail.split(end, 1)
            temporary = document.with_suffix('.md.e030.tmp')
            temporary.write_text(left + begin + '\n' + rendered + end + right, encoding='utf-8')
            os.replace(temporary, document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=Path('experiments/archive/E030/history/e030-e040-study-queue'))
    parser.add_argument('--sources', type=Path, required=True, help='Immutable source directory with source_manifest.json')
    parser.add_argument('--continue-after-e030', type=Path, help='Explicitly authorized recovery: original frozen sources for the completed E030 hash-check failure')
    parser.add_argument('--continue-after-cancel', type=Path, help='User-authorized restart of cancelled E032; previous recovery source directory')
    args = parser.parse_args()
    if args.continue_after_e030 and args.continue_after_cancel:
        parser.error('Choose one recovery mode')
    study = ROOT / args.study
    study.mkdir(parents=True, exist_ok=True)
    with lock(study / 'controller.lock'):
        state_path = study / 'queue_status.json'
        if args.continue_after_cancel:
            previous = read(state_path)
            assert previous['status'] == 'cancelled_by_user' and previous['interrupted_experiment'] == 'E032'
            assert previous['pending'] == list(IDS[2:])
            check_no_training()
            with (study / 'queue_status.before_e032_restart.json').open('x', encoding='utf-8') as handle:
                json.dump(previous, handle, indent=2)
        elif args.continue_after_e030:
            previous = read(state_path)
            assert previous['status'] == 'failed' and previous['active'] == 'E030'
            assert previous['error'] == 'AssertionError: '
            assert 'train_colab_followups.py' in (study / 'queue.stderr.log').read_text(encoding='utf-8')
            check_no_training()
            backup = study / 'queue_status.before_e031_recovery.json'
            with backup.open('x', encoding='utf-8') as handle:
                json.dump(previous, handle, indent=2)
        else:
            with state_path.open('x', encoding='utf-8') as reserved:
                reserved.write('{}\n')
        state = {'status': 'preflight', 'controller_pid': os.getpid(), 'started_at': now(),
                 'active': None, 'results': {}, 'pending': list(IDS), 'test_evaluation': False}
        write(state_path, state)
        try:
            source_hashes = read(args.sources / 'source_manifest.json')['files']
            for name, expected in source_hashes.items():
                assert digest(args.sources / name) == expected, f'Source drift: {name}'
            preflight = read(args.sources / 'gpu_preflight.json')
            assert preflight['status'] == 'passed'
            assert preflight['train_documents_scanned'] == 116663
            assert preflight['variants_sha256'] == source_hashes['gcn_study_variants.py']
            assert preflight['bundle_manifest_sha256'] == digest(BUNDLE / 'bundle_manifest.json')
            check_no_training()
            state['results']['E024'] = validate_completed(REFERENCE, 'E024')
            if args.continue_after_cancel:
                recovery_manifest = read(args.continue_after_cancel / 'source_manifest.json')
                original_sources = ROOT / recovery_manifest['historical_sources']
                original_hashes = read(original_sources / 'source_manifest.json')['files']
                for directory, hashes in ((original_sources, original_hashes), (args.continue_after_cancel, recovery_manifest['files'])):
                    for name, expected in hashes.items():
                        assert digest(directory / name) == expected, f'Historical source drift: {name}'
                state['results']['E030'] = validate_completed(run_path('E030'), 'E030', source_hashes=original_hashes,
                                                              historical_sources=original_sources)
                state['results']['E031'] = validate_completed(run_path('E031'), 'E031', source_hashes=recovery_manifest['files'])
                state['pending'] = list(IDS[2:])
                interrupted = run_path('E032')
                archive = interrupted.with_name(interrupted.name + '-interrupted-20261014')
                assert interrupted.resolve().parent == archive.resolve().parent == (ROOT / 'experiments/archive/E032/runs').resolve()
                assert not (run_file(interrupted, 'training_summary.json')).exists(), 'E032 completed; do not retrain'
                assert read(run_file(interrupted, 'launch_receipt.json'))['status'] == 'cancelled_by_user'
                assert not archive.exists(), 'Archive already exists; preserve and refuse duplicate recovery'
                interrupted.rename(archive)
                state['recovery'] = {'preserved_experiments': ['E030', 'E031'],
                    'interrupted_e032_archive': str(archive.relative_to(ROOT)),
                    'e032_initialization': 'from scratch; incomplete attempt preserved; no optimizer/RNG resume',
                    'authorized': True}
                write(state_path, state)
                report(study, state)
                print(f'{now()} PRESERVED E030/E031; archived interrupted E032; restarting E032 from scratch', flush=True)
            if args.continue_after_e030:
                original_hashes = read(args.continue_after_e030 / 'source_manifest.json')['files']
                for name, expected in original_hashes.items():
                    assert digest(args.continue_after_e030 / name) == expected, f'Historical source drift: {name}'
                row = validate_completed(run_path('E030'), 'E030', source_hashes=original_hashes,
                                         historical_sources=args.continue_after_e030)
                state['results']['E030'] = row
                state['pending'].remove('E030')
                state['recovery'] = {'preserved_experiment': 'E030', 'historical_sources': str(args.continue_after_e030),
                                     'reason': 'Identical source content; Windows newline translation only', 'authorized': True}
                receipt_path = run_file(run_path('E030'), 'launch_receipt.json')
                receipt = read(receipt_path)
                receipt.update(status='completed_verified_after_line_ending_recovery', result=row, verified_at=now())
                write(receipt_path, receipt)
                write(state_path, state)
                report(study, state)
                print(f'{now()} RECOVERED E030; continuing at E031 without retraining', flush=True)
            for experiment in tuple(state['pending']):
                for name, expected in source_hashes.items():
                    assert digest(args.sources / name) == expected, f'Source drift: {name}'
                if experiment == 'E039':
                    state['challenger'] = choose_challenger({key: state['results'][key] for key in CANDIDATES})
                    record = {'challenger': state['challenger'], 'frozen_before_replication': True,
                              'frozen_at': now(), 'candidates': {key: state['results'][key] for key in CANDIDATES}}
                    record_path = study / 'frozen_challenger.json'
                    if record_path.exists():
                        raise FileExistsError(record_path)
                    write(record_path, record)
                    state['challenger_record_sha256'] = digest(record_path)
                check_no_training()
                target = run_path(experiment)
                target.mkdir(parents=True, exist_ok=False)
                command = [sys.executable, '-u', str(args.sources / 'train_colab_followups.py'),
                           '--bundle', 'datasets/bundles/liputan6_full_116663', '--output', str(target.relative_to(ROOT)),
                           '--experiment', experiment, '--platform', 'local', '--reference-run', str(REFERENCE.relative_to(ROOT))]
                if experiment == 'E040':
                    assert digest(study / 'frozen_challenger.json') == state['challenger_record_sha256']
                    command += ['--challenger-record', str(study / 'frozen_challenger.json')]
                receipt = {'experiment': experiment, 'status': 'reserved_no_retry', 'command': command,
                           'source_hashes': source_hashes, 'reserved_at': now(), 'controller_pid': os.getpid()}
                write(run_file(target, 'launch_receipt.json'), receipt)
                state.update(status='running', active=experiment)
                write(state_path, state)
                with (run_file(target, 'launcher.stdout.log')).open('w', encoding='utf-8') as stdout, (run_file(target, 'launcher.stderr.log')).open('w', encoding='utf-8') as stderr:
                    worker = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                    receipt.update(status='launched', worker_pid=worker.pid, launched_at=now())
                    write(run_file(target, 'launch_receipt.json'), receipt)
                    state['worker_pid'] = worker.pid
                    write(state_path, state)
                    print(f'{now()} START {experiment} PID={worker.pid}', flush=True)
                    code = worker.wait()
                if not code:
                    project_layout.organize_run(target)  # launcher logs were open in this process
                if code:
                    evidence = (run_file(target, 'launcher.stderr.log')).read_text(encoding='utf-8')[-4000:]
                    raise RuntimeError(f'{experiment} worker exit={code}: {evidence}')
                row = validate_completed(target, experiment, state.get('challenger'), source_hashes)
                state['results'][experiment] = row
                state['pending'].remove(experiment)
                receipt.update(status='completed_verified', completed_at=now(), result=row)
                write(run_file(target, 'launch_receipt.json'), receipt)
                state.update(active=None, worker_pid=None)
                write(state_path, state)
                report(study, state)
                print(f'{now()} COMPLETE {experiment} devR1={row["dev_metrics"]["rouge1_f1"]*100:.4f}', flush=True)
            comparison = paired_comparison([REFERENCE, run_path(state['challenger']), run_path('E039'), run_path('E040')], read(BUNDLE / 'split_manifest.json'))
            write(study / 'seed_comparison.json', {'challenger': state['challenger'], **comparison})
            state.update(status='completed', completed_at=now(), comparison=comparison)
            write(state_path, state)
            report(study, state)
            print('E030-E040 QUEUE COMPLETED', flush=True)
        except BaseException as error:
            state.update(status='failed', failed_at=now(), error=f'{type(error).__name__}: {error}')
            write(state_path, state)
            report(study, state)
            traceback.print_exc()
            raise


if __name__ == '__main__':
    main()
