"""Queue failure must stop continuation; paired bootstrap must preserve document pairing."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/liputan6'))
import run_gcn_study as queue

class FailedWorker:
    pid = 999999
    def __init__(self, command, **options):
        options['stderr'].write('synthetic deliberate failure\n')
        options['stderr'].flush()
    def wait(self):
        return 3

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    source = root / 'sources'
    source.mkdir()
    (source / 'train_colab_followups.py').write_text('# frozen fixture\n')
    (source / 'gcn_study_variants.py').write_text('# frozen fixture\n')
    queue.write(source / 'gpu_preflight.json', {'status': 'passed', 'train_documents_scanned': 116663,
        'variants_sha256': queue.digest(source / 'gcn_study_variants.py'),
        'bundle_manifest_sha256': queue.digest(queue.BUNDLE / 'bundle_manifest.json')})
    queue.write(source / 'source_manifest.json', {'files': {name: queue.digest(source / name) for name in ('train_colab_followups.py', 'gcn_study_variants.py', 'gpu_preflight.json')}})
    argv = ['runner', '--study', str(root / 'study'), '--sources', str(source)]
    baseline = {'experiment': 'E024', 'parameters': 534273, 'best_epoch': 8,
                'dev_metrics': dict.fromkeys(queue.METRICS, .34), 'training_dev_seconds': 1., 'worker_total_seconds': None}
    with patch.object(queue, 'ROOT', root), patch.object(queue, 'REFERENCE', root / 'reference'), patch.object(queue, 'check_no_training'), patch.object(queue, 'validate_completed', return_value=baseline), patch.object(queue.subprocess, 'Popen', FailedWorker), patch.object(sys, 'argv', argv):
        try:
            queue.main()
        except RuntimeError as error:
            assert 'worker exit=3' in str(error)
        else:
            raise AssertionError('Worker failure not propagated')
        state = queue.read(root / 'study/queue_status.json')
        assert state['status'] == 'failed' and state['active'] == 'E030'
        assert len(state['pending']) == 11 and not queue.run_path('E031').exists()
        previous = (root / 'study/queue_status.json').read_bytes()
        try:
            queue.main()
        except FileExistsError:
            pass
        else:
            raise AssertionError('Second launch accepted')
        assert (root / 'study/queue_status.json').read_bytes() == previous

    # Explicit recovery must preserve completed E030 and start at E031.
    queue.write(root / 'study/queue_status.json', {'status': 'failed', 'active': 'E030', 'error': 'AssertionError: '})
    (root / 'study/queue.stderr.log').write_text('Source hash assertion: train_colab_followups.py\n')
    recovery_argv = argv + ['--continue-after-e030', str(source)]
    def completed_fixture(path, experiment, **options):
        if experiment == 'E030':
            assert options['historical_sources'] == source
        return {**baseline, 'experiment': experiment}
    with patch.object(queue, 'ROOT', root), patch.object(queue, 'REFERENCE', root / 'reference'), patch.object(queue, 'check_no_training'), patch.object(queue, 'validate_completed', side_effect=completed_fixture), patch.object(queue.subprocess, 'Popen', FailedWorker), patch.object(sys, 'argv', recovery_argv):
        try:
            queue.main()
        except RuntimeError as error:
            assert 'E031 worker exit=3' in str(error)
        else:
            raise AssertionError('E031 failure not propagated')
        recovered = queue.read(root / 'study/queue_status.json')
        assert recovered['active'] == 'E031' and 'E030' in recovered['results']
        assert 'E030' not in recovered['pending'] and not queue.run_path('E032').exists()
        assert (root / 'study/queue_status.before_e031_recovery.json').exists()

    # User cancellation restarts E032, preserving its old files and both completed runs.
    manifest = queue.read(source / 'source_manifest.json')
    manifest['historical_sources'] = str(source)
    queue.write(source / 'source_manifest.json', manifest)
    interrupted = root / 'runs/E032/s42'
    interrupted.mkdir()
    (interrupted / 'best.pt').write_bytes(b'interrupted checkpoint fixture')
    queue.write(interrupted / 'launch_receipt.json', {'status': 'cancelled_by_user'})
    queue.write(root / 'study/queue_status.json', {'status': 'cancelled_by_user', 'interrupted_experiment': 'E032', 'pending': list(queue.IDS[2:])})
    cancelled_argv = argv + ['--continue-after-cancel', str(source)]
    with patch.object(queue, 'ROOT', root), patch.object(queue, 'REFERENCE', root / 'reference'), patch.object(queue, 'check_no_training'), patch.object(queue, 'validate_completed', side_effect=completed_fixture), patch.object(queue.subprocess, 'Popen', FailedWorker), patch.object(sys, 'argv', cancelled_argv):
        try:
            queue.main()
        except RuntimeError as error:
            assert 'E032 worker exit=3' in str(error)
        else:
            raise AssertionError('E032 failure not propagated')
        state = queue.read(root / 'study/queue_status.json')
        assert state['active'] == 'E032' and set(state['results']) == {'E024', 'E030', 'E031'}
        archive = root / 'runs/e032-e024-study-s42-interrupted-20261014'
        assert (archive / 'best.pt').read_bytes() == b'interrupted checkpoint fixture'
        assert not (root / 'runs/E033/s42').exists()
        assert (root / 'study/queue_status.before_e032_restart.json').exists()

    # Execute the real snapshot statement and verify byte identity.
    snapshot_statement = next(line.strip() for line in (ROOT / 'scripts/liputan6/train_colab_followups.py').read_text().splitlines()
                              if '(output / "train_colab_followups.py")' in line)
    fixture = root / 'snapshot_input.py'
    fixture.write_bytes(b'print(1)\nprint(2)\n')
    output = root / 'snapshot_output'
    output.mkdir()
    exec(snapshot_statement, {'Path': Path, '__file__': str(fixture), 'output': output})
    assert queue.digest(output / 'train_colab_followups.py') == queue.digest(fixture)

with tempfile.TemporaryDirectory() as directory:
    paths = []
    for i, score in enumerate((.3, .31, .32, .33)):
        path = Path(directory) / str(i)
        path.mkdir()
        rows = [{'id': ident, **dict.fromkeys(queue.METRICS, score)} for ident in ('a', 'b')]
        (path / 'dev_predictions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        queue.write(path / 'training_summary.json', {'dev_metrics': dict.fromkeys(queue.METRICS, score)})
        paths.append(path)
    result = queue.paired_comparison(paths, {'dev': ['a', 'b']}, resamples=25)
    for metric in result['metrics'].values():
        assert abs(metric['two_seed_mean_difference_x100'] - 1.) < 1e-10
        assert all(abs(value - 1.) < 1e-10 for value in metric['document_bootstrap_95_interval_x100'])
    (paths[1] / 'dev_predictions.jsonl').write_text((paths[1] / 'dev_predictions.jsonl').read_text().replace('"a"', '"c"'))
    try:
        queue.paired_comparison(paths, {'dev': ['a', 'b']}, resamples=1)
    except AssertionError:
        pass
    else:
        raise AssertionError('Mismatched document pairing accepted')
print('PASS controller: failure-stop, duplicates, E030 recovery, cancelled E032 restart/archive, completed-result preservation, byte-exact snapshots, paired bootstrap.')
