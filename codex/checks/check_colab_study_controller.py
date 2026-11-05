"""Queue failure/duplicate behavior without launching any training."""
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/liputan6'))
import run_colab_study as queue


class FailedWorker:
    stdout = io.StringIO('Error: synthetic failure\n')
    def wait(self):
        return 17


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    with patch.object(queue.subprocess, 'Popen', return_value=FailedWorker()) as launch:
        try:
            queue.run(root / 'bundle', root / 'results', root / 'reference')
        except RuntimeError as error:
            assert 'exit 17' in str(error)
        else:
            raise AssertionError('Failed worker did not stop queue')
        assert launch.call_count == 1
        assert not (root / 'results/E042').exists()
    with patch.object(queue.subprocess, 'Popen') as launch:
        try:
            queue.run(root / 'bundle', root / 'results', root / 'reference')
        except RuntimeError as error:
            assert 'Incomplete/existing run preserved' in str(error)
        else:
            raise AssertionError('Partial run overwritten')
        launch.assert_not_called()
    state = json.loads((root / 'results/queue_status.json').read_text())
    assert state['status'] == 'stopped'
    # Corrupt completed output must not be skipped or launch a successor.
    folder = root / 'results/E041'
    (folder / 'completion_receipt.json').write_text(json.dumps({'files': {'launch.json': 'wrong'}}))
    with patch.object(queue.subprocess, 'Popen') as launch:
        try:
            queue.run(root / 'bundle', root / 'results', root / 'reference')
        except AssertionError:
            pass
        else:
            raise AssertionError('Corrupt completed run accepted')
        launch.assert_not_called()
print('PASS failure stops sequence, incomplete runs preserved, corrupted receipts refused')
