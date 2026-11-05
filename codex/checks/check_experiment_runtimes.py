"""Check conservative reconstruction of old training/dev duration logs."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('runtimes', Path(__file__).resolve().parents[2] / 'codex/audits/report_experiment_runtimes.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
body = ''.join(f'Epoch {i}/10: 100%|xxx| 625/625 [00:07<00:00, 80batch/s]\nEVALUATE: 10,972/10,972 documents | elapsed=60s\n' for i in range(1, 11))
log = 'RUNNING CELL: training\n' + body + 'Best dev ROUGE-1 F1: 0.3\nEVALUATE: 10,972/10,972 documents | elapsed=900s\n'
assert module.reconstruct_log(log, 10)['seconds'] == 670
assert module.reconstruct_log(log.replace('Epoch 10/10', 'Epoch 9/10'), 10) is None
assert module.reconstruct_log(log + 'RUNNING CELL: training', 10) is None
assert module.reconstruct_log(log.replace('Best dev ROUGE-1 F1:', 'not complete:'), 10) is None
assert module.duration(3600.6) == '01:00:01'
assert module.duration(None) == 'not recorded'
print('PASS: ten-epoch log reconstruction, missing/ambiguous/incomplete rejection, final test excluded, duration rounding.')
