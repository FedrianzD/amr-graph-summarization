"""Notebook session: load verified CPU graphs once, train isolated models by cell."""
import gc
import json
from pathlib import Path
import tempfile

import torch
from run_colab_study import digest, exclusive_lock, save, validate
from train_colab_followups import main as train


class StudySession:
    def __init__(self, bundle, output, reference, historical, platform='Colab'):
        if platform not in ('Colab', 'local'):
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
            candidates[experiment] = json.loads((folder / 'training_summary.json').read_text())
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
            assert digest(folder / name) == sha, f'Changed output: {name}'
        for name in ('train_colab_followups.py', 'gcn_study_variants.py'):
            assert digest(folder / name) == digest(Path(__file__).with_name(name)), 'Source drift'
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
                        files={p.name: digest(p) for p in folder.iterdir() if p.is_file()}, result=result))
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
