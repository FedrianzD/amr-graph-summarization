"""Report measured experiment durations; never infer runtime from copied file timestamps."""
import argparse
import json
import math
import re
from pathlib import Path

RUNS = {
    'E001': 'E001/s42',
    'E002': 'E002/s42',
    'E003': 'E003/s42',
    'E004': 'E004/s42',
    'E005': 'E005/s42',
    'E006': 'E006/s42',
    'E007': 'E007/s42',
    'E008': 'E008/s42', 'E009': 'E009/s42',
    'E010': 'E010/s42',
    'E016': 'E016/s42', 'E017': 'E017/s42',
    'E018': 'E018/s42', 'E019': 'E019/s42',
    'E020': 'E020/s42-retry1', 'E021': 'E021/s42',
    'E022': 'E022/s42',
    'E023': 'E023/s42',
    'E024': 'E024/smatch-s42',
    'E025': 'E025/s42',
    'E026': 'E026/s42',
    'E027': 'E027/s42',
    'E028': 'E028/s42',
    'E029': 'E029/s42',
}
RUNS.update({f'E{i:03d}': f'E{i:03d}/s{123 if i >= 39 else 42}' for i in range(30, 41)})


def duration(seconds):
    if seconds is None:
        return 'not recorded'
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Invalid measured duration')
    total = int(seconds + .5)
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    return f'{hours:02}:{minutes:02}:{seconds:02}'


def reconstruct_log(text, epochs):
    """Recover rounded tqdm train and final dev times from one training cell."""
    if not epochs or text.count('RUNNING CELL: training') != 1:
        return None
    section = text.split('RUNNING CELL: training', 1)[1]
    if 'Best dev ROUGE-1 F1:' not in section:
        return None
    section = section.split('Best dev ROUGE-1 F1:', 1)[0]
    train = {}
    for epoch, budget, clock in re.findall(
            r'Epoch (\d+)/(\d+):[^\r\n]*?100%[^\r\n]*?\[([0-9:]+)<', section):
        if int(budget) != epochs:
            return None
        parts = [int(value) for value in clock.split(':')]
        seconds = 0
        for value in parts:
            seconds = seconds * 60 + value
        train[int(epoch)] = seconds
    dev = [int(seconds) for done, total, seconds in re.findall(
        r'EVALUATE:\s*([\d,]+)/([\d,]+) documents \| elapsed=(\d+)s', section)
        if done == total]
    if sorted(train) != list(range(1, epochs + 1)) or len(dev) != epochs:
        return None
    return {'train_seconds': [train[i] for i in range(1, epochs + 1)],
            'dev_seconds': dev, 'seconds': sum(train.values()) + sum(dev)}


def collect(root):
    def read(path):
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    rows = []
    for experiment, name in RUNS.items():
        run = root / 'runs' / name
        config, summary, resources, timing = [read(run / f) for f in
            ('config.json', 'training_summary.json', 'training_resources.json', 'execution_timing.json')]
        seconds = resources.get('elapsed_seconds')
        epochs = summary.get('epochs')
        reconstructed = None
        if seconds is None and (run / 'training.log').exists():
            reconstructed = reconstruct_log((run / 'training.log').read_text(encoding='utf-8'), epochs)
            if reconstructed:
                seconds = reconstructed['seconds']
        row = {'experiment': experiment, 'run': str(run),
               'status': summary.get('status', 'incomplete' if run.exists() else 'no local artifacts'),
               'train_documents': config.get('train_documents'), 'epochs': epochs,
               'training_dev_seconds': seconds, 'training_dev_hms': duration(seconds),
               'mean_seconds_per_epoch': seconds / epochs if seconds is not None and epochs else None,
               'worker_total_seconds': timing.get('worker_total_seconds'),
               'worker_total_hms': duration(timing.get('worker_total_seconds')),
               'device': resources.get('device_name'),
               'duration_kind': 'measured-loop' if resources else 'log-reconstructed-approx' if reconstructed else None,
               'reconstructed': reconstructed,
               'source': str(run / ('training_resources.json' if resources else 'training.log')) if resources or reconstructed else None}
        if reconstructed:
            row['training_dev_hms'] = '~' + row['training_dev_hms']
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, default=Path('artifacts/reports/experiment-runtimes'))
    args = parser.parse_args()
    rows = collect(args.root)
    note = ('Training/dev time is measured by training_resources.json after model initialization, '
            'including all epochs, dev evaluation and checkpoint writes; excludes data setup. '
            'Worker total is available only where explicitly instrumented (E028 onward). '
            'Never estimate from file timestamps, which may reflect copying/downloads. '
            'Hardware differs across local/Colab runs, so these are not controlled speed benchmarks. '
            'E020 records only its successful retry, not failed-attempt cost. '
            'E011-E015 have no matching local run artifacts and are omitted. '
            'Mean per epoch is a whole-run average, not a measured individual epoch duration.')
    note += (' Durations prefixed ~ are reconstructed from ten rounded tqdm training times plus '
             'ten final dev elapsed logs; exclude checkpoint overhead and setup, and are approximate.')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'runtimes.json').write_text(json.dumps({'scope': note, 'experiments': rows}, indent=2) + '\n', encoding='utf-8')
    lines = ['# Experiment runtimes', '', note, '',
             '| Experiment | Status | Train docs | Epochs | Training + dev (HH:MM:SS) | Mean/epoch | Worker total | Device |',
             '| --- | --- | ---: | ---: | --- | --- | --- | --- |']
    for row in rows:
        lines.append(f"| {row['experiment']} | {row['status']} | {row['train_documents'] or '-'} | {row['epochs'] or '-'} | "
                     f"{row['training_dev_hms']} | {duration(row['mean_seconds_per_epoch'])} | {row['worker_total_hms']} | {row['device'] or '-'} |")
    report = '\n'.join(lines) + '\n'
    (args.output / 'RUNTIMES.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
