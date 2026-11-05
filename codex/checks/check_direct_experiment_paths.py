"""Verify physical experiment locations and frozen checkpoint references."""
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'codex/audits'))
from experiment_paths import resolve_recorded_path


def main():
    for folder in ('runs', 'artifacts'):
        with (ROOT / folder / 'INDEX.csv').open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            assert (ROOT / row['Folder']).is_dir(), row['Folder']
    export = ROOT / 'artifacts/E024/flag-pilot/dev1000-predictions/predictions.json'
    old = json.loads(export.read_text())
    for checkpoint in old['checkpoints'].values():
        path = resolve_recorded_path(checkpoint['path'])
        assert path.is_file(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checkpoint['sha256']
    assert resolve_recorded_path(ROOT / 'runs/E024/smatch-s42/best.pt') == ROOT / 'runs/E024/smatch-s42/best.pt'
    assert resolve_recorded_path(ROOT / 'artifacts/e026-other/file') == ROOT / 'artifacts/e026-other/file'
    print('PASS: both indexes point to real folders; historical audit checkpoint hashes match without shortcuts')


if __name__ == '__main__':
    main()
