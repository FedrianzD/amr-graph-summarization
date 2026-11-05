"""Resolve relocated historical paths without changing frozen provenance records."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def resolve_recorded_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    try:
        relative = path.relative_to(ROOT).as_posix()
    except ValueError:
        return path
    mapping = json.loads((ROOT / 'codex/reports/direct_experiment_paths_2026-10-29.json').read_text())['mapping']
    for old, new in sorted(mapping.items(), key=lambda pair: len(pair[0]), reverse=True):
        if relative == old or relative.startswith(old + '/'):
            return ROOT / new / relative[len(old):].lstrip('/')
    return path
