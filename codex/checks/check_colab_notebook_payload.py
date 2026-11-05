"""Execute notebook extraction/staging with tiny fixtures, without Colab or training."""
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
nb = json.loads((ROOT / 'notebooks/liputan6/colab/train_gcn_colab_e037_e055.ipynb').read_text(encoding='utf-8'))
cells = {c['id']: ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}
for name, source in cells.items():
    compile(source, name, 'exec')
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    scope = {'WORK': root / 'work', 'Path': Path}
    exec(cells['embedded-sources'], scope)
    for name in ('run_colab_study.py', 'train_colab_followups.py', 'gcn_study_variants.py', 'colab_study_session.py'):
        assert (root / 'work' / name).read_bytes() == (ROOT / 'scripts/liputan6' / name).read_bytes()
    # A second extraction must preserve identical files.
    exec(cells['embedded-sources'], scope)
    drive = root / 'drive'; drive.mkdir()
    sha = lambda value: hashlib.sha256(value).hexdigest()
    (drive / 'metadata.json').write_bytes(b'{}')
    (drive / 'one.pt').write_bytes(b'one')
    (drive / 'two.part01').write_bytes(b'tw')
    (drive / 'two.part02').write_bytes(b'o')
    report = {'files': {'metadata.json': {'sha256': sha(b'{}')}}, 'parts': [
        {'name': 'one.pt', 'bytes': 3, 'sha256': sha(b'one')},
        {'name': 'two.pt', 'bytes': 3, 'sha256': sha(b'two'), 'chunks': [
            {'name': 'two.part01', 'bytes': 2, 'sha256': sha(b'tw')},
            {'name': 'two.part02', 'bytes': 1, 'sha256': sha(b'o')}]}]}
    data = json.dumps(report).encode()
    (drive / 'bundle_manifest.json').write_bytes(data)
    (root / 'work/reference/config.json').write_text(json.dumps({'execution': {'bundle_manifest_sha256': sha(data)}}))
    scope.update(BUNDLE_ON_DRIVE=drive, LOCAL_BUNDLE=root / 'local', RESULTS_ON_DRIVE=root / 'results')
    exec(cells['stage-bundle'], scope)
    assert (root / 'local/two.pt').read_bytes() == b'two'
    exec(cells['stage-bundle'], scope)
    (root / 'local/two.pt').unlink()
    (drive / 'two.part02').write_bytes(b'X')
    try:
        exec(cells['stage-bundle'], scope)
    except AssertionError:
        pass
    else:
        raise AssertionError('Corrupted chunk accepted')
print('PASS embedded source identity, repeat extraction, full/chunked shard staging, cache reuse, corrupt chunk rejection, cell syntax')
