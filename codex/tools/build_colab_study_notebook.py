"""Generate the self-contained Colab artifact from maintained, tested sources."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def build():
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in ('train_colab_followups.py', 'gcn_study_variants.py', 'run_colab_study.py', 'colab_study_session.py'):
            archive.writestr(name, (ROOT / 'scripts/liputan6' / name).read_bytes())
        historical = {}
        for number in range(30, 37):
            experiment = f'E{number:03d}'
            path = ROOT / f'runs/{experiment.lower()}-e024-study-s42/training_summary.json'
            historical[experiment] = json.loads(path.read_text())
        archive.writestr('historical_candidates.json', json.dumps(historical))
        reference = ROOT / 'runs/E024/smatch-s42'
        for name in ('config.json', 'training_summary.json', 'history.json', 'training.log', 'split_manifest.json', 'best.pt'):
            archive.writestr('reference/' + name, (reference / name).read_bytes())
    raw = payload.getvalue()
    cells = []
    def cell(kind, identity, source):
        item = dict(cell_type=kind, id=identity, metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            item.update(execution_count=None, outputs=[])
        cells.append(item)
    cell('markdown', 'instructions', '''# E037–E055: full-cohort experiments
Select a GPU runtime (high RAM recommended), edit the two Drive paths below, then Run all.
Authorize the Drive mount when prompted. No separate project scripts are required:
this notebook contains a frozen runner and the E024 reference evidence.

Upload the existing **artifacts/colab_full_amr_training** bundle to BUNDLE_ON_DRIVE first. Keep its
metadata files and either each complete `.pt` shard or all its listed `.partNN` chunks.
Do not point this at raw AMR graphs. No test set is evaluated.

Results save directly to Drive after each epoch: best checkpoint/predictions,
history, configuration, exact cohorts and source. The queue saves verified final
results and elapsed time after every run. Reruns skip verified completed experiments;
incomplete runs stop with an explanation and are never silently overwritten.
Shared train/dev graphs load into host RAM once; each experiment has a separate run cell.
Each model starts from scratch, and graph changes are isolated between experiments.
Unless specified below, use E024's hidden256, sinusoidal position16, LayerNorm,
two-layer concatenation, dropout0.3, Adam LR1e-4 and weight decay0, batch16,
ten epochs, seed42, capped-two oracle labels and top2/trigram decoding.
E040 repeats the best E030–E038 candidate selected before E039 starts; completed
E030–E036 results are embedded as historical selection evidence.
Colab may terminate a long session; this does not provide mid-epoch training resume.
Use only one Colab session for this results folder at a time.
''')
    cell('code', 'paths', '''from pathlib import Path
BUNDLE_ON_DRIVE = Path('/content/drive/MyDrive/AMR/colab_full_amr_training')
RESULTS_ON_DRIVE = Path('/content/drive/MyDrive/AMR/experiments_E037_E055')
LOCAL_BUNDLE = Path('/content/amr_colab_full_amr_training')
WORK = Path('/content/amr_study_e037_e055')
''')
    cell('markdown', 'shared-data', '''## Shared setup and data
Stage the verified bundle, then load the same 116,663 train and 10,972 dev documents once for all experiments; test evaluation stays disabled.
''')
    cell('code', 'mount-install', '''from google.colab import drive
drive.mount('/content/drive')
import subprocess, sys
# Run installation before loading the shared data or importing the study runner.
# Keep Colab's existing CUDA-enabled Torch build.
subprocess.run([sys.executable, '-m', 'pip', 'install',
                'torch-geometric==2.7.0', 'rouge-score==0.1.2', 'numpy', 'pandas', 'tqdm'], check=True)
subprocess.run([sys.executable, '-c', 'import torch; assert torch.cuda.is_available(), "Select a GPU runtime"; print(torch.__version__, torch.cuda.get_device_name())'], check=True)
''')
    cell('code', 'embedded-sources', f'''import base64, hashlib, io, zipfile
PAYLOAD = {base64.b64encode(raw).decode()!r}
payload = base64.b64decode(PAYLOAD)
assert hashlib.sha256(payload).hexdigest() == {hashlib.sha256(raw).hexdigest()!r}
WORK.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for member in archive.infolist():
        destination = (WORK / member.filename).resolve()
        assert destination.is_relative_to(WORK.resolve())
        content = archive.read(member)
        if destination.exists():
            assert destination.read_bytes() == content, f'Existing source differs: {{destination}}'
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
print('Frozen runner and reference ready.')
''')
    cell('code', 'stage-bundle', '''import json, shutil, os
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

manifest_path = BUNDLE_ON_DRIVE / 'bundle_manifest.json'
if not manifest_path.is_file():
    raise FileNotFoundError(f'Upload the colab_full_amr_training bundle first: {manifest_path}')
expected_manifest = json.loads((WORK / 'reference/config.json').read_text())['execution']['bundle_manifest_sha256']
assert sha(manifest_path) == expected_manifest, 'Wrong or changed E022 bundle'
report = json.loads(manifest_path.read_text())
LOCAL_BUNDLE.mkdir(parents=True, exist_ok=True)
shutil.copy2(manifest_path, LOCAL_BUNDLE / manifest_path.name)

def stage(name, info, chunks=None):
    relative = Path(name)
    assert not relative.is_absolute() and '..' not in relative.parts
    target = LOCAL_BUNDLE / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and sha(target) == info['sha256']:
        print('Cached:', name, flush=True)
        return
    temporary = target.with_suffix(target.suffix + '.tmp')
    source = BUNDLE_ON_DRIVE / relative
    if source.is_file():
        shutil.copyfile(source, temporary)
    elif chunks:
        with temporary.open('wb') as dest:
            for part in chunks:
                part_path = BUNDLE_ON_DRIVE / part['name']
                assert part_path.stat().st_size == part['bytes'] and sha(part_path) == part['sha256'], part_path
                with part_path.open('rb') as src:
                    shutil.copyfileobj(src, dest, 8*1024*1024)
    else:
        raise FileNotFoundError(source)
    assert sha(temporary) == info['sha256'], name
    if 'bytes' in info:
        assert temporary.stat().st_size == info['bytes'], name
    os.replace(temporary, target)
    print('Verified:', name, flush=True)

for name, info in report['files'].items():
    stage(name, info)
for part in report['parts']:
    stage(part['name'], part, part.get('chunks'))
print('All inputs verified. Outputs:', RESULTS_ON_DRIVE)
''')
    cell('code', 'load-shared-data', '''import sys
sys.path.insert(0, str(WORK))
from colab_study_session import StudySession
study = StudySession(LOCAL_BUNDLE, RESULTS_ON_DRIVE, WORK / 'reference',
                     WORK / 'historical_candidates.json')
''')
    descriptions = {
        37: ('Dropout 0.1', 'Reduce both hidden dropouts from 0.3 to 0.1 to test weaker regularization.'),
        38: ('Weight decay 0.001', 'Add Adam weight decay of 0.001 to test stronger parameter regularization.'),
        39: ('Baseline replication', 'Repeat the E024 baseline with seed 123 to measure sensitivity to the training seed.'),
        40: ('Challenger replication', 'Repeat the best completed E030–E038 candidate with seed 123, freezing selection before E039 starts.'),
        41: ('Learning rate 0.00005', 'Use constant learning rate 0.00005 to test finer optimization steps.'),
        42: ('Learning rate 0.000075', 'Use constant learning rate 0.000075 to test a nearby lower learning rate.'),
        43: ('Learning rate 0.00015', 'Use constant learning rate 0.00015 to test faster optimization within ten epochs.'),
        44: ('Learning rate 0.0002', 'Use constant learning rate 0.0002 to test an intermediate higher learning rate.'),
        45: ('Dropout 0.2', 'Reduce both hidden dropouts to 0.2 to test moderately weaker regularization.'),
        46: ('Dropout 0.4', 'Increase both hidden dropouts to 0.4 to test stronger feature regularization.'),
        47: ('Weight decay 0.00001', 'Add Adam weight decay of 0.00001 to test mild parameter regularization.'),
        48: ('Weight decay 0.0001', 'Add Adam weight decay of 0.0001 to test moderate parameter regularization.'),
        49: ('Weight decay 0.0005', 'Add Adam weight decay of 0.0005 to test stronger parameter regularization.'),
        50: ('Listwise weight 0.05', 'Add document listwise loss with weight 0.05 to the original weighted BCE objective.'),
        51: ('Listwise weight 0.1', 'Add document listwise loss with weight 0.1 to the original weighted BCE objective.'),
        52: ('Listwise weight 0.5', 'Add document listwise loss with weight 0.5 to test a stronger ranking auxiliary.'),
        53: ('Top-5 neighbors', 'Keep each sentence’s five strongest positive SMATCH neighbors using a symmetric union.'),
        54: ('Top-8 neighbors', 'Keep each sentence’s eight strongest positive SMATCH neighbors using a symmetric union.'),
        55: ('Hidden dimension 384', 'Increase the hidden dimension to 384 with a matching 768-to-192-to-1 scoring head.'),
    }
    for number, (title, description) in descriptions.items():
        identity = f'E{number:03d}'
        cell('markdown', f'{identity.lower()}-description', f'## {identity} — {title}\n\n{description}\n')
        cell('code', f'run-{identity.lower()}', f"result = study.run('{identity}')\ndisplay(result)\n")
    cell('code', 'show-results', '''import pandas as pd
display(pd.DataFrame(json.loads((RESULTS_ON_DRIVE / 'RESULTS.json').read_text())))
print('Saved results:', RESULTS_ON_DRIVE)
''')
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                              'accelerator': 'GPU', 'colab': {'name': 'train_gcn_colab_e037_e055.ipynb'}})
    output = ROOT / 'notebooks/liputan6/colab/train_gcn_colab_e037_e055.ipynb'
    output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    build()
