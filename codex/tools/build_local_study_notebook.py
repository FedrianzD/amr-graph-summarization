"""Create the local E037-E055 notebook using the Colab experiment sections."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build():
    colab = json.loads((ROOT / 'notebooks/liputan6/colab/train_gcn_colab_e037_e055.ipynb').read_text(encoding='utf-8'))
    cells = []

    def cell(kind, identity, source):
        item = dict(cell_type=kind, id=identity, metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell('markdown', 'instructions', '''# E037–E055: local GPU experiments
Select the **Python (generate_amr)** kernel, check the project paths below, then Run all or run individual experiment cells after shared setup.

Use the existing `artifacts/E022/inputs` bundle and local E024 reference:
no Drive mount, upload, dependency installation, or Colab runtime is required.
Run Jupyter from the project environment with `conda run --name generate_amr jupyter lab`;
the first cell rejects a different Python environment and checks required packages and CUDA.

Shared train/dev data loads once into host RAM; each experiment starts a new model
and optimizer, resets its seed, and isolates graph changes from later experiments.
The cohort is 116,663 train and 10,972 dev documents; test evaluation stays disabled.
Unless specified below, E024 settings are hidden256, position16, LayerNorm,
two-layer concatenation, dropout0.3, Adam LR1e-4/weight decay0, batch16,
ten epochs, seed42, capped-two oracle labels and top2/trigram decoding.

E040 repeats the best E030–E038 candidate at seed123, frozen before E039 starts.
Historical E030–E036 summaries come from the local completed runs.
Outputs save under `runs/e037-e055-local`, separately from earlier runs and Colab.
Verified complete runs are skipped; incomplete folders stop with an explanation.
Keep the notebook kernel and computer running; partial training does not resume.
Use one training session at a time and allow sufficient host RAM for the full cohort.
''')
    cell('code', 'local-setup', '''import sys, os, json
from pathlib import Path
from importlib.metadata import version

environment = Path(sys.prefix)
if environment.name != 'generate_amr' or not (environment / 'conda-meta').is_dir():
    raise RuntimeError(f'Select the generate_amr Conda kernel; current Python: {sys.executable}')
for package in ('torch', 'torch-geometric', 'rouge-score', 'numpy', 'pandas', 'tqdm'):
    print(package, version(package))
import torch
if not torch.cuda.is_available():
    raise RuntimeError('This full-cohort study requires a CUDA GPU in generate_amr.')
print('Python:', sys.executable)
print('GPU:', torch.cuda.get_device_name())

# Auto-detect when launched from the repository or notebooks/liputan6.
PROJECT_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents)
                     if (p / 'scripts/liputan6/colab_study_session.py').is_file()),
                    Path(r'D:\\Github\\generate_amr'))
PROJECT_ROOT = PROJECT_ROOT.resolve()
BUNDLE = PROJECT_ROOT / 'artifacts/E022/inputs'
REFERENCE = PROJECT_ROOT / 'runs/E024/smatch-s42'
RESULTS = PROJECT_ROOT / 'runs/e037-e055-local'
SCRIPTS = PROJECT_ROOT / 'scripts/liputan6'
for path in (SCRIPTS / 'colab_study_session.py', BUNDLE / 'bundle_manifest.json', REFERENCE / 'config.json'):
    if not path.is_file():
        raise FileNotFoundError(path)
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(SCRIPTS))
print('Bundle:', BUNDLE)
print('Results:', RESULTS)
''')
    cell('markdown', 'shared-data', '''## Shared data load
Verify the E024 bundle identity and historical candidate results, then load train/dev graphs once for all 19 experiments.
''')
    cell('code', 'load-shared-data', '''from colab_study_session import StudySession
from run_colab_study import digest, save

expected = json.loads((REFERENCE / 'config.json').read_text())['execution']['bundle_manifest_sha256']
if digest(BUNDLE / 'bundle_manifest.json') != expected:
    raise ValueError('Wrong or changed full-cohort E024 bundle')
historical = {}
for number in range(30, 37):
    experiment = f'E{number:03d}'
    folder = PROJECT_ROOT / f'runs/{experiment.lower()}-e024-study-s42'
    summary = json.loads((folder / 'training_summary.json').read_text())
    if (summary['status'] != 'completed' or summary['experiment'] != experiment
            or summary['epochs'] != 10 or summary['test_evaluated'] is not False):
        raise ValueError(f'Invalid historical completion: {experiment}')
    historical[experiment] = summary
RESULTS.mkdir(parents=True, exist_ok=True)
historical_path = RESULTS / 'historical_candidates.json'
if historical_path.exists():
    if json.loads(historical_path.read_text()) != historical:
        raise ValueError('Historical candidate results changed; preserve this study and use a new RESULTS folder')
else:
    save(historical_path, historical)
study = StudySession(BUNDLE, RESULTS, REFERENCE, historical_path, platform='local')
''')
    for original in colab['cells']:
        if original['id'].startswith('run-e') or original['id'].endswith('-description'):
            cells.append(copy.deepcopy(original))
    cell('code', 'show-results', '''import pandas as pd
display(pd.DataFrame(json.loads((RESULTS / 'RESULTS.json').read_text())))
print('Saved results:', RESULTS)
''')
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata={
        'kernelspec': {'display_name': 'Python (generate_amr)', 'language': 'python', 'name': 'generate_amr'},
        'language_info': {'name': 'python'}})
    output = ROOT / 'notebooks/liputan6/local/train_gcn_local_e037_e055.ipynb'
    output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    build()
