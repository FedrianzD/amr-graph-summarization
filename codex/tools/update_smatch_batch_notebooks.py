"""Generate standalone SQLite/NPZ checkpoint notebooks for GCP and Kaggle."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(environment):
    cells = []
    def add(kind, identity, text):
        cell = {'cell_type': kind, 'id': identity, 'metadata': {}, 'source': text.splitlines(keepends=True)}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    add('markdown', 'intro', f'''# SQLite AMR → SMATCH → batched NPZ ({environment})

Read the existing NPZ, skip its valid document IDs, read missing documents from
SQLite, compute a batch, atomically merge it into the output NPZ, then repeat.
All implementation code is included below; no repository import is required.

Configure paths, then Run all. First try MAX_DOCUMENTS=10; use None for all missing
complete documents. BATCH_DOCUMENTS controls documents per committed batch, not
sentence pairs. This uses CPU; a GPU is unnecessary. NPZ is keyed by document ID.
Matrices are float32, symmetric, zero-diagonal, ordered by sentence index.

SOURCE_TABLE is the parser's complete sentence-level Parquet (id, split), or set
SOURCE_ROOT to canonical JSON folders containing clean_article. This checks AMR
completeness: SQLite indices alone cannot prove the final sentences are present.
SQLite is always opened read-only. Use the parser's amr-documents-v1 schema.

On rerun, OUTPUT_ROOT/split.npz takes priority over CURRENT_NPZ. Existing NPZ
matrices are checked before skipping. An invalid matrix stops the run for review.
Missing/partial AMR documents are excluded and logged; they can be picked up after
parsing finishes. Successful matrices in a batch are merged even if another fails;
STOP_ON_ERROR then stops before the next batch.

If interrupted before a merge, validated .pending matrices with matching AMR
signatures are reused. If interrupted during a merge, the last committed NPZ stays
intact; temporary files are ignored. Each merge rewrites the archive, so larger
batches reduce merge overhead but leave more work between commits. Allow disk space
for the old NPZ, replacement NPZ, and pending matrices. A split lock prevents two
writers on the same filesystem. Persist OUTPUT_ROOT to resume across sessions.
Existing NPZ entries are assumed to use the same AMR version/order; shape checks
cannot detect changed graph semantics. This workflow never overwrites existing keys.
''')
    add('code', 'install', '%pip install -q numpy pandas pyarrow "penman>=1.1.0" smatch\n')
    if environment == 'GCP':
        paths = '''ROOT = Path('/content/AMR')
AMR_DATABASES = {s: ROOT / 'amr_graphs/sqlite' / f'{s}.sqlite' for s in ('train', 'dev', 'test')}
SOURCE_TABLE = ROOT / 'data/analysis_data_fixed.parquet'
SOURCE_ROOT = None  # alternatively Path('/path/to/canonical'); contains train/dev/test JSON
OUTPUT_ROOT = ROOT / 'adjacency_matrices'
CURRENT_NPZ = {s: OUTPUT_ROOT / f'{s}.npz' for s in ('train', 'dev', 'test')}
'''
    else:
        paths = '''ROOT = Path('/kaggle/input/datasets/fedrianzdharma')
AMR_DATABASES = {s: ROOT / 'sqlite-amr-graphs' / f'{s}.sqlite' for s in ('train', 'dev', 'test')}
SOURCE_TABLE = ROOT / 'liputan6-data/analysis_data_fixed.parquet'
SOURCE_ROOT = None  # alternatively Path('/kaggle/input/.../canonical')
OUTPUT_ROOT = Path('/kaggle/working/adjacency_matrices')
# Set to the existing NPZ in your attached dataset (read-only input is supported).
CURRENT_NPZ = {s: Path('/kaggle/input/CHANGE-ME') / f'{s}.npz' for s in ('train', 'dev', 'test')}
'''
    add('code', 'configuration', '''import os
from pathlib import Path

''' + paths + '''
SPLITS = ['train']
BATCH_DOCUMENTS = 1000
MAX_DOCUMENTS = 10  # None = all missing complete documents, NOT first N already-done IDs
MAX_WORKERS = 1 if os.name == 'nt' else min(4, max(1, (os.cpu_count() or 2)-1))
SEED = 42
STOP_ON_ERROR = True
# For a split with no previous NPZ, explicitly set CURRENT_NPZ[split] = None.
print('Output:', OUTPUT_ROOT, '| documents/batch:', BATCH_DOCUMENTS, '| CPU workers:', MAX_WORKERS)
''')
    add('code', 'implementation', (ROOT / 'scripts/liputan6/smatch_sqlite_batches.py').read_text(encoding='utf-8'))
    add('code', 'preflight', '''if not SPLITS or len(SPLITS) != len(set(SPLITS)) or any(s not in {'train','dev','test'} for s in SPLITS):
    raise ValueError('SPLITS must contain distinct train/dev/test names')
if BATCH_DOCUMENTS < 1 or MAX_WORKERS < 1 or (MAX_DOCUMENTS is not None and MAX_DOCUMENTS < 1):
    raise ValueError('Invalid batch/worker/document limit')
if SOURCE_ROOT is None and (SOURCE_TABLE is None or not Path(SOURCE_TABLE).is_file()):
    raise FileNotFoundError(f'Set the complete sentence-level SOURCE_TABLE or canonical SOURCE_ROOT: {SOURCE_TABLE}')
for split in SPLITS:
    if not Path(AMR_DATABASES[split]).is_file():
        raise FileNotFoundError(f'SQLite missing: {AMR_DATABASES[split]}')
    if SOURCE_ROOT is not None and not (Path(SOURCE_ROOT) / split).is_dir():
        raise FileNotFoundError(Path(SOURCE_ROOT) / split)
    previous = CURRENT_NPZ.get(split)
    if not (OUTPUT_ROOT / f'{split}.npz').exists() and previous is not None and not Path(previous).is_file():
        raise FileNotFoundError(f'Current NPZ missing: {previous}; set None only when starting a new archive')
print('Preflight OK', flush=True)
''')
    add('code', 'run', '''summaries = {}
for split in SPLITS:
    expected = expected_counts(split, SOURCE_ROOT, SOURCE_TABLE)
    summaries[split] = process_split(split, AMR_DATABASES[split], CURRENT_NPZ.get(split),
        OUTPUT_ROOT, expected, BATCH_DOCUMENTS, MAX_WORKERS, MAX_DOCUMENTS, SEED, STOP_ON_ERROR)
print(json.dumps(summaries, indent=2))
''')
    add('code', 'sample', '''for split in SPLITS:
    path = OUTPUT_ROOT / f'{split}.npz'
    if not path.exists():
        print(split, ': no matrices available yet')
        continue
    with np.load(path, allow_pickle=False) as archive:
        print(split, ':', len(archive.files), 'documents in', path)
        if archive.files:
            doc_id = archive.files[0]
            print('Sample ID:', doc_id)
            print(archive[doc_id])
''')
    if environment == 'Kaggle':
        add('markdown', 'persist', 'Save Version retains /kaggle/working outputs. For a new session attach the previous output as a dataset and set CURRENT_NPZ to its split.npz. Set OUTPUT_ROOT to a writable directory; input datasets are read-only.\n')
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}, 'nbformat': 4, 'nbformat_minor': 5}
    target = ROOT / f'notebooks/liputan6/{environment.lower()}/build_smatch_adjacency_{environment.lower()}.ipynb'
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(target)


if __name__ == '__main__':
    for environment in ('GCP', 'Kaggle'):
        build(environment)
