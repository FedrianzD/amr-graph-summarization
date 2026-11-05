> Historical command reference preserved during cleanup. Dated launch/recovery instructions are records, not current launch commands.

# Script command reference

This directory contains maintained pipeline commands and reusable training
support modules. One-off verification, fixed-experiment evaluation/export, and
historical report tools belong under [Codex maintenance](../../codex/README.md).

## Locked 116,663-document training cohort

The exact full-AMR training selection is preserved as a versioned JSON manifest
under [`datasets/locks/liputan6_train_116663/`](../../datasets/locks/liputan6_train_116663/README.md).
Verify the intended run's split manifest before training:

```powershell
conda run --name generate_amr python scripts/liputan6/lock_training_dataset.py --manifest artifacts/colab_full_amr_training/split_manifest.json
```

Add `--verify-inputs` to recheck canonical article bytes and ordered AMR rows.
The creator's `--create` option refuses to replace an existing lock.

Notebook generators and internal checks are documented in [Codex maintenance](../../codex/README.md).

Open the environment-specific notebooks under [notebooks/liputan6](../../notebooks/liputan6/README.md).

Jalankan semua command dari root repositori. Seluruh command Python di bawah
memakai environment Conda proyek secara eksplisit.

## Bantuan umum

Setiap CLI aktif mendukung `--help`:

```powershell
conda run --name generate_amr python scripts/liputan6/liputan6_to_csv.py --help
conda run --name generate_amr python scripts/liputan6/build_smatch_adjacency.py --help
conda run --name generate_amr python scripts/liputan6/check_extractive_vs_smatch.py --help
conda run --name generate_amr python scripts/liputan6/evaluate_rouge.py --help
conda run --name generate_amr python scripts/prepare_kaggle_datasets.py --help
```

## Pipeline Liputan6

### Build WLK adjacency

For the separate no-VerbAtlas REMATCH variant, see
[REMATCH adjacency and E024 training](../../scripts/liputan6/build_rematch_adjacency.md).

Generate normalized Weisfeiler-Lehman sentence-AMR similarity matrices for the
exact locked train/dev/test cohorts:

```powershell
conda run --name generate_amr python scripts/liputan6/build_wlk_adjacency.py
```

See [WLK settings, storage, and verification](../../scripts/liputan6/build_wlk_adjacency.md).

### Pack completed adjacency files into NPZ

Convert existing `dev/` and `test/` document matrices into one compressed archive
per split, then delete the original `.npy` files after verification:

```powershell
conda run --name generate_amr python scripts/liputan6/npy_to_npz.py
```

Defaults: inputs `data/liputan6/adjacency_matrices/{dev,test}/**/*.npy`;
outputs `data/liputan6/adjacency_matrices/dev.npz` and `test.npz`.
Custom paths (also suitable for Kaggle input/output mounts):

```powershell
conda run --name generate_amr python scripts/liputan6/npy_to_npz.py --input-root path/to/adjacency_matrices --output-dir path/to/packed
```

Use `--splits dev` for one split, `--keep-originals` to retain source files,
or `--overwrite` to replace existing archives.

To pack the train ZIP directly (retains the ZIP and all extracted NPY files):

```powershell
conda run --name generate_amr python scripts/liputan6/npy_to_npz.py --splits train --source-archive "data/liputan6/adjacency_matrices/train/archive (1).zip"
```

This mode validates every array, flattens keys to document IDs, and verifies
the exact original NPY bytes. It requires a new output path and one split.
The converter loads one document at a time, preserves full matrices and their
dtypes, verifies every saved array exactly, then publishes the archive atomically.
It rejects duplicate document IDs, object arrays, and invalid SMATCH matrices.

To fill a document-ID list from AMR SQLite and merge into an existing NPZ:

```powershell
conda run --name generate_amr python scripts/liputan6/build_smatch_adjacency.py --split train --sqlite data/liputan6/amr_graphs/sqlite/train.sqlite --document-ids-csv path/to/missing_ids.csv --merge-npz data/liputan6/adjacency_matrices/train.npz
```

The CSV needs an `id` column. Every requested document must have exactly the
canonical sentence indices `0..n-1`. New NPY matrices are saved atomically in
`adjacency_matrices/train/`; existing valid files are reused. The same pairwise
SMATCH search as the text/ZIP generator is used (randomized search, not guaranteed
bitwise reproducible). The NPZ merge verifies all original member bytes and all
additions, keeps a hash-named pre-merge backup, and publishes atomically. A
`train_sqlite_smatch_generation.json` report records IDs, settings, and checksums.
Do not run concurrent writers against the same NPZ.
After publishing the archive, cleanup compares each complete source file against
its archived bytes before deleting it. Changed sources stop cleanup; the archive
is retained. Directories and unrelated files are left in place. If cleanup is
interrupted, retain the verified archive; do not overwrite it using only the
remaining source files, which would omit already archived documents.
Use stable, finished input files. Conversion preserves existing matrix row order;
it cannot recover sentence IDs that were absent from the `.npy` files.

Read a document using its filename stem (including any leading zeroes):

```python
import numpy as np

with np.load("data/liputan6/adjacency_matrices/dev.npz", allow_pickle=False) as split:
    adjacency = split["100"]
```

Current training and analysis readers still expect individual `.npy` files;
their loaders need adaptation before switching to these archives.

### Pilot GCN setelah feature dan adjacency tersedia

Training hanya memakai notebook `notebooks/liputan6/local/train_gcn.ipynb`;
CLI `train_gcn.py` sudah dikeluarkan dari direktori aktif. Notebook memakai
`torch_geometric.nn.GCNConv` dan memerlukan PyTorch
Geometric pada environment `generate_amr`. File `.pt`
harus berasal dari sumber tepercaya. Instal dependensi di environment proyek
sesuai kebijakan `AGENTS.md`; jangan instal secara global.

```powershell
conda run --name generate_amr python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Untuk mesin Windows dengan driver NVIDIA yang mendukung CUDA 12.8, gunakan
build GPU resmi (menggantikan build CPU pada environment yang sama):

```powershell
conda run --name generate_amr python -m pip install --upgrade torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
conda run --name generate_amr python -s -m pip install torch-geometric
```

Notebook memilih CUDA otomatis bila tersedia; ubah `DEVICE` untuk memaksa CPU.

```powershell
conda run --name generate_amr jupyter notebook notebooks/liputan6/local/train_gcn.ipynb
```

The notebook reads trusted feature record lists (including sequential train
shards), `adjacency_matrices/{split}.npz` (NPY-folder fallback), and canonical
source JSON. It ranks train rows in `faktualitas_lip6_v2.csv` by
`prob_yes_factuality`, excludes incomplete/misaligned graph coverage using
`amr_graphs/sqlite/train.sqlite`, then selects exactly 50,000 complete documents.
It uses full dev for validation and test only for final
evaluation. Missing selected inputs stop the run rather than replacing IDs.
Training uses greedy ROUGE-1 F1 labels capped at two sentences, a residual
two-layer GCN with concatenated layer representations, and an MLP.
Prediction is ranked top-2 with trigram blocking; dev macro ROUGE-1 F1 selects
the checkpoint. The self-contained notebook is
[`notebooks/liputan6/local/train_gcn.ipynb`](../../notebooks/liputan6/local/train_gcn.ipynb).
The notebook defaults to E016 in `runs/e016-concat-position16-s42/`, appending
16 sinusoidal sentence-position dimensions to raw 768-dimensional SBERT vectors.
E016 changes only position features relative to E007; labels remain capped at two.
E008–E015 use the registered presets in the notebook; earlier runs remain separate.
The unlimited-label baseline remains in `runs/pyg-gcn-top10000-factuality/`.
See [the experiment record](../../EXPERIMENTS.md) for results and differences.

The sequential runner executes the notebook without duplicating its training code:

```powershell
conda run --no-capture-output --name generate_amr python scripts/liputan6/run_gcn_experiments.py
conda run --name generate_amr python scripts/liputan6/run_gcn_experiments.py --status
```

Queue state/logs and immutable source snapshots are under `runs/e008-e015/`.
The next experiment starts only after process exit and validation of the prior
run's history, checkpoint, cohort, dev predictions, and completion marker.
Any failure stops the queue. `--resume` skips verified completed runs only;
it refuses partial/failed outputs and never silently retrains them. If resuming
after the maintained code changed, invoke the frozen runner:

```powershell
conda run --no-capture-output --name generate_amr python runs/e008-e015/runner.source.py --resume
```
Kode dense lama hanya disimpan di `archive/scripts/train_gcn_dense.py` untuk
referensi historis; checkpoint notebook PyG tidak kompatibel dengan state dict dense.
Validasi memastikan ID dan jumlah baris cocok, tetapi file feature tidak
menyimpan ID per kalimat. Urutan kalimat dalam tensor harus dikonfirmasi dari
kode pembuat feature sebelum hasil dipakai dalam laporan.

Untuk audit input, jalankan cell data loading tanpa cell training. Untuk
pembanding tanpa graph, set `BASELINE = True` dan gunakan folder `OUTPUT` terpisah.
For a data-free smoke test, run `codex/checks/check_training_notebook.py` in the project
Conda environment. It uses temporary synthetic train/dev/test inputs.

Setelah konfigurasi dipilih pada validation, set `RUN_TEST_EVALUATION = True`
pada cell terakhir. Cell itu membaca `OUTPUT/best.pt` dan menulis
`test_metrics.json` serta `test_predictions.jsonl` tanpa training ulang.

The notebook reports macro ROUGE-1/2/L F1 against `clean_summary` and supplementary
micro-F1 against the new oracle labels. Neither is a factuality metric. Test
must not select hyperparameters. ROUGE is already computed in the notebook;
the separate CLI below is an optional independent recheck.

Untuk mengukur ringkasan ekstraktif terhadap `clean_summary` setelah evaluasi
test menghasilkan `test_predictions.jsonl`:

```powershell
conda run --name generate_amr python -s scripts/liputan6/evaluate_rouge.py --predictions runs/pyg-gcn-top50000-factuality-oracle2/test_predictions.jsonl
```

Hasil ROUGE-1, ROUGE-2, dan ROUGE-L disimpan di
`runs/pyg-gcn-top50000-factuality-oracle2/test_rouge.json`. Skor adalah rata-rata F1 per artikel,
tanpa stemming. Ini mengukur overlap kata, bukan faktualitas.

### 1. `liputan6_to_csv.py`

Mengubah JSON canonical Liputan6 menjadi tabel input parser.

Default, satu baris per kalimat:

```powershell
conda run --name generate_amr python scripts/liputan6/liputan6_to_csv.py --mode sentence
```

Satu baris per artikel:

```powershell
conda run --name generate_amr python scripts/liputan6/liputan6_to_csv.py --mode article --output data/liputan6/processed/articles.csv
```

Input dan output custom:

```powershell
conda run --name generate_amr python scripts/liputan6/liputan6_to_csv.py --input D:\path\to\canonical --output D:\path\to\analysis_data.csv --mode sentence
```

Kolom mode `sentence` adalah `id`, `doc_id`, `split`, `sent_idx`, dan `text`.
Dateline `Liputan6.com, <kota>:` dibuang hanya dari kalimat pertama.

### 2. `build_smatch_adjacency.py`

Membaca graph AMR dari direktori `.txt` hasil ekstraksi (atau ZIP sebagai
fallback), mengelompokkan graph per dokumen, lalu menyimpan satu adjacency
matrix NumPy untuk setiap dokumen.

Train:

```powershell
conda run --name generate_amr python scripts/liputan6/build_smatch_adjacency.py --split train
```

Test:

```powershell
conda run --name generate_amr python scripts/liputan6/build_smatch_adjacency.py --split test
```

Dev:

```powershell
conda run --name generate_amr python scripts/liputan6/build_smatch_adjacency.py --split dev
```

Train dan test:

```powershell
conda run --name generate_amr python scripts/liputan6/build_smatch_adjacency.py --split both
```

Smoke test untuk 10 dokumen:

```powershell
conda run --name generate_amr python scripts/liputan6/build_smatch_adjacency.py --split train --max-documents 10
```

Sangat disarankan melakukan smoke test sebelum dev/test penuh:

```powershell
conda run --name generate_amr python scripts/liputan6/build_smatch_adjacency.py --split dev --max-documents 10
conda run --name generate_amr python scripts/liputan6/build_smatch_adjacency.py --split test --max-documents 10
```

Gunakan lokasi custom dan timpa matriks lama:

```powershell
conda run --name generate_amr python scripts/liputan6/build_smatch_adjacency.py --split train --train-zip D:\path\to\train.zip --output D:\path\to\adjacency_matrices --overwrite
```

Input default yang diprioritaskan:

```text
data/liputan6/amr_graphs/extracted/{train,dev,test}/**/*.txt
```

Jika direktori split tidak tersedia atau kosong, skrip memakai fallback:

```text
data/liputan6/amr_graphs/archives/{train,dev,test}.zip
```

Output default:

```text
data/liputan6/adjacency_matrices/{train,dev,test}/{doc_id}.npy
```

### 3. `check_extractive_vs_smatch.py`

Membandingkan ground-truth `extractive_summary` dengan pasangan SMATCH
tertinggi dan weighted degree setiap kalimat.

Train:

```powershell
conda run --name generate_amr python scripts/liputan6/check_extractive_vs_smatch.py --split train
```

Dev dan test:

```powershell
conda run --name generate_amr python scripts/liputan6/check_extractive_vs_smatch.py --split dev --output data/liputan6/processed/extractive_vs_smatch_dev.csv
conda run --name generate_amr python scripts/liputan6/check_extractive_vs_smatch.py --split test --output data/liputan6/processed/extractive_vs_smatch_test.csv
```

Batasi ke 100 dokumen:

```powershell
conda run --name generate_amr python scripts/liputan6/check_extractive_vs_smatch.py --split train --max-documents 100
```

Train dan test dengan output custom:

```powershell
conda run --name generate_amr python scripts/liputan6/check_extractive_vs_smatch.py --split both --output data/liputan6/processed/extractive_vs_smatch_all.csv
```

Lokasi input custom:

```powershell
conda run --name generate_amr python scripts/liputan6/check_extractive_vs_smatch.py --split dev --adjacency-root D:\path\to\adjacency_matrices --amr-root D:\path\to\extracted --source-root D:\path\to\canonical --output D:\path\to\result.csv
```

Jika beberapa skor maksimum hampir sama akibat presisi floating point, toleransi
tie dapat diatur:

```powershell
conda run --name generate_amr python scripts/liputan6/check_extractive_vs_smatch.py --split train --tie-tolerance 1e-6
```

Output default:

```text
data/liputan6/processed/extractive_vs_smatch.csv
```

Untuk Colab Enterprise, tersedia notebook self-contained
[`check_extractive_vs_smatch_colab.ipynb`](../../notebooks/liputan6/colab/check_extractive_vs_smatch_colab.ipynb).
Notebook tersebut mengimplementasikan logika analisis langsung di dalam cell
dan tidak memerlukan import skrip ini.

## Kaggle packaging

### Document AMRs to SQLite

Use the self-contained
[`documents_to_sqlite_kaggle.ipynb`](../../notebooks/liputan6/kaggle/documents_to_sqlite_kaggle.ipynb)
to convert one `.txt` per document into resumable SQLite storage. It preserves
sentence graph metadata and allows partial documents. See
[`documents_to_sqlite.md`](../../scripts/liputan6/documents_to_sqlite.md) for Kaggle setup,
incremental conversion, and the standalone CLI. Both maintained parsers use
this SQLite schema; set `PREV_DB` to the converted database to resume parsing.

### `prepare_kaggle_datasets.py`

Membuat ZIP `common/` dan `model_interface/` untuk notebook Kaggle:

```powershell
conda run --name generate_amr python scripts/prepare_kaggle_datasets.py
```

Output:

```text
artifacts/kaggle/amr-code-modules.zip
```

Opsional: buat ZIP checkpoint lokal dengan lokasi eksplisit:

```powershell
conda run --name generate_amr python scripts/prepare_kaggle_datasets.py --create-model --model-dir D:\path\to\checkpoint
```

Opsi `--create-model` wajib disertai `--model-dir` dan dapat menghasilkan file
beberapa GB. Default hanya membundel modul; tidak ada lagi path model/XLSum
hardcoded atau instruksi upload XLSum dalam workflow aktif.

## Pemeriksaan pengembang dan arsip

Helper validasi dipisahkan dari command pipeline ke [`../codex/`](../../codex/README.md).

```powershell
conda run --name generate_amr python codex/checks/check_project_layout.py
conda run --name generate_amr python codex/checks/verify_sqlite_parser_storage.py
conda run --name generate_amr python codex/checks/check_training_notebook.py
```

Generator notebook dan checker equivalence lama disimpan di
[`../archive/`](../../archive/README.md), bukan entry point aktif.

## Portable E016 Colab training

E021 repeats E019 with canonical `extractive_summary` labels. Prepare the
unchanged frozen cohort's labels using `prepare_builtin_labels.py --bundle
artifacts/colab_e016 --output artifacts/colab_e016/e021_builtin_labels.json`,
then run `train_colab_followups.py --experiment E021 --platform local --bundle
artifacts/colab_e016 --labels artifacts/colab_e016/e021_builtin_labels.json
--output runs/e021-layernorm-builtin-extractive-position16-s42` through the
dedicated Conda environment. Built-in indices are validated and retained without
a cap; output remains top-2. Positive class weight is recomputed from train
labels. References remain clean_summary for ROUGE. This trains from scratch,
retains best.pt only, and does not evaluate test.

The historical E019/E024 local checkpoint evaluator is now under `codex/audits/`.
See [Codex maintenance](../../codex/README.md#historical-evaluation-and-reporting-commands)
for its command and provenance-preservation behavior.

`liputan6/prepare_colab_e016.py` packages the frozen E007 train cohort and full
development split with verified SBERT features, AMR-derived adjacency, canonical
texts, and capped-two oracle labels. The portable runner
`liputan6/train_colab_e016.py --bundle <folder> --output <folder>` verifies input
hashes and reuses the notebook model/evaluation/training code for E016 (768 SBERT
features plus 16 sinusoidal position features). It requires a CUDA runtime and
preserves existing output directories. Only the development-selected `best.pt`
checkpoint is saved; logs, configuration, history, and development predictions
are saved alongside it. Test evaluation is disabled. Colab direct package
installation is authorized for this workflow; local commands still use the
`generate_amr` Conda environment.

`liputan6/train_colab_followups.py` reuses that verified bundle with
`--experiment E017` (position16 plus per-document mean context) or
`--experiment E018` (position16 plus the user-defined adaptive SMATCH graph).
E018 needs `smatch_adaptive.py` alongside the runner. It retains weights strictly
above the document's mean plus population SD over unique off-diagonal pairs,
including zeros. Each run needs its own `--output` directory and keeps only
`best.pt`; the E016 runner and archived E016 artifacts remain unchanged.

## Evaluation utilities

Menghitung SMATCH untuk file gold dan prediksi AMR:

```powershell
conda run --name generate_amr python archive/finetune/evaluation/eval_smatch.py path\to\gold.amr path\to\prediction.amr
```

Menghitung metrik generasi teks:

```powershell
conda run --name generate_amr python archive/finetune/evaluation/eval_gen.py --in-tokens path\to\prediction.txt --in-reference-tokens path\to\reference.txt
```

Utilitas pada `archive/finetune/evaluation/cdec-corpus/` berasal dari toolchain upstream
dan memerlukan shell/Perl. Utilitas tersebut bukan bagian dari pipeline aktif
Liputan6.

## E022: all AMR-complete train preparation

`liputan6/prepare_colab_all_amr.py` audits canonical train AMR completeness and
prepares an expanded Colab bundle without changing original adjacency files.
It retains E019's 50k cohort as a subset, appends the remaining complete IDs,
and builds identical cap-two greedy ROUGE-1 labels. Invalid SMATCH values fail
preparation by default. With the user-authorized `--exclude-invalid` policy,
documents failing data validation are excluded and recorded in
`excluded_invalid_documents.json`; no scores are clipped or source graphs repaired.

```powershell
conda run --name generate_amr python scripts/liputan6/prepare_colab_all_amr.py --audit-only
conda run --name generate_amr python scripts/liputan6/prepare_colab_all_amr.py --reuse-audit --build-missing --exclude-invalid
```

Output: `artifacts/colab_full_amr_training/`. A bundle is ready only after successful creation
of `bundle_manifest.json`. Original SQLite and adjacency files remain unchanged.

## E023: same E022 data, 20 epochs

Train from scratch on the exact E022 cohort. Only the epoch budget changes
(10 to 20); full dev selects best.pt. Test evaluation stays disabled. Existing
output checkpoints/configs are never overwritten.

```powershell
conda run --no-capture-output --name generate_amr python -u scripts/liputan6/train_colab_followups.py --bundle artifacts/colab_full_amr_training --output runs/e023-layernorm-all-amr-complete-20ep-position16-s42 --experiment E023 --platform local --reference-run runs/e022-layernorm-all-amr-complete-position16-s42
```

## E024 / E025: constant LR vs paper warmup schedule

Both start from scratch using the exact E022 bundle and ten epochs. Run E025
only after E024 completes successfully; never start them concurrently. The
runner validates the E022 protocol before applying the LR intervention.

```powershell
conda run --no-capture-output --name generate_amr python -u scripts/liputan6/train_colab_followups.py --bundle artifacts/colab_full_amr_training --output runs/e024-layernorm-all-amr-complete-lr1e-4-position16-s42 --experiment E024 --platform local --reference-run runs/e022-layernorm-all-amr-complete-position16-s42
conda run --no-capture-output --name generate_amr python -u scripts/liputan6/train_colab_followups.py --bundle artifacts/colab_full_amr_training --output runs/e025-layernorm-all-amr-complete-warmup4000-position16-s42 --experiment E025 --platform local --reference-run runs/e022-layernorm-all-amr-complete-position16-s42
```

E024 changes LR to constant1e-4. E025 uses peak1e-4 with linear warmup4000
optimizer updates, then inverse-square-root decay (paper Eq.6). E025 writes
`learning_rate_trace.json` and global update count/LR in each history entry.
Existing outputs are preserved; these commands are not resume/retry commands.
For the authorized automatic handoff, use its preserved runner snapshot under
`artifacts/e024-e025/`, not a subsequently modified maintained runner.

## E026: normalized sentence position, E024 protocol

Changes only position16 coordinates from integer sentence indices to
`i / max(n-1, 1)` in the same sinusoidal formula (base10000, no multiplier).
The raw768 features, input784, model parameters, original SMATCH, labels and
training protocol remain unchanged. Starts from scratch with constant LR1e-4,
ten epochs, full dev and no test. Requires completed E024 as its reference.

```powershell
conda run --no-capture-output --name generate_amr python -u scripts/liputan6/train_colab_followups.py --bundle artifacts/colab_full_amr_training --output runs/e026-layernorm-all-amr-complete-relative-position16-s42 --experiment E026 --platform local --reference-run runs/e024-layernorm-all-amr-complete-lr1e-4-position16-s42
```

Existing config/checkpoints are preserved; this is not a resume command.
Reproduction must use the saved runner as well as notebook: the runner builds
the new channels. A notebook-only feature rebuild would otherwise use absolute
positions. Rebuild E026 features with `make_relative_position_encoding` from
the saved runner and its recorded config, not the old notebook helper. The
E019-specific test evaluator is not an E026 evaluation command.

## E027: learned absolute position16, E024 protocol

Replaces fixed position16 with an embedding table, initialized from absolute
sinusoids, looked up inside forward and trained with the unchanged optimizer.
Table size is the maximum training-document sentence count only. Longer dev
or inference documents use the final position bucket without truncation.
Dropout remains0.3, LR remains constant1e-4, ten epochs, no test evaluation.

```powershell
conda run --no-capture-output --name generate_amr python -u scripts/liputan6/train_colab_followups.py --bundle artifacts/colab_full_amr_training --output runs/e027-layernorm-all-amr-complete-learned-position16-s42 --experiment E027 --platform local --reference-run runs/e024-layernorm-all-amr-complete-lr1e-4-position16-s42
```

Use the saved runner for reproduction. To restore its checkpoint factory, load
the saved notebook's imports/configuration/data-helpers/model-evaluation cells
into a scope, then call `install_learned_position_model(scope)` from the saved
runner, and `scope['model_from_config'](checkpoint['config'])` before strict
state-dict loading. Input graphs need int64 `sentence_position=arange(n)` per
document and raw768 plus placeholder16 channels. PyG must not offset positions.
The old notebook factory alone and E019-specific evaluator do not support this
new architecture. Do not run test evaluation without separate authorization.

## E028: fixed sinusoidal position32, E024 protocol

Recomputes standard absolute sinusoidal features with32 dimensions and
concatenates raw768 features (input800). All other E024 settings are retained.
Ten epochs, constant Adam LR1e-4, dropout0.3, no test evaluation.
Do not execute this again against an existing run; the current launch has an
immutable source and no-retry receipt under artifacts/e028.

```powershell
conda run --no-capture-output --name generate_amr python codex/checks/check_position32.py
conda run --no-capture-output --name generate_amr python codex/audits/report_experiment_runtimes.py
conda run --no-capture-output --name generate_amr python codex/checks/check_experiment_runtimes.py
```

Runtime outputs are artifacts/experiment_runtimes/RUNTIMES.md and runtimes.json.
See [EXPERIMENTS.md — Runtime and Resource Records](../../EXPERIMENTS.md#3-runtime-and-resource-records) for timing scope and approximate early-run durations.

## E029: original50k cohort with E024 settings

LayerNorm residual-concat GCN, fixed sinusoidal position16, constant Adam
LR1e-4, ten epochs, original E019 ranked50000 AMR-complete train IDs and full
dev10972; no test. Automatic class weight is recomputed for50k. Current run
and immutable no-retry receipt are runs/e029-layernorm-top50000-lr1e-4-position16-s42
and artifacts/e029. Do not relaunch into that output.

```powershell
conda run --no-capture-output --name generate_amr python codex/checks/check_e029.py
```

For a separately authorized fresh reproduction (choose a NEW output):

```powershell
conda run --no-capture-output --name generate_amr python -u artifacts/e029/train_colab_followups.py --bundle artifacts/colab_e016 --output runs/NEW_OUTPUT --experiment E029 --platform local --reference-run runs/e024-layernorm-all-amr-complete-lr1e-4-position16-s42
```

## E030-E040 sequential study

Current restart revision: artifacts/e030-e040-recovery2, started2026-10-15 via
launch_detached.ps1 using Windows WMI. --continue-after-cancel points at the
previous recovery1 sources, revalidates E030/E031 and archives interrupted
E032 before restarting E032 from scratch. This one-shot launch is reserved;
do not repeat it. Queue logs are runs/e030-e040/queue.restart2.stdout.log and
queue.restart2.stderr.log. Closing Codex does not stop this detached controller.
The computer must remain awake and powered on.

User-authorized recovery after completed E030's newline-only snapshot mismatch:
revision artifacts/e030-e040-recovery1 fixes byte preservation. Its controller
uses --continue-after-e030 artifacts/e030-e040 to verify/preserve E030 and start
E031. This launch is already reserved; do not repeat it. Original source/logs
and queue_status.before_e031_recovery.json preserve the initial failure.

Nine independent E024 candidates plus paired reference/challenger seed123 repeats.
Exact settings and checkpoint factory instructions: EXPERIMENT_PLAN_E030_E040.md.
Loss/graph/model implementation: liputan6/gcn_study_variants.py. The maintained
train_colab_followups.py accepts E030-E040 and E040-only --challenger-record.
The controller owns all worker launches; do not start workers concurrently.

```powershell
conda run --no-capture-output --name generate_amr python codex/checks/check_gcn_study.py
conda run --no-capture-output --name generate_amr python codex/checks/check_gcn_study_controller.py
conda run --no-capture-output --name generate_amr python codex/audits/preflight_gcn_study.py
conda run --no-capture-output --name generate_amr python -u artifacts/e030-e040/run_gcn_study.py --sources artifacts/e030-e040 --study runs/e030-e040
```

Last command is one-shot and reserved by the launch receipt; never relaunch the
existing study. Source hashes and passed preflight are required. No resume/retry.
Results/state are runs/e030-e040/{RESULTS.md,queue_status.json,seed_comparison.json}.
Failures stop continuation; test evaluation remains disabled.

## Training dan inference AMRBART (archived)

Wrapper Bash dan command training didokumentasikan di
[`archive/finetune/README.md`](../../archive/finetune/README.md). Folder ini sudah
diarsipkan; wrapper training/inference perlu dikembalikan ke layout asli atau
path-nya disesuaikan sebelum dipakai. Skrip tersebut memerlukan model,
dataset JSONL, GPU, dan shell Bash; jangan menganggapnya sebagai bagian dari
pipeline adjacency Liputan6.

### FLAG experimental adjacency (top 1,000 factuality)

See [build_flag_adjacency.md](../../scripts/liputan6/build_flag_adjacency.md) for the maintained FLAG Plan-C builder, separate experimental lock, sparse matrix format, and reproducible commands.

### FLAG BERT node features and word alignments

See [build_flag_bert_features.md](../../scripts/liputan6/build_flag_bert_features.md) for the maintained alignment and contextual BERT feature commands. Unresolved node alignments block feature publication.

### FLAG no-wiki graphs and hybrid BERT node features

See [build_flag_hybrid_bert_features.md](../../scripts/liputan6/build_flag_hybrid_bert_features.md) for the complete graph/node-feature bundle: sentence context for aligned nodes and processed-label BERT for unresolved nodes.

### E024 model on the FLAG pilot

See [train_flag_e024.md](../../scripts/liputan6/train_flag_e024.md) for the sentence-node supervision adapter, preparation checks, and explicit training-only mode.

### Paired E024 comparison: original vs hybrid FLAG

See [flag_e024_comparison.md](../../scripts/liputan6/flag_e024_comparison.md) for the locked train1000/dev500 cohort, matched-input preparation, two E024 training runs, and comparison report.
