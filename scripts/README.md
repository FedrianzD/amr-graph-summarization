# Pipeline commands

Run commands from the repository root using `conda run --name generate_amr`.
Use each script's `--help` for current options. Results/cohorts are recorded in
[EXPERIMENTS.md](../EXPERIMENTS.md); data locations are in [data/README.md](../data/README.md).

## Code layout

| Folder | Contents |
| --- | --- |
| `liputan6/data/` | Liputan6 → CSV/SQLite, cohort lock, label freezing, adjacency compression |
| `liputan6/graphs/` | Sentence-graph similarity: SMATCH, adaptive SMATCH, WLK, REMATCH |
| `liputan6/flag/` | FLAG pilot: AMR alignment, BERT/hybrid node features, FLAG training and paired comparison |
| `liputan6/gcn/` | GCN extractive summarizer: input bundles, trainer, study controllers, ROUGE evaluation |
| `liputan6/project_layout.py` | Shared helpers: script-group import paths and the run-folder layout (`run_file`, `organize_run`) |

Scripts still import each other by bare module name (so the same files also run when copied
flat into a run's `source/` folder or an input bundle). Training writes to `experiments/E###/runs/<variant>/`
and sorts the finished run into `checkpoint/ config/ inputs/ metrics/ predictions/ logs/ source/`.

## Full-cohort E024 workflow

The full cohort is **116,663 train / 10,972 dev / 10,972 test**. Preserve its exact
ordered IDs. This is separate from the 1,000-document FLAG/LEAD pilot.

1. Verify the intended manifest:

   ```powershell
   conda run --name generate_amr python scripts/liputan6/data/lock_training_dataset.py --manifest datasets/bundles/liputan6_full_116663/split_manifest.json
   ```

   Add `--verify-inputs` to check canonical article and AMR fingerprints.

2. Use the existing complete inputs under `datasets/bundles/liputan6_full_116663/`.
   `build_full_cohort_bundle.py` is the historical E022/E024 input builder; it depends
   on earlier frozen inputs. Do not run it to redefine cohort membership.

3. To reproduce E024 in a **new** output directory:

   ```powershell
   conda run --no-capture-output --name generate_amr python scripts/liputan6/gcn/train_gcn.py --bundle datasets/bundles/liputan6_full_116663 --output experiments/E024/runs/NEW_RUN --experiment E024 --platform local --reference-run experiments/E022/runs/s42
   ```

   The loader reads saved oracle labels; it does not relabel every epoch.
   Existing checkpoints/results must not be overwritten. Training does not
   automatically authorize test-based model selection.

## Input preparation and evaluation

| Task | Command or guide |
| --- | --- |
| Canonical articles to sentence table | `liputan6/data/liputan6_to_csv.py --mode sentence` |
| AMR parsing on Kaggle/GCP | [Environment-specific notebooks](../notebooks/liputan6/README.md) |
| Document AMR text to SQLite | [Converter guide](liputan6/data/documents_to_sqlite.md) |
| SMATCH adjacency from sentence AMRs | `liputan6/graphs/build_smatch_adjacency.py --help` |
| Incremental SMATCH from SQLite | `liputan6/data/smatch_sqlite_batches.py --help` |
| Compress adjacency files | `liputan6/data/npy_to_npz.py --help` |
| Dataset-label versus graph analysis | `liputan6/graphs/check_extractive_vs_smatch.py --help` |
| Evaluate saved summaries | `liputan6/gcn/evaluate_rouge.py --help` |
| Freeze dataset-provided labels for an existing cohort | `liputan6/data/prepare_builtin_labels.py --help` |
| Count non-article text (datelines, reporter credits, "Baca juga", fragments) | `liputan6/data/scan_boilerplate.py --help`; regexes are listed in its `PATTERNS` table and recorded in each `report.json`; the console table and `counts.csv` give both matching sentences and distinct documents |
| Clean selected/model-output sentences and rescore ROUGE with switchable patterns | `liputan6/data/clean_summary.py --help`; rules are in `liputan6/data/cleaning_rules.json` |
| Package custom parser modules | `prepare_kaggle_datasets.py --help` |
| WLK graph variant | [WLK guide](liputan6/graphs/build_wlk_adjacency.md) |
| REMATCH graph variant | [REMATCH guide](liputan6/graphs/build_rematch_adjacency.md) |

## FLAG pilot (1,000 training articles)

This is a separate historical comparison, not full-cohort E024 training.

- [FLAG adjacency](liputan6/flag/build_flag_adjacency.md)
- [BERT node features](liputan6/flag/build_flag_bert_features.md)
- [No-wiki graphs and hybrid features](liputan6/flag/build_flag_hybrid_bert_features.md)
- [FLAG training](liputan6/flag/train_flag_e024.md)
- [Paired SMATCH/FLAG comparison](liputan6/flag/flag_e024_comparison.md)

## Internal tools and historical protocols

[Internal tools](../tools/README.md) contain checks, reusable audits,
notebook generators and experiment-specific studies. The local `train_gcn.ipynb`
is a historical 50,000-document pilot entry point, not the default full cohort.

Older settings and dated one-shot launch/recovery instructions are preserved in
[the archived command reference](../archive/notes/commands_before_cleanup_2026-10-29.md)
and [experiment plans](../archive/README.md). They are historical records; do not
relaunch an old queue from an archived receipt. Active study state stays with
its current controller and run directory.
