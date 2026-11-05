# Pipeline commands

Run commands from the repository root using `conda run --name generate_amr`.
Use each script's `--help` for current options. Results/cohorts are recorded in
[EXPERIMENTS.md](../EXPERIMENTS.md); data locations are in [data/README.md](../data/README.md).

## Full-cohort E024 workflow

The full cohort is **116,663 train / 10,972 dev / 10,972 test**. Preserve its exact
ordered IDs. This is separate from the 1,000-document FLAG/LEAD pilot.

1. Verify the intended manifest:

   ```powershell
   conda run --name generate_amr python scripts/liputan6/lock_training_dataset.py --manifest artifacts/E022/inputs/split_manifest.json
   ```

   Add `--verify-inputs` to check canonical article and AMR fingerprints.

2. Use the existing complete inputs under `artifacts/E022/inputs/`.
   `prepare_colab_all_amr.py` is the historical E022/E024 input builder; it depends
   on earlier frozen inputs. Do not run it to redefine cohort membership.

3. To reproduce E024 in a **new** output directory:

   ```powershell
   conda run --no-capture-output --name generate_amr python scripts/liputan6/train_colab_followups.py --bundle artifacts/E022/inputs --output runs/E024/NEW_RUN --experiment E024 --platform local --reference-run runs/E022/s42
   ```

   The loader reads saved oracle labels; it does not relabel every epoch.
   Existing checkpoints/results must not be overwritten. Training does not
   automatically authorize test-based model selection.

## Input preparation and evaluation

| Task | Command or guide |
| --- | --- |
| Canonical articles to sentence table | `liputan6/liputan6_to_csv.py --mode sentence` |
| AMR parsing on Kaggle/GCP | [Environment-specific notebooks](../notebooks/liputan6/README.md) |
| Document AMR text to SQLite | [Converter guide](liputan6/documents_to_sqlite.md) |
| SMATCH adjacency from sentence AMRs | `liputan6/build_smatch_adjacency.py --help` |
| Incremental SMATCH from SQLite | `liputan6/smatch_sqlite_batches.py --help` |
| Compress adjacency files | `liputan6/npy_to_npz.py --help` |
| Dataset-label versus graph analysis | `liputan6/check_extractive_vs_smatch.py --help` |
| Evaluate saved summaries | `liputan6/evaluate_rouge.py --help` |
| Freeze dataset-provided labels for an existing cohort | `liputan6/prepare_builtin_labels.py --help` |
| Package custom parser modules | `prepare_kaggle_datasets.py --help` |
| WLK graph variant | [WLK guide](liputan6/build_wlk_adjacency.md) |
| REMATCH graph variant | [REMATCH guide](liputan6/build_rematch_adjacency.md) |

## FLAG pilot (1,000 training articles)

This is a separate historical comparison, not full-cohort E024 training.

- [FLAG adjacency](liputan6/build_flag_adjacency.md)
- [BERT node features](liputan6/build_flag_bert_features.md)
- [No-wiki graphs and hybrid features](liputan6/build_flag_hybrid_bert_features.md)
- [FLAG training](liputan6/train_flag_e024.md)
- [Paired SMATCH/FLAG comparison](liputan6/flag_e024_comparison.md)

## Internal tools and historical protocols

[Codex tools](../codex/README.md) contain checks, one-off evaluation/export,
notebook generators and experiment-specific studies. The local `train_gcn.ipynb`
is a historical 50,000-document pilot entry point, not the default full cohort.

Older settings and dated one-shot launch/recovery instructions are preserved in
[the archived command reference](../archive/notes/commands_before_cleanup_2026-10-29.md)
and [experiment plans](../archive/README.md). They are historical records; do not
relaunch an old queue from an archived receipt. Active study state stays with
its current controller and run directory.
