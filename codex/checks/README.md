# Codex checks

REMATCH no-VerbAtlas checks (hand scores, exact pinned upstream pair scores,
direction/inverse-role behavior, disabled mapping, and source-pin rejection):

```powershell
conda run --name generate_amr python codex/checks/check_rematch_adjacency.py
```

WLK training input checks (exact replacement, complete consumption, sentence
order, changed/missing canonical articles and AMRs, corrupt archives and
matrices, and cohort mismatch):

```powershell
conda run --name generate_amr python codex/checks/check_wlk_training_inputs.py
```

WLK adjacency checks (hand-calculated histogram/refinement scores, AMR
renaming and inverse-role invariance, edge direction, literals, reentrancy,
and fail-closed SQLite sentence/metadata coverage):

```powershell
conda run --name generate_amr python codex/checks/check_wlk_adjacency.py
```

Locked training-cohort checks (uses the saved JSON, no training):

```powershell
conda run --name generate_amr python codex/checks/check_training_dataset_lock.py
```

Checks the exact 116,663 ordered IDs and rejects changed order, split leakage,
modified JSON files and missing lock files.

SQLite-to-NPZ adjacency checkpoint checks:

```powershell
conda run --no-capture-output --name generate_amr python codex/checks/check_smatch_sqlite_batches.py
```

Uses real SMATCH on a small SQLite fixture to check sentence ordering, per-batch
merges, preserved existing matrices, NPZ resume, pending source signatures,
incomplete graphs, failed merges, and successful results in a mixed-error batch.
Also regenerates/syntax-checks both standalone GCP and Kaggle notebooks.

E041–E055 checks (synthetic data, no full training):

```powershell
conda run --no-capture-output --name generate_amr python codex/checks/check_colab_study.py
conda run --no-capture-output --name generate_amr python codex/checks/check_colab_study_controller.py
```

The first verifies all fifteen variants, ten-epoch smoke training, strict reload,
RNG preservation, graph ties and Colab portability, then rebuilds the notebook.
The second checks stop-on-failure and refusal to overwrite incomplete/corrupt runs.

Run from the project root using the existing `generate_amr` environment:

```powershell
conda run --name generate_amr python codex/checks/check_project_layout.py
conda run --name generate_amr python codex/checks/verify_sqlite_parser_storage.py
conda run --name generate_amr python codex/checks/verify_sqlite_conversion.py
conda run --name generate_amr python codex/checks/verify_npz_conversion.py
conda run --name generate_amr python codex/checks/verify_sqlite_smatch_generation.py
conda run --name generate_amr python codex/checks/check_training_notebook.py
```

The layout check verifies Python syntax, notebook schemas and active code-cell
syntax, local documentation links, and import paths in a temporary module ZIP.
It does not execute cloud notebook cells or download a model.

The parser storage check uses synthetic graphs in a temporary directory (no
model/GPU download). It executes both notebooks' actual storage and dataset
code, testing converter compatibility, text migration, metadata, split isolation,
partial-document resume, and batch rollback.

The SQLite conversion check covers metadata/triple preservation, numeric
sentence order, partial documents, incremental reruns, conflicts, malformed
inputs, and rollback of a failed batch. It uses only synthetic graphs.

The NPZ conversion check covers variable matrix sizes, dtypes and byte order,
document IDs, exact preservation, optional source retention, verified deletion,
changed-source protection, duplicate/invalid input rejection, and protection of
existing output when conversion fails.

The SQLite SMATCH check computes actual scores on tiny synthetic graphs,
checks exact canonical index coverage and sentence ordering, and verifies that
NPZ merges preserve old member bytes, retain a backup, reject conflicting keys,
and safely reuse identical additions. It does not access real dataset files.

The training check needs PyTorch Geometric but no real dataset. It executes
the training notebook on synthetic train/dev/test fixtures in a temporary
directory for one epoch. It verifies continuous factuality ranking and ties,
exclusion of higher-scored incomplete and equal-count misaligned AMR documents,
sequential feature shards and NPZ loading (with NPY fallback),
split isolation, greedy labels and cache invalidation, graph minibatching,
trigram blocking, dev-ROUGE checkpoint selection, test prediction output,
missing-selected-input failure, and atomic checkpoints. It does not train on
the real train/dev/test datasets or write permanent run outputs.

Experiment variants and queue safeguards:

```powershell
conda run --name generate_amr python codex/checks/check_experiment_queue.py
```

Checks all five model variants, parameter counts, isolated document pooling,
single-node/disconnected graphs, SMATCH attention gradients, legacy architecture
compatibility when archived sources are available, preset isolation, challenger
freezing, process locks, fail-stop ordering, and rejection of incomplete outputs.

## Position16 follow-up checks

`check_learned_position.py` validates E027 train-only table sizing, identical
base initialization, trainable table gradients/updates, no PyG position offsets,
batch isolation, overflow without truncation, unchanged E024 training protocol,
ten-epoch synthetic execution and finite strict checkpoint reload.

```powershell
conda run --no-capture-output --name generate_amr python codex/checks/check_learned_position.py
```

`check_relative_position.py` validates E026's normalized sinusoidal positions,
singleton/empty documents, unchanged raw features and 534,273 parameter count,
exact E024 protocol/cohort guard rejection, RNG preservation during parent
validation, and real ten-epoch synthetic training with finite checkpoint reload.

```powershell
conda run --no-capture-output --name generate_amr python codex/checks/check_relative_position.py
```

`check_learning_rate_followups.py` checks E024/E025 against the exact E022
cohort and protocol, rejects drift, validates paper Eq.6 boundary values and
observes the actual Adam learning rate on each synthetic update across epochs.
Both synthetic training protocols must produce finite reloadable checkpoints.

```powershell
conda run --no-capture-output --name generate_amr python codex/checks/check_learning_rate_followups.py
```

`check_extended_training.py` checks the E023 epoch-only change against E022,
rejects cohort/optimizer/decoding drift and executes a synthetic 20-epoch
training run with finite checkpoint reload:

```powershell
conda run --name generate_amr python codex/checks/check_extended_training.py
```

`check_all_amr_preparation.py` checks E022's exact AMR index completeness,
canonical-train membership, retained parent cohort and disjoint splits. It
verifies that new greedy labels match frozen E019 and that its architecture
still has 534,273 parameters. Run with:

```powershell
conda run --name generate_amr python codex/checks/check_all_amr_preparation.py
```

`check_builtin_labels.py` checks canonical extractive index validation, rejects
duplicates and invalid types/ranges, preserves empty labels and >2 positives.

`check_document_context.py` verifies document isolation in a multi-graph batch,
the 598,785-parameter context scorer, and gradient flow through the context head.
`check_smatch_adaptive.py` verifies the strict mean-plus-population-SD filter,
zero-score inclusion, diagonal exclusion, unchanged weights, and degenerate cases.
Run both through `conda run --name generate_amr python codex/checks/<script>.py`.

E030-E040 checks:

```powershell
conda run --no-capture-output --name generate_amr python codex/checks/check_gcn_study.py
conda run --no-capture-output --name generate_amr python codex/checks/check_gcn_study_controller.py
```

These cover hand-calculated loss values, graph ties/symmetry, deterministic edge
removal, batch isolation, baseline equivalence, ten-epoch synthetic runs, strict
checkpoint reloads, selection ties, failure-stop/duplicate rejection, and paired
bootstrap values/identity. The real-data GPU check is
codex/audits/preflight_gcn_study.py; it saves measured feasibility results.

The E037–E055 Colab notebook is checked with `check_colab_shared_session.py`
(one-time data load, shared-tensor/graph isolation and pre-replication challenger
selection), `check_colab_notebook_payload.py` (embedded sources and shard staging),
and `check_colab_study.py` (synthetic training and checkpoint reloads).

`check_local_study_notebook.py` checks the local notebook's kernel guard, identical
19 experiment sections, local provenance, shared-data initialization and rejection
of changed historical candidate evidence without launching training.
