# Internal tools

Maintained user-facing commands live in [scripts](../scripts/README.md).
This folder contains internal checks and experiment-specific work.

| Folder | Purpose |
| --- | --- |
| `checks/` | [Regression and layout checks](checks/README.md) |
| `audits/` | Fixed-checkpoint evaluation, dataset audits, exports and historical report generators |
| `experiments/` | Self-contained internal studies and their execution state |
| `tools/` | Generators for maintained notebooks |
| `maintenance/` | Historical experiment-record maintenance |
| `legacy/` | [Retired internal tools](legacy/README.md) |
| `reports/` | Machine-readable maintenance receipts |

Run from the repository root with the `generate_amr` Conda environment:

```powershell
conda run --name generate_amr python codex/checks/check_project_layout.py
conda run --name generate_amr python codex/checks/check_training_dataset_lock.py
```

Evaluate a frozen E024 checkpoint using its saved protocol:

```powershell
conda run --no-capture-output --name generate_amr python codex/audits/evaluate_colab_checkpoint_local.py --run runs/E024/smatch-s42
```

This evaluator preserves existing outputs. Saved test predictions can be checked
with `codex/checks/rescore_saved_test.py --run <run>`.

The dev1000 paired exporter is `audits/export_flag_validation_predictions.py`.
It uses pilot checkpoints and prepared FLAG inputs, not full-cohort E024 weights.
LEAD-bias saved-logit tools are `audits/audit_lead_bias_decoding.py` and
`audits/analyze_lead_bias_followup.py`; their reports are indexed under
[the artifact guide](../docs/artifacts.md). A separate training study, with its own
protocol/state, lives in `experiments/lead_bias_study/`.

Frozen source copies stay with their original run or input directory. Internal
audit scripts are not required to execute the standalone cloud notebooks.
Temporary previews, editor dumps and duplicate report drafts are disposable;
keep final reports, input fingerprints, cohort records and measured results.

The full-cohort M1 LEAD-bias study is run with:

```powershell
conda run --no-capture-output --name generate_amr python codex/experiments/full_cohort_lead_bias.py
```

It keeps the LEAD-2/E024 comparisons and E056–E058 checkpoints/results together
in `runs/full-cohort-lead-bias/` and records verified validation scores in
`EXPERIMENTS.md`. It uses the existing full-cohort lock, seed 42, and no FLAG
or test evaluation. Existing completed stages must pass checksum checks.

The learned-position/dropout follow-up reuses E027 and trains E059/E060:

```powershell
conda run --no-capture-output --name generate_amr python codex/experiments/full_cohort_position_followup.py
conda run --name generate_amr python codex/checks/check_full_cohort_position_followup.py --results
```

Its separate provenance, raw/cleaned comparisons and checkpoints stay under
`runs/full-cohort-lead-bias/position-followup/`. It preserves the completed
parent study, uses the same cohort/oracle labels/seed, and excludes gates and FLAG.

The all-recorded validation cleanup audit adds raw/cleaned ROUGE columns to
`EXPERIMENTS.md` using `codex/audits/cleanup_all_recorded_experiments.py`.
It preserves original runs; E001–E007 need frozen-checkpoint inference only
because predictions were not saved. Evidence is under `runs/all-experiment-cleanup/`.
Verify completed output with `conda run --name generate_amr python codex/checks/check_all_recorded_cleanup.py --results`.
