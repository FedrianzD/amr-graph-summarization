# Script placement review

Audited active Python commands and support modules under `scripts/`, shared
modules under `common/` and `model_interface/`, and the retired scripts under
`archive/`. Classification is based on purpose and dependencies, not whether
the filename contains `check` or whether the file has an argparse interface.

## Relocated internal code

| Previous location | Current location | Reason |
| --- | --- | --- |
| `scripts/liputan6/evaluate_colab_checkpoint_local.py` | `codex/audits/evaluate_colab_checkpoint_local.py` | Frozen E019/E024 evaluation with specific historical run contracts. |
| `scripts/liputan6/export_flag_validation_predictions.py` | `codex/audits/export_flag_validation_predictions.py` | Fixed paired-checkpoint and dev-prefix error-analysis export. |
| `scripts/liputan6/report_experiment_runtimes.py` | `codex/audits/report_experiment_runtimes.py` | Historical report over a hardcoded experiment registry. |
| `archive/scripts/check_gcn_equivalence.py` | `codex/legacy/check_gcn_equivalence.py` | Disabled one-off model-equivalence check. |
| `archive/scripts/build_training_notebook.py` | `codex/legacy/build_training_notebook.py` | Disabled internal notebook generator. |
| `archive/finetune/sandbox.py` | `codex/legacy/amrbart_tokenizer_sandbox.py` | Single-example tokenizer scratch script. |
| `archive/finetune/postprocess.py` | `codex/legacy/amrbart_postprocess_example.py` | Hardcoded external evaluation-folder decoding example. |
| `archive/finetune/debug-eval.sh` | `codex/legacy/amrbart_debug_eval.sh` | Single fixed-model/dataset debug wrapper. |

## Retained core commands and support code

- `evaluate_rouge.py`: reusable evaluator with configurable predictions,
  canonical source, dev/test split, and output path.
- `check_extractive_vs_smatch.py`: maintained cross-split dataset analysis CLI
  with configurable inputs; also provided as a standalone Colab workflow.
- `lock_training_dataset.py`: required cohort-lock creation/verification command
  in the preparation/training contract, not a disposable verification script.
- Conversion, packaging, SMATCH/FLAG graph construction, BERT feature generation,
  alignment, and label preparation commands: pipeline input production.
- Training runners, experiment controllers, and their helper modules: maintained
  training workflows used by the environment-specific notebooks and documented
  experiment queues. Experiment IDs in names do not by themselves make these
  one-off verification tools.
- `common/` and `model_interface/`: imported application/library code.
- Retired AMRBART/dense training and evaluation code under `archive/`: historical
  application code, rather than newly created one-off agent verification code.

Frozen source snapshots under `runs/` and `artifacts/`, and generated export
sidecars under `outputs/`, remain with their original evidence. They are not
maintained entry points and are not rewritten during this relocation.
