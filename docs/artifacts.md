# Artifact locations

Model checkpoints live in `runs/E###/<variant-or-seed>/`; generated inputs and
reports live here under `artifacts/E###/`. The full directory mapping
is in `runs/INDEX.csv` and `artifacts/INDEX.csv` from the repository root.

| What you need | Current location from repository root |
| --- | --- |
| Full-cohort E024 SMATCH checkpoint | `runs/E024/smatch-s42/best.pt` |
| Paired SMATCH/FLAG pilot checkpoints | `runs/E024/flag-pilot-s42/{original,hybrid}/best.pt` |
| Full-cohort prepared inputs, originally built for E022 and reused by E024 | `artifacts/E022/inputs/` |
| Earlier frozen E016 inputs | `artifacts/E016/inputs/` |
| Original paired dev1000 predictions | `artifacts/E024/flag-pilot/dev1000-predictions/` |
| Decoder comparison and logits | `artifacts/E024/flag-pilot/decoder-audit/` |
| Final subgroup report and inspected examples | `artifacts/E024/flag-pilot/error-review/` |
| Validation workbook sources | `artifacts/E024/flag-pilot/workbook/` |
| Final validation spreadsheets | `artifacts/E024/flag-pilot/workbook/final/` |
| Three-seed LEAD pilot study | `runs/studies/LEAD-bias-pilot3seeds/` and `artifacts/studies/LEAD-bias-pilot3seeds/` |
| E030 source and recovery history | `artifacts/E030/history/` |
| AMR preparation/merge/resume receipts | `artifacts/data-preparation/` |
| Runtime tables and research audits | `artifacts/reports/` |
| Parser module upload package | `artifacts/shared/kaggle-code/` |
| Supplied imports | `artifacts/imports/` |

Stopped batch-controller status and logs have been deleted. Their unique source
snapshots and analysis remain under `artifacts/E008/controller-source/` and
`artifacts/E030/history/`. Completed E030–E036 models remain in their own folders.

Compatibility junctions have been removed. Maintained commands use the physical
paths above. Frozen checkpoint/config/source bytes retain their original
provenance; the decoding audit resolves historical checkpoint paths explicitly.

Original Liputan6 articles and provided labels remain under `data/liputan6/`;
exact selections remain under `datasets/locks/`. See [the data guide](../data/README.md)
and [experiment record](../EXPERIMENTS.md) for cohort and method details.

The earlier approved cleanup removed 108 duplicate/scratch files (4.989 GiB).
Its receipt is `codex/reports/cleanup_2026-10-29.json`. The numbered-folder plan,
content verification, aliases and subsequent cache cleanup are recorded under
`codex/reports/numbered_experiment_layout_2026-10-29*`. Future cloud uploads can
split the verified complete input files again if necessary.
