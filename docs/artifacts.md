# Artifact locations

Everything an experiment produced lives under `experiments/E###/` (runs, inputs, analyses,
history); cross-experiment studies live under `studies/`. `artifacts/` now holds only
non-experiment outputs. `experiments/INDEX.csv` maps every folder to its previous location;
the indexes used before 2026-11-06 are kept in `experiments/previous-index/`.

| What you need | Current location from repository root |
| --- | --- |
| Full-cohort E024 SMATCH checkpoint | `experiments/E024/runs/smatch-s42/checkpoint/best.pt` |
| Paired SMATCH/FLAG pilot checkpoints | `experiments/E024/runs/flag-pilot-s42/{original,hybrid}/checkpoint/best.pt` |
| Full-cohort prepared inputs, originally built for E022 and reused by E024 | `datasets/bundles/liputan6_full_116663/` |
| Earlier frozen E016 inputs | `experiments/archive/E016/inputs/` |
| Original paired dev1000 predictions | `experiments/E024/analyses/flag-pilot/dev1000-predictions/` |
| Decoder comparison and logits | `experiments/E024/analyses/flag-pilot/decoder-audit/` |
| Final subgroup report and inspected examples | `experiments/E024/analyses/flag-pilot/error-review/` |
| Validation workbook sources | `experiments/E024/analyses/flag-pilot/workbook/` |
| Final validation spreadsheets | `experiments/E024/analyses/flag-pilot/workbook/final/` |
| Three-seed LEAD pilot study (cancelled 2026-11-06, see its CANCELLED.md) | `studies/lead-bias-pilot-3seeds/runs/` and `studies/lead-bias-pilot-3seeds/analyses/` |
| E030–E040 study controller and recovery history | `experiments/archive/E030/history/` |
| AMR preparation/merge/resume receipts | `artifacts/data-preparation/` |
| Runtime tables and research audits | `artifacts/reports/` |
| Parser module upload package | `artifacts/kaggle-uploads/` |
| Supplied imports | `artifacts/third-party-references/` |

Stopped batch-controller status and logs have been deleted. Their unique source
snapshots and analysis remain under `experiments/archive/E008/history/e008-e015-study-controller/` and
`experiments/archive/E030/history/`. Completed E030–E036 models remain in their own folders.

Compatibility junctions have been removed. Maintained commands use the physical
paths above. Frozen checkpoint/config/source bytes retain their original
provenance; the decoding audit resolves historical checkpoint paths explicitly.

Original Liputan6 articles and provided labels remain under `data/liputan6/`;
exact selections remain under `datasets/locks/`. See [the data guide](../data/README.md)
and [experiment record](../EXPERIMENTS.md) for cohort and method details.

The earlier approved cleanup removed 108 duplicate/scratch files (4.989 GiB).
Its receipt is `archive/reports/cleanup_2026-10-29.json`. The numbered-folder plan,
content verification, aliases and subsequent cache cleanup are recorded under
`archive/reports/numbered_experiment_layout_2026-10-29*`. Future cloud uploads can
split the verified complete input files again if necessary.
