# experiments/E024/runs/flag-pilot-s42

FLAG pilot on a 1,000-document training cohort: `original` vs `hybrid` BERT word features.

| Folder | Holds | Files |
| --- | --- | --- |
| [`config/`](config/) | training configuration, data manifests, locks, launch receipts | `split_manifest.json` |
| [`inputs/`](inputs/) | input checks, label/graph statistics, cached oracle labels | `comparison_inputs.json`, `sentence_labels.json` |
| [`metrics/`](metrics/) | dev/test metrics, per-epoch history, training summary, timing | `comparison.md`, `comparison_report.json` |
| [`logs/`](logs/) | training and launcher logs | `training.log` |
| [`source/`](source/) | frozen copies of the exact code that ran (`launch/` = launch bundle) | `frozen_e024_decoder.py`, `run_flag_e024_comparison.source.py`, `verify_flag_e024_comparison.py` |

Sub-runs: [`hybrid/`](hybrid/), [`original/`](original/)
