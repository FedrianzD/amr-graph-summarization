# experiments/E010/runs/s42

Best dev epoch: 10.

| Folder | Holds | Files |
| --- | --- | --- |
| [`checkpoint/`](checkpoint/) | model weights (`best.pt` = best dev ROUGE-1 epoch) | `best.pt`, `last.pt` |
| [`config/`](config/) | training configuration, data manifests, locks, launch receipts | `config.json`, `experiment.json`, `frozen_cohort.json`, `model_parameters.json`, `split_manifest.json` |
| [`inputs/`](inputs/) | input checks, label/graph statistics, cached oracle labels | `dev_input_errors.json`, `dev_input_identity.json`, `missing_inputs.json`, `selected_train_factuality.csv`, `train_input_errors.json`, `train_input_identity.json` |
| [`metrics/`](metrics/) | dev/test metrics, per-epoch history, training summary, timing | `dev_diagnostics.json`, `dev_metrics.json`, `history.json`, `parent_comparison.json`, `run_status.json`, `training_resources.json` … |
| [`predictions/`](predictions/) | per-document predictions / logits | `dev_predictions.jsonl` |
| [`logs/`](logs/) | training and launcher logs | `training.log` |
| [`source/`](source/) | frozen copies of the exact code that ran (`launch/` = launch bundle) | `train_gcn.source.ipynb` |
