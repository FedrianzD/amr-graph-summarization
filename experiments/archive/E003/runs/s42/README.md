# experiments/E003/runs/s42

Best dev epoch: 6.

| Folder | Holds | Files |
| --- | --- | --- |
| [`checkpoint/`](checkpoint/) | model weights (`best.pt` = best dev ROUGE-1 epoch) | `best.pt`, `last.pt` |
| [`config/`](config/) | training configuration, data manifests, locks, launch receipts | `config.json`, `split_manifest.json` |
| [`inputs/`](inputs/) | input checks, label/graph statistics, cached oracle labels | `dev_input_errors.json`, `missing_adjacency_ids.csv`, `missing_inputs.json`, `oracle_cache`, `selected_train_factuality.csv`, `test_input_errors.json` … |
| [`metrics/`](metrics/) | dev/test metrics, per-epoch history, training summary, timing | `history.json`, `preflight_summary.json`, `test_metrics.json`, `training_summary.json` |
| [`predictions/`](predictions/) | per-document predictions / logits | `test_predictions.jsonl` |
| [`logs/`](logs/) | training and launcher logs | `adjacency_generation.log`, `preflight.log`, `test_evaluation.log`, `training.log` |
| [`source/`](source/) | frozen copies of the exact code that ran (`launch/` = launch bundle) | `train_gcn.source.ipynb` |
