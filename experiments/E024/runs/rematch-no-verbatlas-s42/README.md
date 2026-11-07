# experiments/E024/runs/rematch-no-verbatlas-s42

E024 retrained with REMATCH graph similarity (no VerbAtlas mapping).

Best dev epoch: 4.

| Folder | Holds | Files |
| --- | --- | --- |
| [`checkpoint/`](checkpoint/) | model weights (`best.pt` = best dev ROUGE-1 epoch) | `best.pt` |
| [`config/`](config/) | training configuration, data manifests, locks, launch receipts | `bundle_manifest.json`, `config.json`, `e024_smatch_reference_config.json`, `model_parameters.json`, `reference_config.json`, `rematch_consumption.json` … |
| [`inputs/`](inputs/) | input checks, label/graph statistics, cached oracle labels | `rematch_build_report.json` |
| [`metrics/`](metrics/) | dev/test metrics, per-epoch history, training summary, timing | `dev_metrics.json`, `execution_timing.json`, `history.json`, `training_resources.json`, `training_summary.json` |
| [`predictions/`](predictions/) | per-document predictions / logits | `dev_predictions.jsonl` |
| [`logs/`](logs/) | training and launcher logs | `training.log` |
| [`source/`](source/) | frozen copies of the exact code that ran (`launch/` = launch bundle) | `build_wlk_adjacency.py`, `executed_training.py`, `launch`, `lock_training_dataset.py`, `rematch_adjacency_source_snapshot`, `train_colab_followups.py` … |
