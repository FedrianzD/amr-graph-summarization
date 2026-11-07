# experiments/E019/runs/s42

Best dev epoch: 5.

| Folder | Holds | Files |
| --- | --- | --- |
| [`checkpoint/`](checkpoint/) | model weights (`best.pt` = best dev ROUGE-1 epoch) | `best.pt` |
| [`config/`](config/) | training configuration, data manifests, locks, launch receipts | `bundle_manifest.json`, `config.json`, `download_provenance.json`, `model_parameters.json`, `split_manifest.json` |
| [`inputs/`](inputs/) | input checks, label/graph statistics, cached oracle labels | `oracle_cache`, `test_input_errors.json`, `test_input_identity.json` |
| [`metrics/`](metrics/) | dev/test metrics, per-epoch history, training summary, timing | `dev_metrics.json`, `history.json`, `test_evaluation.json`, `test_metrics.json`, `test_rouge_verified.json`, `training_resources.json` … |
| [`predictions/`](predictions/) | per-document predictions / logits | `dev_predictions.jsonl`, `test_predictions.jsonl` |
| [`logs/`](logs/) | training and launcher logs | `training.log` |
| [`source/`](source/) | frozen copies of the exact code that ran (`launch/` = launch bundle) | `executed_training.py`, `train_colab_followups.py`, `train_gcn.source.ipynb` |
