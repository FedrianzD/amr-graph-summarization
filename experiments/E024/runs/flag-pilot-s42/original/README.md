# experiments/E024/runs/flag-pilot-s42/original

Best dev epoch: 10.

| Folder | Holds | Files |
| --- | --- | --- |
| [`checkpoint/`](checkpoint/) | model weights (`best.pt` = best dev ROUGE-1 epoch) | `best.pt` |
| [`config/`](config/) | training configuration, data manifests, locks, launch receipts | `config.json`, `split_manifest.json` |
| [`metrics/`](metrics/) | dev/test metrics, per-epoch history, training summary, timing | `dev_metrics.json`, `history.json`, `training_summary.json` |
| [`predictions/`](predictions/) | per-document predictions / logits | `dev_predictions.jsonl` |
| [`source/`](source/) | frozen copies of the exact code that ran (`launch/` = launch bundle) | `frozen_e024_model.py` |
