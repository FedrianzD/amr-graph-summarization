# experiments/E001/runs/s42

Best dev epoch: 7.

| Folder | Holds | Files |
| --- | --- | --- |
| [`checkpoint/`](checkpoint/) | model weights (`best.pt` = best dev ROUGE-1 epoch) | `best.pt`, `last.pt` |
| [`config/`](config/) | training configuration, data manifests, locks, launch receipts | `config.json`, `split_manifest.json` |
| [`inputs/`](inputs/) | input checks, label/graph statistics, cached oracle labels | `dev_input_errors.json`, `missing_inputs.json`, `missing_train_adjacency.csv`, `oracle_cache`, `selected_train_factuality.csv`, `train_amr_eligibility_checked.csv` … |
| [`metrics/`](metrics/) | dev/test metrics, per-epoch history, training summary, timing | `history.json`, `training_summary.json` |
| [`predictions/`](predictions/) | per-document predictions / logits |  |
| [`logs/`](logs/) | training and launcher logs | `training.log` |
| [`source/`](source/) | frozen copies of the exact code that ran (`launch/` = launch bundle) | `train_gcn.source.ipynb` |
