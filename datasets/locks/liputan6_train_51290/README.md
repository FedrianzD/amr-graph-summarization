# Locked Liputan6 cohort: 51290 training documents

Train documents of [`liputan6_train_193702`](../liputan6_train_193702/README.md) with no sentence with an absent AMR entity, in the same order. Dev and test (10,972 each) are unchanged. Bundle: `liputan6_noabsent_51290`.

Made on 2026-11-28 with:

```powershell
conda run --name amr-graph-summarization python scripts/data/filter_absent_entities.py --max-share 0 --out noabsent.json
conda run --name amr-graph-summarization python scripts/data/lock_training_dataset.py --create --lock-dir datasets/locks/liputan6_train_51290 --manifest noabsent.json
```

Verify:

```powershell
conda run --name amr-graph-summarization python scripts/data/lock_training_dataset.py --lock-dir datasets/locks/liputan6_train_51290 --manifest datasets/drive_upload/liputan6_noabsent_51290/split_manifest.json
```
