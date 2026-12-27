# Locked Liputan6 cohort: 130531 training documents

Train documents of [`liputan6_train_193702`](../liputan6_train_193702/README.md) with at most 20% of sentences with an absent AMR entity, in the same order. Dev and test (10,972 each) are unchanged. Bundle: `liputan6_absent20_130531`.

Made on 2026-11-28 with:

```powershell
conda run --name amr-graph-summarization python scripts/data/filter_absent_entities.py --max-share 0.2 --out absent20.json
conda run --name amr-graph-summarization python scripts/data/lock_training_dataset.py --create --lock-dir datasets/locks/liputan6_train_130531 --manifest absent20.json
```

Verify:

```powershell
conda run --name amr-graph-summarization python scripts/data/lock_training_dataset.py --lock-dir datasets/locks/liputan6_train_130531 --manifest datasets/drive_upload/liputan6_absent20_130531/split_manifest.json
```
