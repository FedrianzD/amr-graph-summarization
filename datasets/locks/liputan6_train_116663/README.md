# Locked Liputan6 training selection

`split_manifest.json` is the authoritative list of the exact **116,663 training
IDs**, plus the existing validation/test IDs, in their original order. It uses
the JSON structure already consumed by the training loader.

`lock.json` records the manifest checksum, ordered training-ID checksum, counts,
and aggregate fingerprints of the original source articles and AMR rows. Keep
these two files together. A new cohort needs a new lock directory.

Before training, verify the exact manifest the run will consume:

```powershell
conda run --name generate_amr python scripts/liputan6/data/lock_training_dataset.py --manifest datasets/bundles/liputan6_full_116663/split_manifest.json
```

For a full source-content verification, also rehash the canonical articles and
AMR rows (slower):

```powershell
conda run --no-capture-output --name generate_amr python scripts/liputan6/data/lock_training_dataset.py --verify-inputs
```

On another machine, pass `--lock-dir`, `--manifest`, and, for full verification,
`--source-root` and `--database`. All selected documents must remain present;
missing inputs must stop training rather than shrink the cohort. The current
full-AMR training bundle already uses these exact ordered IDs and is checksum
verified by its existing training loader.

Programmatic loading for a new training entry point:

```python
from scripts.liputan6.lock_training_dataset import load_locked_train_ids

train_ids = load_locked_train_ids(
    "datasets/locks/liputan6_train_116663",
    manifest_path="datasets/bundles/liputan6_full_116663/split_manifest.json",
)
```

This fixes membership, order, and source-content identity. Reproducible model
results also require matching feature/adjacency files, labels, code, package
versions, seeds, and hardware behavior. Graph semantics are not evaluated here.

