# Locked Liputan6 cohort: 193,702 training documents

`split_manifest.json` is the authoritative list of the exact **193,702 training IDs**, plus the unchanged validation (10,972) and test (10,972) IDs. `lock.json` records the manifest checksum, the ordered training-ID checksum, counts, and fingerprints of the canonical source articles and AMR rows. Keep the two files together. This lock does not replace [`liputan6_train_116663`](../liputan6_train_116663/README.md), which stays the reference for the older full-cohort experiments.

**Selection:** every train document with a complete AMR graph (one graph per source sentence) and a valid SMATCH matrix, no factuality cutoff. The first 116,663 IDs are the 116,663-document lock in its original order; the remaining 77,039 follow, sorted by (length, ID). Dev and test are identical to the older lock.

**Excluded (181 train documents):** 150 whose parser failed on some sentences and 31 whose SMATCH matrix contains scores above 1 (duplicate triples in the parsed graphs). They are listed in `data/liputan6/adjacency_matrices/train_missing_documents.txt` and in the bundle's `coverage_report.json`.

- `split_manifest.json` SHA-256: `2b63fa6b637047387b28fd54640e32dd4351c04e6b506569d3677affd814f7f8`
- `lock.json` SHA-256: `534910fe2aa101dd833a37b3d24b2a89242c9ab26d3304ef113896491f4e092e`
- Train sentences: 2,450,990.

Verify the manifest a run will consume:

```powershell
conda run --name generate_amr python scripts/liputan6/data/lock_training_dataset.py --lock-dir datasets/locks/liputan6_train_193702 --manifest datasets/bundles/liputan6_full_193702/split_manifest.json
```

Add `--verify-inputs` to rehash the canonical articles and AMR rows (slower). Any selected document with a missing input must stop training rather than shrink the cohort. Created with `--create` from `lock_training_dataset.py`, which now takes the cohort size from the manifest.
