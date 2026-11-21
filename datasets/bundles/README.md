# Prepared training bundles

Standalone prepared inputs. Experiments do not own these folders. Each experiment README
states which bundle it used. The data files are local and Git-ignored; only this README is tracked.

## `liputan6_full_116663/`

Train and dev tensors for the [locked full cohort](../locks/liputan6_train_116663/README.md):
116,663 train documents and 10,972 dev documents.

| Part | Contents |
| --- | --- |
| `train_*.pt`, `dev_*.pt` | One record per document: `id`, `embeddings` (768-d SBERT), `adjacency` (SMATCH), `sentences`, `reference`, `gold` (saved oracle labels), `oracle_signature` |
| `split_manifest.json` | Train/dev/test IDs read by the loaders; must match the lock exactly |
| `bundle_manifest.json` | SHA-256 of every part |
| `oracle_cache/`, `adjacency/` | Label cache and per-document matrices used to build the bundle |
| Launch files (`stage_and_launch.py`, `local_launch_receipt.json`, ...) | Records of how the bundle was prepared for E022, kept unchanged |

The train shards are not in manifest order, so loaders must order documents by the manifest.
The test split is not in this bundle. Its inputs are `data/liputan6/features/test.pt`,
`data/liputan6/adjacency_matrices/test.npz` and the canonical JSON files.

- `split_manifest.json` SHA-256: `119ba3ae61cfd1d8f8d4ebb37d71a0899a74ca5482c66cc232b7d9fb02f0bf5d`
- `bundle_manifest.json` SHA-256: `7aabc553dce5016bb23679adc4f5a7714b4aefb2bf1ad23edc0d75c47f7a2be5`

Built for E022 by `scripts/liputan6/gcn/build_full_cohort_bundle.py`. Used by E022, E023, E024
(all three variants), E025–E028 and E030–E036, and read by the IndoT5 abstractive notebook. Older
records mention `experiments/E022/inputs`; `tools/audits/experiment_paths.py` resolves that path to
this folder.

## `liputan6_full_193702/`

Train, dev and test tensors for the [193,702-document lock](../locks/liputan6_train_193702/README.md): 193,702 train, 10,972 dev and 10,972 test documents (about 8 GB).

| Part | Contents |
| --- | --- |
| `train_01.pt` ... `train_39.pt`, `dev_01.pt` ... `dev_03.pt`, `test_01.pt` ... `test_03.pt` | One record per document: `id`, `embeddings` (768-d SBERT), `adjacency` (SMATCH), `sentences`, `reference`, `gold` (oracle labels), `oracle_signature`. Same format as the 116,663 bundle; records for documents in both are identical. |
| `split_manifest.json`, `bundle_manifest.json`, `parent_config.json`, `coverage_report.json`, `train_gcn.source.ipynb` | Manifest, SHA-256 of every part and file, the frozen training cells, and the coverage/exclusion record. |

Shards are written in feature-file order, not manifest order, so loaders must order documents by `split_manifest.json`. Test shards exist for evaluation only; training never reads them.

- `split_manifest.json` SHA-256: `2b63fa6b637047387b28fd54640e32dd4351c04e6b506569d3677affd814f7f8`
- `bundle_manifest.json` SHA-256: `c47d2997972441506c6d22d35c7a4eefdb385511f610cf1a117a17b36701cbf0`
- Train labels: 352,241 positive / 2,098,749 negative.

Built by `scripts/liputan6/gcn/build_full_bundle.py` from Lina's feature shards, `train.npz` / `dev.npz` / `test.npz` adjacency, and the canonical JSON; the oracle policy is the frozen greedy ROUGE-1 policy of the older bundle. Used by [E061](../../experiments/E061/README.md) and the 193,702-document IndoT5 Kaggle run. The Kaggle/Colab upload is `artifacts/kaggle-uploads/liputan6-full-193702.zip` (without the test shards).

