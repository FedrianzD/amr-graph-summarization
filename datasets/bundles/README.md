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
