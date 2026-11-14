# WLK sentence adjacency

Run from the repository root in the project Conda environment:

```powershell
conda run --name generate_amr python tools/checks/check_wlk_adjacency.py
conda run --name generate_amr python scripts/liputan6/graphs/build_wlk_adjacency.py
```

Default output: `data/liputan6/adjacency_matrices_wlk_h2/`, with
`train.npz`, `dev.npz`, `test.npz`, the unchanged authoritative
`split_manifest.json` and `lock.json`, a `build_report.json`, and per-split
`*_inputs.jsonl` provenance receipts. Archives load with
`numpy.load(path, allow_pickle=False)[doc_id]`. Each array is dense float32,
sentence ordered, symmetric, bounded by [0,1], and has a zero diagonal,
matching the existing sentence-level SMATCH adjacency storage contract.
`source_snapshot/` preserves the exact generator and cohort verifier recorded
in the report. Recheck all archives and their provenance with:

```powershell
conda run --name generate_amr python tools/checks/verify_wlk_bundle.py
```

The exact locked training IDs (116,663), dev IDs (10,972), and test IDs
(10,972) are consumed in manifest order. Missing articles, incomplete AMRs,
incorrect sentence IDs, parse failures, and changed locked training content
stop the build. Outputs are staged and published only after all selected
splits and every serialized matrix pass verification. Existing output
directories are never overwritten. The manifest includes every locked split
even if `--splits` builds fewer splits; `build_report.json` states what exists.

The kernel counts WL node labels at depths 0, 1, and 2, concatenates those
histograms, and computes their cosine similarity. This follows the subtree
histogram construction in [Shervashidze et al. (2011)](https://www.jmlr.org/papers/v12/shervashidze11a.html),
with an explicit AMR adaptation: refinements distinguish incoming/outgoing
edges and relation labels. Concept labels are initial node labels; variable
names never enter the features. Every literal occurrence is a separate typed
node, including wiki, polarity, names, and numbers. Reentrancies reuse concept
nodes. PENMAN's AMR model canonicalizes inverse relations; root choice is not
an extra feature. No stemming, sense stripping, attribute removal, edge
thresholding, or model fitting is performed.

Each refinement combines a node's previous label with its sorted multiset of
`(direction, role, neighbor_label)` entries. Exact shared vocabulary compression
across the sentences of one document avoids hash collisions and requires no
corpus fitting. Depths have distinct feature spaces. Normalization is
`K(i,j)/sqrt(K(i,i)*K(j,j))`; only afterwards is the diagonal zeroed for GCN
use. This zero-diagonal adjacency is not itself the original positive
semidefinite kernel matrix. All settings and dependencies are recorded.

Use `--iterations H`, `--workers N`, `--splits train dev test`,
`--database-root PATH`, `--source-root PATH`, or `--output PATH` as needed.
Use a distinct output name when changing H or other inputs. `--lock-dir`
accepts a full-cohort lock compatible with the authoritative verifier;
the command does not select or create a new cohort.

## E024 training with WLK

The maintained follow-up runner accepts a verified WLK bundle for E024. It
retains the frozen embeddings, oracle labels, cohort, model, optimization,
position encoding, decoding, and dev checkpoint selection. Training starts
from scratch; test evaluation remains disabled. Every consumed article and
ordered AMR fingerprint is checked against the WLK receipts, sentence text
and order must match the feature bundle exactly, and no missing matrix falls
back to SMATCH. Completed SMATCH E024 configuration and training-loop checks
guard the adjacency-only comparison.

For a new run, choose an unused output directory:

```powershell
conda run --name generate_amr --no-capture-output python scripts/liputan6/gcn/train_gcn.py --bundle datasets/bundles/liputan6_full_116663 --output runs/NEW_E024_WLK_RUN --experiment E024 --platform local --reference-run experiments/E022/runs/s42 --adjacency-bundle data/liputan6/adjacency_matrices_wlk_h2 --adjacency-reference-run experiments/E024/runs/smatch-s42
```

The run saves `wlk_consumption.json`, the adjacency build report and cohort
lock/manifest, source snapshots, actual hardware settings, archive checksums,
and the E024 reference config alongside its normal config/history/checkpoint.
The feature bundle's historical manifest is preserved; the separate WLK
consumption receipt identifies the replacement adjacency actually used.
