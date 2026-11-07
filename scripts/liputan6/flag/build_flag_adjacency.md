# FLAG experimental adjacency pilot

Historical parent graph: its generated output folder has been removed at the
user's request. The cohort lock and this maintained generator remain. The
current training artifact is the no-wiki hybrid BERT bundle described in
[build_flag_hybrid_bert_features.md](build_flag_hybrid_bert_features.md).

Maintained command: `scripts/liputan6/flag/build_flag_adjacency.py`.
This implements the document graph in FLAG Figure 3 and the upstream Plan-C
builder, adapted to this project's PENMAN/SQLite storage. It generates graph
structure and node mappings, not embeddings or a trained model.

## Frozen cohort

The pilot selects the top 1,000 training IDs **within the authoritative
116,663-document cohort**, ranked by `prob_yes_factuality` descending, then
numeric document ID ascending. This restriction was explicitly requested after
an unrestricted top-1,000 attempt encountered incomplete sentence AMRs.
Selection never filters by feature, adjacency, or AMR availability.

The separate directory
`datasets/locks/flag_experimental_adjacency_top1000_factuality/` contains:

- `split_manifest.json`: ordered pilot training IDs and unchanged authoritative
  dev/test lists (10,972 IDs each).
- `lock.json`: selection pool/rule, scores/ranks, manifest and ranking-source
  checksums, per-document canonical/AMR content fingerprints, and graph policy.

Only pilot **training** adjacency is built. Held-out membership is preserved;
the presence of held-out IDs in the manifest does not imply their adjacency is
available in this output. The existing full-cohort lock is not modified.

## Commands

Run from the repository root, using the dedicated Conda environment:

```powershell
# One-time lock creation; refuses to overwrite a lock.
conda run --name generate_amr python scripts/liputan6/flag/build_flag_adjacency.py --create-lock

# Build all 1,000 locked training graphs; refuses to overwrite an output directory.
conda run --name generate_amr python scripts/liputan6/flag/build_flag_adjacency.py

# Rebuild into another directory, verifying the same locked inputs.
conda run --name generate_amr python scripts/liputan6/flag/build_flag_adjacency.py --output artifacts/flag_pilot_rebuild

# Independent connectivity checks.
conda run --name generate_amr python tools/checks/check_flag_adjacency.py
```

Input paths are configurable with `--database`, `--source-root`, and
`--factuality-csv`; lock/output paths with `--lock-dir` and `--output`.
`--documents` controls cohort size only during lock creation; use a separate
descriptive lock/output directory for any other experiment.

## Graph and storage contract

For each document, node indices are: document node at zero, all sentence nodes
in sentence-index order, then each sentence's AMR variables and literal
occurrences. The exact ordering is recorded in the node map. Repeated concept
labels remain distinct; variable identity is local to its sentence. Reentrancy
reuses the same variable node within a sentence.

Edges connect document to every sentence, consecutive sentence pairs, each
sentence to all its own AMR nodes, and the original AMR endpoints. All edges
are bidirectional and binary; duplicate endpoint pairs collapse to one.
Original AMR self-loops are preserved and counted in the build report, but
no synthetic self-loops are added. A zero diagonal is therefore expected only
when the source AMRs have no self-loops. Training should remove/re-add loops
consistently if it requires exactly one self-loop per node.

Every PENMAN attribute literal (including names, numbers, wiki values and
polarity) gets its own occurrence node. This is an explicit adaptation: the
upstream script consumes transition-parser `::node`/`::edge` metadata, while
our source stores PENMAN. Relation labels and source directions are retained
in the mapping's `amr_edges`, but the adjacency itself contains only 0 and 1.

Default output:

```text
data/liputan6/flag_experimental_adjacency_top1000_factuality/
  split_manifest.json
  lock.json
  build_report.json
  train/<doc_id>.npz          # SciPy CSR uint8 adjacency, shape N x N
  train/<doc_id>.nodes.json   # node-index map and original AMR edge metadata
```

These NPZ files are **SciPy sparse matrices**, not the existing split-level
NumPy adjacency archives. Load with `scipy.sparse.load_npz(path)`.
The build report records input paths, consumed lock/manifest checksums, script
checksum, package/platform versions, dimensions, source-loop counts, and
checksums of every generated matrix and map.

The command validates exact sentence coverage and IDs, AMR parsing, locked
input hashes, binary values, symmetry, document degree, connectivity, and
sparse serialization. Output is staged and published only after every selected
document succeeds. Missing or changed inputs stop the entire build.

Existing sentence-level features and SMATCH matrices cannot directly consume
these graphs: FLAG has document/sentence/AMR nodes, requiring a matching
node-feature matrix. This pilot makes no claim to reproduce FLAG's embeddings
or prediction results.

References: [paper](https://arxiv.org/html/2410.02024v1#S3.SS2),
[Plan-C source](https://github.com/Namir0806/FLAG/blob/main/Earnings-Call-Experiments/earnings-call-transcripts/amrs-to-graphs/amrs-to-graphs-plan-C-hk-finbert.py).
