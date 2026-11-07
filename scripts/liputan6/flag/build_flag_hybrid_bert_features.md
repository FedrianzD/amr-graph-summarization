# No-wiki FLAG graphs with hybrid BERT node features

This version implements the user's explicit update: remove `:wiki`; retain
sentence-context BERT for aligned nodes; use processed node-label BERT when
alignment is unresolved. This is a hybrid feature method, not an exact FLAG
feature reproduction. The cohort lock remains unchanged. The superseded intermediate output folders
were subsequently removed at the user's explicit request; the final bundle
and cohort lock are retained.

```powershell
conda run --name generate_amr python tools/checks/check_flag_hybrid_features.py
conda run --name generate_amr python experiments/E024/analyses/flag-pilot/feature-audit/source/verify_flag_bundle_integrity.py
```

The maintained builder uses the existing locked top-1,000 factuality cohort,
the refined-v1 alignment snapshot, the cached canonical-word vectors and the
locally downloaded multilingual BERT model. Input paths are configurable via
`--graph-root`, `--alignment-root`, `--word-feature-root`, `--source-root` and
`--model-dir`. `--output` selects a new output directory; existing output is
never overwritten. No network access is needed with the existing model files.

The old graph output, original/refined alignment folders and word-feature cache
have been deleted. They are not needed to load or train on the final bundle.
A fresh rebuild requires regenerating these intermediates with the earlier
maintained adjacency, alignment/refinement and word-feature commands, then
running `build_flag_hybrid_bert_features.py --output <new-directory>`.
The earlier `verify_flag_hybrid_bundle.py` command requires those source
intermediates and was run successfully before deletion. Its full audit report
is retained under `experiments/E024/analyses/flag-pilot/feature-audit/report.json`. The integrity
command above verifies the final bundle without the deleted intermediates;
it does not claim to re-encode or independently re-pool deleted word vectors.

## Graph contract

All `:wiki` edges and their literal-occurrence nodes are removed. Other nodes,
AMR relations, bidirectional edges, sentence chains and document links remain.
A real concept referenced by a wiki edge is not deleted if it is also a concept
in the graph; only the wiki relation is removed. All retained nodes receive
contiguous indices, keeping their original relative order. Each node records
`source_node_index` so the new feature rows can be traced to original maps.
Original AMR self-loops remain; no synthetic loops are introduced.

The same training IDs/order and existing dev/test membership are copied into
`split_manifest.json`. `cohort_lock.json` is an exact copy of the consumed
experimental lock and describes the parent cohort/inputs; the new graph and
feature policies are explicitly defined by `bundle_manifest.json`.
Only the 1,000 selected training documents are built.

## Feature contract

- `sentence_context`: accepted automatic/reviewed alignment; average the saved
  original-sentence BERT word vectors at its aligned canonical word indices.
- `processed_node_label`: unresolved alignment; run BERT on the processed node
  label alone. No original sentence is used for that embedding.
- `virtual_zero`: document/sentence virtual nodes; exactly zero vectors.

Label cleanup applies Unicode NFKC normalization, removes concept sense suffixes
such as `-01`/`-91`, decodes quoted literal values, replaces underscores and
hyphens between letters with spaces, and collapses whitespace. Numeric signs
are preserved (`-1` remains `-1`). A polarity literal `-` becomes `tidak`, while
another standalone `-` becomes `minus`; `+` becomes `positif` for polarity and
`plus` otherwise. Empty processed labels stop the build.

The encoder is the same pinned `google-bert/bert-base-multilingual-cased` used
for the sentence features. It sums the last four hidden layers, averages
WordPieces per word, then averages words for a multiword node label. Features
are float32, shape `[retained_node_count, 768]`. The model is frozen and in
evaluation mode. Identical fallback texts reuse identical cached vectors.
The model receipt must match the receipt in the existing word-feature report.

Automatic alignments are not gold semantic annotations. Label fallback fills
missing alignments but does not correct erroneous parser concepts. Per-node
feature-source metadata makes this distinction available for later analysis.

## Outputs

```text
data/liputan6/flag_experimental_no_wiki_hybrid_bert_top1000_factuality/
  split_manifest.json
  cohort_lock.json
  bundle_manifest.json
  fallback_label_embeddings.npz
  train/<doc_id>.adjacency.npz       # SciPy sparse binary uint8 CSR, N x N
  train/<doc_id>.features.npy        # NumPy float32 matrix, N x 768
  train/<doc_id>.nodes.json          # new indices and source-node mapping
  train/<doc_id>.feature_sources.json
```

**Use the new adjacency and feature files together.** Removing wiki nodes
changes graph dimensions; the new features do not match the original adjacency.
Load adjacency with `scipy.sparse.load_npz` and features with
`numpy.load(..., allow_pickle=False)`.

The bundle report records file hashes, source report/manifest/lock hashes,
graph/feature policies, model revision and hashes, counts, package versions,
seed and device. All selected inputs are verified before inference. Output is
staged and published only after every document succeeds; no document is dropped.
