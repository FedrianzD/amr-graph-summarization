# FLAG sentence-context BERT features

Historical intermediate pipeline: its generated alignment and word-feature
folders have been removed at the user's request. The retained graph-node
training artifact is documented in
[build_flag_hybrid_bert_features.md](build_flag_hybrid_bert_features.md).

These maintained commands operate on the frozen 1,000-document FLAG pilot.
The feature method uses BERT on original canonical article sentences, with
AMR-node-to-canonical-word alignments. It does not encode AMR labels as a
replacement for missing word alignments.

## Commands

```powershell
# Dependencies: install only in generate_amr and with user approval.
conda run --name generate_amr python -m pip install "transformers>=4.46,<5" "Sastrawi==1.0.1"

# Download multilingual BERT into data/models/ and record revision/file hashes.
conda run --name generate_amr python scripts/liputan6/flag/build_flag_bert_features.py --download-model

# Generate conservative alignment candidates and a complete coverage report.
conda run --name generate_amr python scripts/liputan6/flag/align_flag_amr.py

# Create a separate refined snapshot with explicit country translations and
# individually documented corrections. Unresolved nodes remain unresolved.
conda run --name generate_amr python scripts/liputan6/flag/refine_flag_alignments.py

# Independently cache BERT word vectors for all original sentences. These are
# not graph-node matrices and do not require node-to-word alignments.
conda run --name generate_amr python scripts/liputan6/flag/build_flag_bert_features.py --word-features-only

# Check whether every required node has an accepted alignment.
conda run --name generate_amr python scripts/liputan6/flag/build_flag_bert_features.py --preflight-only

# Only succeeds after all required alignments pass preflight.
conda run --name generate_amr python scripts/liputan6/flag/build_flag_bert_features.py

conda run --name generate_amr python tools/checks/check_flag_bert_features.py
conda run --name generate_amr python tools/checks/smoke_flag_bert_model.py
conda run --name generate_amr python experiments/E024/analyses/flag-pilot/feature-audit/source/verify_flag_bert_word_features.py
```

Existing alignment/output directories are never overwritten. Use `--output`
and `--alignment-root` for a new candidate/reviewed alignment snapshot.

## Alignment contract and limitations

The supplied AMRs have no parser alignments. `align_flag_amr.py` therefore
generates a **conservative custom baseline**, not outputs from the FLAG parser
or a trained Indonesian semantic aligner:

- Unique normalized surface spans, including compacted capitalized names.
- Unique Indonesian stems using Sastrawi, with conservative lexical screening.
- Named-entity/name nodes anchored through uniquely matched `:opN` name literals.
- Repeated/ambiguous matches and unsupported labels remain unresolved.

Every real AMR node has an alignment record at its original adjacency index.
Each record includes the node identity, sentence index, label, zero-based
canonical word indices, copied source words, method, status, and candidate
matches. Document and sentence virtual nodes require no word alignment.
Source articles, node maps and adjacency matrices are checked against their
locked hashes before alignment.

Validation checks exact source tokens, node coverage/identity, sentence
ownership, token bounds and copied source words. These are structural and
lexical checks, **not proof of semantic correctness**. Automatic links require
quality review before research conclusions; there is no gold alignment set
here from which to claim alignment accuracy. Abstract concepts, implicit
nodes, polarity, normalization, paraphrases, and erroneous AMR literals may
have no direct lexical counterpart. Semantic similarity alone is not treated
as a validated correspondence.

The published `alignment_report.json` distinguishes automatic matches from
unresolved nodes and includes examples for review. Feature construction stops
for the whole cohort if even one required AMR node remains unresolved. It
does not silently use node labels, zero-fill real nodes, or drop documents.

For a separately reviewed snapshot, retain the schema, source-word lists,
node identities and provenance hashes. Correct `word_indices`, `aligned_words`,
and `method` for reviewed links and mark them `status: reviewed`. Update the
corresponding per-file SHA-256 values in that snapshot's alignment report so
the review is an explicit new input. Never mark a node reviewed if its concept
is genuinely unsupported by the sentence. Such nodes require an explicit
feature policy or a new graph snapshot; neither is silently invented here.

## BERT and pooling

Model: `google-bert/bert-base-multilingual-cased`, with its exact downloaded
revision and model/tokenizer hashes in `data/models/.../model_receipt.json`.
Inference is evaluation mode, float32, with gradients disabled. For each source
WordPiece, sum the last four hidden layers. Average subtoken occurrences for
each canonical word, then average the aligned words for each AMR node. Virtual
document/sentence feature rows are exactly zero. Output shape is `[N, 768]`,
with row `i` matching row `i` of the existing adjacency and node map.

Sentences longer than BERT's context window use overlapping 512-position
windows (64-token overlap by default). All subtoken occurrences participate
in the word average, including overlap. Coverage checks prohibit silent token
loss. This long-sentence policy is an explicit adaptation; it is recorded in
the feature report.

The independent word-feature cache is stored under
`data/liputan6/flag_experimental_bert_word_features_top1000_factuality/`.
Each document has a NumPy `.npz` archive with keys `sentence_000000`, etc., and
arrays shaped `[canonical_word_count, 768]`. The accompanying `.words.json`
contains the exact source-word lists and source checksum. A word-feature report
records the cohort/model/pooling provenance and all per-document checksums.
These arrays must not be supplied directly as `[graph_nodes, 768]` matrices.

Completed features would be stored under
`data/liputan6/flag_experimental_bert_features_top1000_factuality/train/<doc_id>.npy`,
plus a consumed manifest and feature report with exact alignment/model/code
checksums, pooling settings, package versions and GPU information. Output is
staged and published only when the entire cohort succeeds.

Dependencies and model downloads were explicitly approved by the user. No
environment specification or installed package is committed.
