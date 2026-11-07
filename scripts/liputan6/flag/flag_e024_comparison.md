# Paired E024 comparison: original vs no-wiki hybrid FLAG

The user requested the original graph/features and new graph/features be
trained on the same 1,000 documents and validated on the same 500 documents.

The separate comparison lock is
`datasets/locks/flag_e024_comparison_train1000_dev500/`. Training IDs retain
the existing factuality pilot's exact order. Dev IDs are the first 500 entries
in the authoritative full-cohort dev order, selected before checking input
availability. Test membership is retained in the manifest but never loaded.
The full-cohort lock and original pilot lock are not changed.

```powershell
conda run --no-capture-output --name generate_amr python -u scripts/liputan6/flag/prepare_flag_e024_comparison.py
conda run --name generate_amr python tools/checks/check_flag_e024_comparison.py
conda run --no-capture-output --name generate_amr python -u scripts/liputan6/flag/run_flag_e024_comparison.py
```

Preparation freezes original E024 sentence features/SMATCH adjacency from its
checksum-verified shards and builds new no-wiki dev graphs with the same BERT,
alignment rules/refinement and node-label fallback policy as the training
bundle. Identical fallback labels reuse the training bundle's label vectors.
All original article sentences/references, graph matrices, features and oracle
signatures must match. Missing inputs stop preparation; no selected ID is
replaced. Outputs are staged and only published after the full cohort succeeds.

The comparison input directory is
`data/liputan6/flag_e024_comparison_train1000_dev500/`, with
`original_train.pt`, `original_dev.pt`, 500 new dev graph/feature pairs, the
comparison manifest/lock and checksummed input report. The existing 1,000
hybrid training graph/feature pairs are referenced without modification.

Both runs use the frozen E024 class with 534,273 parameters, hidden256,
LayerNorm, dropout0.3, Adam LR1e-4, zero weight decay, batch16, clip1, seed42 and
ten epochs. Initial state hashes must match exactly. The same ordered training
IDs feed the same seeded document shuffle. Labels and positive-class weights
are shared; only sentence nodes contribute to BCE. Other hybrid nodes
participate in message passing. Position16 is attached to sentence nodes only;
this is all rows in the original sentence graph. Other positional channels
are zero in the hybrid graph.

Each run selects `best.pt` by dev macro ROUGE-1 F1, uses top2 extraction with
trigram blocking, and scores macro ROUGE-1/2/L F1 without stemming. The saved
original E024 decoder is used verbatim. No test evaluation is performed.

Results are written to
`experiments/E024/runs/flag-pilot-s42/`, with `original/`, `hybrid/`,
per-epoch histories, best checkpoints, best-dev predictions, configs, source
snapshots, shared sentence labels, and `comparison_report.json`/`comparison.md`.
Existing comparison directories are not overwritten.

Interpret results as a single-seed development pilot. The dev subset is a fixed
prefix, not a random representative sample. Both adjacency and features change
jointly; any difference cannot be attributed to adjacency alone. Best-dev
selection also means these are not independent held-out test estimates.

## SMATCH train1000 evaluation on the entire dev set

The saved comparison evaluates the existing epoch-10 train1000 checkpoint and epoch-8 E024
checkpoint, without training, checkpoint reselection, FLAG graph preparation,
or test evaluation. Both consume the same checksummed original dev sentence
features and SMATCH matrices. It reproduces the earlier train1000
predictions on the first 1,000 dev documents and every saved E024 dev prediction.
Results and provenance are saved under `experiments/E024/analyses/smatch-train1000-full-dev/`.
The one-off evaluation and audit commands were removed after completion; the
evaluation source snapshot remains with the saved artifacts for provenance.

Compare scores within the same dev cohort: the earlier first1000 score and
E024's full-dev score have different denominators. The report includes both
models on the full dev set and on identical subsets, a plain LEAD-2 baseline,
sentence-position diagnostics, and paired bootstrap intervals. Training-data
selection, update counts, and checkpoint-selection cohorts still differ, so
this evaluation does not isolate a causal effect of training-set size.
