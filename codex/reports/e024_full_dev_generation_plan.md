# E024 full-development IndoT5 output

User-authorized execution: all 10,972 locked development IDs, E024 threshold
0.5, original selected sentence AMRs, one merged virtual-root graph per
document, pinned IndoT5 generator, macro ROUGE-1/2/L F1. Save selected source
sentences and generated summaries in the same clearly named output folder.

1. Verify saved logits/selections and canonical source text, then persist
   `dev_selected_sentences.jsonl` in authoritative manifest order.
2. Read that selection file to retrieve every selected AMR. Stop on missing
   data; preserve reentrancies and constants while renaming variables.
3. Save `dev_amr_inputs.jsonl`; tokenize without truncation. Mark every
   `input_tokens > 512` document in all relevant outputs and separately list
   those IDs in `dev_overlength_inputs.jsonl`.
4. Generate complete graph inputs with pinned model revision, FP32 and the
   model-card beam settings. Save each batch to a resumable checkpoint.
   Split CUDA-OOM batches; use CPU for a graph that cannot fit singly.
5. Verify full exact ID coverage and write source-order generated summaries.
   Save per-document generated F1 and macro F1 for generated and extracted
   summaries against the same unmodified canonical references.

Verification: unit tests for limit boundaries, cohort order, missing AMRs,
graph preservation, threshold reproduction, and known macro ROUGE values;
independent code review; final file counts, IDs, flags and independently
recomputed metrics. Provenance hashes are values inside run_details.json,
never filename suffixes. Source snapshots accompany the outputs.

The previous pilot's 512-token guard was a policy from the example, not a
hard architectural limit. This full-dev run retains longer inputs as an
explicit experiment; their quality may differ. No output-based tuning.
