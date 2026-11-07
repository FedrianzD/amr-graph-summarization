# E024 IndoT5 development model output

Full locked development split: 10,972 documents. E024 threshold: 0.5.
Sentence indices are **zero-based** and listed in original article order.
JSONL is UTF-8: one independent JSON object per line, joined by string `id`.

| File | Contents |
| --- | --- |
| `dev_selected_sentences.jsonl` | Document ID, selected sentence indices/text, extracted summary, human reference, input length and overlength flag. This file is the input to AMR retrieval. |
| `dev_amr_inputs.jsonl` | Selected sentence IDs, original AMRs, merged PENMAN, `input_tokens`, `exceeds_512_tokens`. |
| `dev_overlength_inputs.jsonl` | IDs and input lengths for all 3,917 documents exceeding 512 tokens. |
| `dev_generated_summaries.jsonl` | Final source-order output: selected indices/text, extracted summary, generated summary, reference, length flags, and per-document generated ROUGE F1. Available after complete generation/evaluation. |
| `dev_rouge_f1.json` | Document-macro ROUGE-1/2/L F1 in 0–1 scale, separately for generated summaries and selected sentences. Multiply by 100 for percentages. Available after evaluation. |
| `dev_rouge_f1.csv` | The same aggregate F1 values in a compact table. |
| `run_details.json` | Current status/progress, model revision, decoding settings, hardware, versions and checksums. |
| `generation_checkpoint.jsonl` | Incrementally saved generated text, in increasing input-length order. Used for resumption; final output is reordered to the locked manifest. |
| `generation.log` | Generation progress and runtime diagnostics. |
| `generation_batch2.log` | Progress after resuming with lower GPU execution batch size. |
| `run_details_batch4.json` | Preserved metadata from the initial batch-four execution. |
| `split_manifest.json` | Consumed authoritative cohort manifest. |
| `e024_generate_dev.py`, `e024_amr2text_pilot.py` | Frozen preparation source. |
| `generation_source.py` | Frozen generation/evaluation source, including checkpoint recovery and generation identity checks added during preparation. |

All selected AMR graphs are retained in full, including those longer than
512 tokens. `exceeds_512_tokens: true` marks inputs beyond the model-card
example's input length; it does **not** mean the input was truncated or omitted.
The longest input contains 1,747 tokenizer tokens, including the task prefix
and special tokens. Two graphs are combined with `multi-sentence`, `:snt1`
and `:snt2`; a single selected sentence uses its graph directly. No entity
coreference merging is attempted. Existing AMR errors are not repaired.

Generator: `fabhiansan/indoT5-AMRToTextGenerator`, pinned revision recorded in
`run_details.json`. FP32, eval mode, no sampling, five beams, repetition
penalty 2.5, length penalty 1.0, maximum output length 512, early stopping.
GPU OOM batches are split; any individual graph that cannot fit uses CPU
without shortening its input. Each generated row records its actual device.
The first 2,504 completed documents used execution batch four; continuation
uses batch two after a substantial GPU slowdown near VRAM capacity. The
checkpoint checksum, exact completed IDs, previous identity and reason are
recorded in `execution_changes`. FP32 batch shape can cause small numerical
differences. Model, inputs and decoding settings are unchanged.

ROUGE uses `rouge-score` with `use_stemmer=False`, against canonical
`clean_summary`, without publisher cleanup. Scores average document F1,
including empty generated summaries if present; no document is dropped.
This measures lexical overlap, not factual accuracy. Longer merged graphs
and virtual-root graphs may differ from the generator's training inputs.

Resume an interrupted run with the original command/settings:

```powershell
conda run --no-capture-output --name generate_amr python codex/audits/e024_generate_dev.py --stage generate --batch-size 2
```

The runner checks generation identity before resuming. `status: completed`
in run_details.json means all documents have been generated and scored.
