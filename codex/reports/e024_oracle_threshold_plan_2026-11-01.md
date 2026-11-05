# E024 oracle threshold audit

Approved specification: audit all 116,663 locked training documents using the existing epoch-8 E024 checkpoint. Count greedy ROUGE-1 oracle labels (maximum two, possibly zero), audit oracle-positive sigmoid scores in 0.1-wide bins, and tune thresholds 0.0 through 1.0 in steps of 0.1 on all 10,972 validation documents. Keep at least one and at most two sentences, retain legacy trigram blocking, tie breaks and source output order. Always keep the highest-scoring sentence. A second eligible sentence must have sigmoid score >= threshold.

Execution in the existing workspace preserves all frozen studies and the user's local data/layout. No training or source edits to historical runs. All Python uses Conda generate_amr.

- [x] Add regression tests for ties, source order, blocking, one sentence, fallback, threshold boundaries, nonfinite scores, histogram endpoints and validation tie breaking; observe failure then pass.
- [x] Stream verified training/development bundle shards through the frozen model; verify oracle signatures, cohort membership and checkpoint/input hashes. Reproduce saved validation selections and ROUGE within 1e-12.
- [x] Report oracle count distribution and positive/negative score histograms. Evaluate all thresholds on validation using raw macro ROUGE-1 F1; choose the smallest threshold in an exact tie. Save selection before accessing test inputs.
- [x] Evaluate only baseline and the locked threshold on the 10,972 test IDs. Verify historical test content fingerprint and exact baseline selections/ROUGE. Report raw and cleaned ROUGE P/R/F1, oracle selection P/R/F1/exact match, summary length and LEAD-2 frequency/correctness.
- [x] Save compressed predictions/logits, per-document metrics, CSV tables, report, package versions, config and checksums under runs/E024/oracle-threshold-study. Record scores in EXPERIMENTS.md. Verify saved results and project layout.

Limits: sigmoid scores are uncalibrated; training-score distributions are in-sample descriptions, not a performance estimate. Validation already selected the checkpoint and many previous experiments; test results have previously been viewed. No threshold adaptation from test or cleaned scores; no claim that lower LEAD-2 frequency alone improves quality.

Verification: four regression tests, completed-results checksum/cohort/selection verification, independent recomputation from all saved training logits, and project layout checks passed. Read-only independent review found no blocking issues. Selected threshold: 0.5. Results: runs/E024/oracle-threshold-study; main record: EXPERIMENTS.md, E024 oracle-score threshold decoding section.
