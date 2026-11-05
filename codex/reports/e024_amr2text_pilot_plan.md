# E024 AMR-to-text development pilot

Approved scope: E024 threshold 0.5, at most two sentences, original AMRs,
virtual multi-sentence root, IndoT5 generation, inspectable output.

1. Implement a fixed-experiment CLI under codex/audits, reusing saved dev
   predictions and verifying selections against logits and locked dev order.
2. Rename AMR variables, preserve constants/reentrancies, and join roots with
   :snt1/:snt2. Verify one/two graph cases and missing graph rejection.
3. Prepare the first 10 locked dev documents; record inputs and checksums.
4. Attempt locally cached model generation, rejecting inputs over 512 tokens.
   Record model revision, decoding settings, package versions and outputs.

No training, cohort changes, test tuning, or changes to historical artifacts.
Network model retrieval requires a separately recorded attempt if unavailable.
