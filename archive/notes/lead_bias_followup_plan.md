# Saved-logit LEAD follow-up

Approved goal: explain where M1/M2 lose to LEAD-2 using existing saved logits,
then inspect 24 distinct exploratory documents before prioritizing training.

1. Verify the prior artifact checksums, source IDs, and 500/500 partition.
   Add a one-off audit command under codex/audits; no inference or training.
2. Compare baseline vs LEAD-2 in tuning, exploratory, and all-descriptive groups:
   exact oracle {1,2}, other oracle sets, oracle cardinality, mixed early/later
   oracle and later-only oracle. Report R1/R2/RL F1, oracle gaps, paired R1
   bootstrap intervals (2000, seed42), wins/losses/ties, and ranking diagnostics.
3. Select six losses and six wins per model from exploratory500: three largest
   gaps and three nearest the remaining median gap, stable ID tie breaks and no
   repeated document across cases. These are purposive examples, not prevalence.
4. Read the reference, selected/lead/oracle sentences, article and sentence scores
   for all 24 cases; write evidence-grounded notes distinguishing ranking,
   redundancy, oracle/metric limits, and positional reliance hypotheses.
5. Verify tests, output identities/checksums and subgroup totals. Preserve all
   earlier artifacts, unrelated checkout changes, and cohort locks. Record final
   findings in a new artifact directory; no architecture changes in this task.

Evidence-driven addition: case 02 rejects rank2 oracle S2 through shared trigrams,
whereas cases 08/12 benefit from blocking. Trace the frozen decoder against every
saved prediction; compare raw top2 to blocked output without tuning. Save reviewed
results separately from the first subgroup-only draft. Interpret as post-hoc.

Execution: initial four checks failed before the analysis module existed, then
passed. Decoder-trace test first failed before the tracing function existed;
all five passed after implementation. Source-artifact checksums, saved ROUGE and
traced decoder predictions were verified on all 1000 paired documents. Reviewed
24 full packets; added agent-authored qualitative notes. Independent code review
found no blocking/important issues; clarified that rejected-oracle counts refer
to documents. Final reviewed artifacts have a fresh checksum receipt including
the qualitative notes and report clarification. No inference/training was run.
