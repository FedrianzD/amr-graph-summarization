# LEAD bias pilot3seeds — user-approved plan, 2026-10-29

Goal: execute all teacher-requested interventions on historical paired train1000,
dev first500 for checkpoint/tuning, next500 exploratory; 30 fresh training runs,
240 fixed-checkpoint decoder/cleaner evaluations, Indonesian report and graphics.

Protocol: arms original/hybrid; seeds42/43/44; early/none/late/drop30/drop50;
10epochs Adam1e-4 batch16 hidden256 dropout.3 LayerNorm clip1 weightdecay0.
Position dropout per document, entire PE16 zeroed without rescale, train only.
Late GCN/skip raw768, head528->128->1. Only sentence nodes supervised/positioned.
Eight evaluation cells: length top2/threshold x block on/off x clean off/on.
Four thresholds per checkpoint tuned separately on first500, 101 point grid.
Primary comparison fixed top2/block/raw. All claims exploratory, no test/full runs.

Ruling: work in supplied checkout, where indispensable historical pipeline modules
are untracked; isolated HEAD would omit those dependencies. Preserve unrelated
changes. No commit, merge, network, package installation, or cohort change needed.

Stages:
- [x] Scientific invariant tests: missing-module RED, 10 tests GREEN (0.402s)
- [x] Frozen inputs/protocol: recomputed labels, verified features/graphs, 1000
  historical baseline matches per arm, thresholds0.60/0.61 reproduced.
- [x] Frozen30 random IDs and read all reference/article packets; wrote
  reference_first_notes.json for all30 before revealing new-run choices. Notes
  disclose overlap with previously inspected cases; not independent human review.
- [ ] Thirty fresh training runs and selected-checkpoint logits
- [ ] 240 evaluated cells, subgroup/per-seed metrics and paired intervals
- [ ] Thirty reviewed examples; retain earlier24 examples
- [ ] Indonesian report, response matrix, tables, plots, provenance/checksums
- [ ] Independent code review, artifact integrity and completion verification

Independent review: no blocking/important findings. Report clarified threshold
cleaner+retuning effects and prior-case overlap. Added identically cleaned
LEAD1/2 controls to avoid attributing postprocessing gains to content selection;
the planned30 runs/240 model evaluation cells are unchanged.
