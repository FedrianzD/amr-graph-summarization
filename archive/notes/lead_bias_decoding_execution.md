# LEAD decoding audit execution record

User-approved scope: reproduce the historical dev1000 M1/M2 baseline, audit
LEAD categories, tune decoding on first500, and evaluate remaining500 without
training or changing a cohort. Implemented by `audit_lead_bias_decoding.py`.

- Work is in the supplied checkout. Historical pipeline modules and experiment
  inputs are untracked in this checkout; a fresh worktree would omit dependencies.
  Existing unrelated changes are preserved. No commits or branch changes requested.
- Python commands use the dedicated `generate_amr` Conda environment. Windows
  sandbox execution failed with an illegal DLL relocation error; approved command
  execution outside the sandbox uses the same environment, without installation.
- Baseline inference reuses the existing exporter through an optional read-only
  prediction callback. The original export command's default behavior is unchanged.
- New regression checks first failed because the audit module did not yet exist.
  The first implemented test run exposed a bound-function issue in the test
  harness; the decoder fixture was corrected to a static method.
- Independent review found inconsistent aggregate metric keys when LEAD-2
  frequency was zero. A regression reproduced the KeyError before the fix;
  all nine checks passed after the numerator was popped unconditionally.
- The first full run verified all 1000 baseline predictions and selected thresholds
  0.60 (original) and 0.61 (hybrid), then failed at the reviewed bootstrap issue
  because its already-running process had loaded the earlier code. No output
  directory was written. A new complete run uses the corrected code.
- Final complete run exited successfully: all 1000 baseline predictions match,
  nine audit regression checks and two existing graph/model checks passed.
  Artifact SHA256 checks passed. The recomputed singleton count is 171, versus
  169 in the image; other supplied counts match. On exploratory500, threshold
  R1 changes are -0.139 points (original) and -0.005 (hybrid), with 95% paired
  intervals spanning zero. LEAD-2 exceeds both model baselines on this sample.

Commands:

```powershell
conda run --name generate_amr python codex/checks/check_lead_bias_decoding.py
conda run --name generate_amr python codex/checks/check_flag_e024_training.py
conda run --name generate_amr python codex/audits/audit_lead_bias_decoding.py
```

Final experiment output and scientific limitations are in
`artifacts/flag_e024_lead_bias_decoding_dev1000/report.md`; provenance and output
checksums are stored alongside it. The historical source export is unchanged.
