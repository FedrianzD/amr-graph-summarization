# LEAD-bias pilot study

One-off implementation of the approved M1/M2 teacher-response study. All Python
commands must use the existing `generate_amr` Conda environment.

```powershell
conda run --name generate_amr python codex/experiments/lead_bias_study/test_study.py
conda run --no-capture-output --name generate_amr python codex/experiments/lead_bias_study/study.py prepare
conda run --no-capture-output --name generate_amr python codex/experiments/lead_bias_study/study.py train
conda run --no-capture-output --name generate_amr python codex/experiments/lead_bias_study/study.py evaluate
conda run --name generate_amr python codex/experiments/lead_bias_study/report.py
conda run --name generate_amr python codex/experiments/lead_bias_study/verify.py --final
```

`prepare` refuses existing study output. `train` can safely skip already completed
checksum-verified runs under the same frozen protocol; incomplete runs are
preserved and require review. No historical cohort, graph, feature, or label is
rebuilt. Training uses CUDA, with four CPU threads to bound tiny-graph overhead.

Fresh runs live under `runs/studies/LEAD-bias-pilot3seeds/`; delivered reports,
metrics, NPZ matrices, compressed per-document predictions, plots and receipts
live under `artifacts/studies/LEAD-bias-pilot3seeds/`. Matrix dimensions are
cell × ordered dev document × metric, defined in each evaluation JSON receipt.

After preparation, record agent reference-first notes for all30 frozen review IDs
before revealing new-run predictions. `report.py` creates revealed packets and
purposive before/after examples; final agent-authored review is stored separately.
Human independence is not claimed. Final verification requires both review stages.

Do not tune on the second500, change the study source after protocol freeze,
overwrite an existing historical experiment, or interpret exploratory intervals
as an untouched test result. Parameter counts differ between architectures.

The final qualitative notes and executive interpretation are written after
inspection, so reproducing machine tables/plots alone does not reproduce that
agent-authored judgment. Their exact final versions are covered by checksums.
