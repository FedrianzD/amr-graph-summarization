# E030-E040 implementation and execution protocol

Restart update2026-10-15: the user authorized restarting the cancelled sequence.
Revision artifacts/e030-e040-recovery2 adds --continue-after-cancel with the
previous recovery-source directory. It revalidates E030/E031, preserves the
old E032 directory as e032-e024-study-s42-interrupted-20261014, and trains E032
from scratch. Then E033-E040 proceed under the original plan. The controller
uses a Windows WMI-launched hidden bootstrap so Codex can be closed. It does
not change sleep settings; the computer must remain awake. Partial-attempt
time is preserved in archive logs, not counted as the new complete run's time.

Recovery update: E030 completed with dev R1/R2/RL34.9222/18.1339/28.3482,
best epoch8. The initial controller stopped on source snapshot LF/CRLF hash
differences. The user authorized continuation. Revision
artifacts/e030-e040-recovery1 preserves bytes in future snapshots and adds
--continue-after-e030 with the historical source directory. It revalidates E030
checkpoint/config/cohort and exact source text, archives the failed queue state,
and continues at E031 without retraining E030. Old sources/logs remain preserved.
Automatic retries and generic incomplete-run resume remain disabled.

Authorized 2026-10-13. Fixed reference E024: dev R1/R2/RL x100
34.9794 /18.1984 /28.4215. Nine independent candidates, then two seed repeats.
All start from scratch. Train116663, full dev10972, exact E024 ordered cohort,
stored SMATCH and frozen raw768 features, fixed sinusoidal position16,
LayerNorm residual-concat GCN hidden256, Adam constant1e-4, weight_decay0,
dropout0.3, batch16, seed42, ten epochs, clip1, automatic positive weight
1227233/215681, greedy R1 labels capped2, top2/trigram prediction, best dev R1.
Test remains disabled. All settings inherit this reference except the row below.

| ID | Intervention | Parameters |
| --- | --- | ---: |
| E030 | Document-mean weighted BCE, averaged equally across documents | 534273 |
| E031 | Node-mean weighted BCE +0.2 mean positive-negative softplus ranking | 534273 |
| E032 | Node-mean weighted BCE +0.2 document listwise cross-entropy | 534273 |
| E033 | Three strongest positive off-diagonal neighbors per sentence; symmetric union | 534273 |
| E034 | Drop undirected inter-sentence edges with probability0.2 during training | 534273 |
| E035 | Head reads concat(h1,h2,P(x)), existing projection reused;768->128->1 | 567041 |
| E036 | Hidden512, matching norms/projection;1024->256->1 head | 1330689 |
| E037 | Both hidden dropouts0.3->0.1 | 534273 |
| E038 | Adam weight_decay0->0.001 | 534273 |
| E039 | E024 reference with seed123 | 534273 |
| E040 | Frozen winning E030-E038 configuration with seed123 | Challenger count |

Losses: pairwise softplus(z_negative-z_positive), mean over all pairs within
each eligible document and then eligible documents; no eligible pairs gives a
differentiable zero. Listwise log-softmax over sentence logits, target uniform
over positives, then mean over documents with positives. E031/E032 retain
node-averaged weighted BCE. E030 alone gives each document equal BCE weight.
No-positive listwise documents contribute no auxiliary loss. Original weighted
BCE is logged separately; epoch objective and auxiliary logs are batch means.
Dev loss remains document-mean original BCE, also explicitly named bce_loss.
Only dev ROUGE determines checkpoint selection; loss scales are not comparable.

E033 ties favor lower sentence index, uses all neighbors when fewer than three
exist, preserves retained weights, and leaves self-loops to GCN. E034 uses a
dedicated seeded CPU generator, symmetric masks shared across both layers per
document presentation, unchanged retained weights, and full graphs at dev.
Stored bundle and adjacency files are never rewritten. E035/E036 retain the
original activation/dropout/norm locations. E039 numerically matches the
original model factory for the same initialized parameters.

## Runner and reproducibility

Maintained runner: scripts/liputan6/train_colab_followups.py, with experiment
choices through E040. New --challenger-record is required only for E040.
Reusable factory/loss/graph hooks: scripts/liputan6/gcn_study_variants.py.
For checkpoint restoration execute the saved notebook imports/configuration/
data-helpers/model-evaluation cells, call install_model(scope) from the saved
helper, then scope['model_from_config'](checkpoint['config']) and strict reload.
E033 graph sparsification must also be applied when preparing inference graphs.
StudyScorer handles E034 training masks internally; eval uses provided full graphs.

Controller: scripts/liputan6/run_gcn_study.py. Freeze these three scripts plus
preflight_gcn_study.py and gpu_preflight.json into artifacts/e030-e040 with a
SHA256 source_manifest.json. The controller requires matching passed GPU preflight,
uses an exclusive OS lock and one-shot state reservation, refuses existing run
folders, and owns every worker. No resume/retry option is provided. Worker failure,
source drift, or invalid completion halts the queue and records error evidence.
Use Conda generate_amr for all execution. Each worker inherits that environment.

Outputs: runs/e030-e040/{queue_status.json,RESULTS.md,frozen_challenger.json,
seed_comparison.json}; individual runs/e030-e024-study-s42 through
e038-e024-study-s42 and e039-e024-study-s123,e040-e024-study-s123.
Each run saves source, executed training, config, manifests, best.pt, history,
predictions, logs, resource timing, execution timing, and launch receipt.
EXPERIMENTS.md updates only its reserved E030-E040 block on completion/failure.
The controller launches the next worker only after ten ordered epochs, completion
marker, finite/strictly reloadable best checkpoint, exact metrics/cohort/config,
and source identity have passed. No periodic user notifications or automation.

## Challenger and analysis

After E038, freeze the highest best-dev-R1 candidate among all nine, even if
none exceeds E024. Ties within1e-12 favor fewer parameters, then lower ID.
Freeze before E039 starts. E040 repeats that candidate unchanged except seed123.
Never use test scores in selection. Preserve all results rather than only winners.

Compare challenger42-E02442 and challenger123-E039123. Compute their two-seed
mean difference per dev document and paired document-bootstrap95% intervals,
2000 resamples, analysis seed20261013, matched document resampling across seeds.
Report all three ROUGE metrics on0-100 scale, best epoch, parameters and timing.
Bootstrap describes document uncertainty conditional on two seeds, not general
training variability. Crossing35 dev R1 is the target; tiny one-seed changes
remain exploratory, and two seeds still give limited replication evidence.

## Verification commands

```powershell
conda run --no-capture-output --name generate_amr python codex/checks/check_gcn_study.py
conda run --no-capture-output --name generate_amr python codex/checks/check_gcn_study_controller.py
conda run --no-capture-output --name generate_amr python codex/audits/preflight_gcn_study.py
```

The first test independently verifies loss values, degenerate labels, graph ties/
symmetry/weights, deterministic DropEdge, document isolation, baseline equivalence,
ten-epoch smoke training and finite strict reload. Controller tests exercise failure,
duplicate rejection and paired-bootstrap identity/math. GPU preflight checks real
largest document, representative16-document batch, and largest-plus15 batch,
including optimizer updates, finite gradients/logits and measured peak memory.

Launch command (one-shot; current launch receipt reserves it):

```powershell
conda run --no-capture-output --name generate_amr python -u artifacts/e030-e040/run_gcn_study.py --sources artifacts/e030-e040 --study runs/e030-e040
```
