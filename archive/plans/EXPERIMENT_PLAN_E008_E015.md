# E008–E015 experiment plan

Status: implemented; see [the experiment record](../../EXPERIMENTS.md) for live execution state. The maintained
entry point remains [train_gcn.ipynb](../../notebooks/liputan6/local/train_gcn.ipynb).
This plan specifies six alternatives and two replication runs. The notebook
defaults to E008 and includes all variants. The
[sequential runner](../../scripts/liputan6/gcn/run_gcn_experiments.py) executes frozen
notebook copies in separate processes, waiting for validated completion before
starting the next run. Results belong in [EXPERIMENTS.md](../../EXPERIMENTS.md).

## Starting evidence and comparison

E007 completed ten epochs; its best checkpoint is epoch 6. Dev ROUGE-1/2/L F1
is **31.1000 / 15.2674 / 25.1515** on the 0–100 scale. E004 scored
31.0568 / 15.2610 / 25.1552. E007 therefore gained only **0.0433 R1 points**,
with slightly lower RL. That is insufficient to establish an architecture
advantage from one seed. E005 weight decay and E006 lower dropout also did not
beat E004. These observations motivate testing different mechanisms and
reserving two runs for replication.

Use E007 as the fixed parent of E008–E013. Each candidate starts from E007's
configuration, not from the preceding experiment or whichever candidate most
recently won. E004 remains an additional reference and is eligible for the
replication comparison. Do not combine successful changes within these IDs.

## Fixed protocol

- Train on exactly E007's ordered 50,000 factuality-ranked, AMR-complete
  document IDs: 596,522 sentences. Reuse the saved manifest; verify its contents
  and input availability instead of selecting replacement documents.
- Use all 10,972 dev documents, with 136,199 sentences. Select each run's best
  checkpoint by dev macro ROUGE-1 F1; ties within `1e-12` retain the earlier
  epoch. Report ROUGE-2/L and sentence micro-F1 as secondary measures.
- Keep the supplied 768-dimensional features, canonical sentence order, and
  assumption that position information is already included. Do not append new
  positional features or regenerate embeddings in this series.
- Use the existing SMATCH matrices. E008 intentionally removes inter-sentence
  messages at runtime. E013 uses the same off-diagonal edge support and SMATCH
  values as attention edge features. Neither requires changing stored matrices.
- Keep greedy ROUGE-1 F1 labels capped at two sentences; stop earlier if no
  gain. Keep source-order assembly, lowest-index ties, epsilon `1e-12`, and no
  stemming. Train labels total 93,579 positives and 502,943 negatives.
- Prediction remains ranked top-2 with trigram blocking and source-order
  output. At most two sentences; no probability threshold or reference-based
  selection during prediction.
- Start every run from scratch. Defaults: Adam, LR `3e-4`, weight decay `0`,
  dropout `0.3`, batch size `16`, ten epochs, clipping norm `1.0`, no scheduler,
  no early stopping, FP32. Seed `42` for E008–E013; seed `123` for E014–E015.
- Default positive weight: `502943 / 93579 = 5.374528473268575`, with node-mean
  BCE per training batch. E010 changes only the positive weight to `1.0`.
- Keep `RUN_TEST_EVALUATION=False`. E003 test results have already been seen;
  they do not enter candidate selection, stopping decisions, or seed selection.
- Use Conda `generate_amr`, the existing installed packages, and one training
  process at a time. Record device, package versions, elapsed time, and peak
  GPU memory. Equal epochs/update counts are not equal computational cost.

The split-manifest hash in E007's configuration is:
`70fdc4e26440b9342db8e9f6cd820e8a89fb30cb14fe5c94f1ec03e1d3e051e4`.
This is SHA-256 of `json.dumps(split_manifest, sort_keys=True).encode()`, not
the hash of the pretty-printed file bytes. Also compare ordered IDs directly.
The factuality CSV hash is
`6f0203f31ce94f1e9775195d9c8a59d2cceccbbca9d79ae05f420a774ffcd2ba`.
These hashes identify the cohort and scores; they do not establish feature
provenance, semantic AMR correctness, or unchanged contents of all input files.

## Run matrix

All unspecified settings inherit the fixed protocol and E007. Parameters are
total trainable parameters, including the projection and scoring head.

| ID | Parent | Exact change | Parameters | Question | Output under `runs/` |
| --- | --- | --- | ---: | --- | --- |
| E008 | E007 | `BASELINE=True`: self-loops only | 525,057 | Does inter-sentence SMATCH aggregation help? | `e008-concat-no-edges-s42/` |
| E009 | E007 | Fixed LR `3e-4 → 1e-4` | 525,057 | Do smaller updates improve the ten-epoch result? | `e009-concat-lr1e-4-s42/` |
| E010 | E007 | `POS_WEIGHT=1.0` | 525,057 | Does removing positive-class weighting improve top-2 ranking? | `e010-concat-posweight1-s42/` |
| E011 | E007 | Add two feature-wise `LayerNorm(256)` modules | 526,081 | Does normalizing hidden representations improve ranking? | `e011-concat-layernorm-s42/` |
| E012 | E007 | Add a per-document mean representation to the head; `1024→128→1` | 590,593 | Does explicit whole-document context help? | `e012-concat-doc-context-s42/` |
| E013 | E007 | Replace both GCN layers with SMATCH-aware GATv2; four 64-channel heads | 526,593 | Does learned attention improve aggregation? | `e013-gatv2-smatch-s42/` |
| E014 | E007 | Seed `42 → 123` only | 525,057 | How stable is the reference at another seed? | `e014-concat-s123/` |
| E015 | Frozen challenger C | Seed `42 → 123` only | Same as C | Does the strongest alternative hold up against E014? | `e015-challenger-s123/` |

The E011/E012 counts follow from the specified additional layers. The E013
count and constructor arguments were checked against installed PyG
`2.8.0.post1`; no training was performed. Verify every count on the final
implemented model before launch.

## Exact candidate definitions

### Reference computation

Let `D` be dropout with probability 0.3, `P` the existing bias-free projection
from 768 to 256, and `A` the supplied weighted graph. E007 computes:

```text
h1 = D(ReLU(GCN1(x, A)))
h2 = D(GCN2(h1, A) + P(x))
z  = concat(h1, h2)                    # 512 features per sentence
logit = Linear128→1(ReLU(Linear512→128(z)))
```

Retain these activation/dropout locations except where a candidate explicitly
changes them. This is layer concatenation in the spirit of
[Jumping Knowledge Networks](https://arxiv.org/abs/1806.03536), not a novelty claim.

### E008 — graph contribution control

Use the existing `BASELINE=True` path: supply an empty inter-sentence edge list
and no edge weights to both GCN layers. PyG adds self-loops, so every sentence
still passes through the same trainable transformations and outer residual.
The installed [GCN operator](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html)
provides the self-loop and normalization behavior.

Train this model from scratch with the same initialization seed and parameters.
It is not an inference-only removal of edges from E007's checkpoint. If E008
matches or beats E007, the current results do not establish a benefit from
SMATCH message passing. They would not prove that AMR is useless in general.

### E009 — smaller constant learning rate

Change only `LEARNING_RATE=1e-4`. No warmup, decay schedule, extra epochs, or
optimizer replacement. The hypothesis is improved stability; the competing
possibility is slower fitting within the same ten epochs. Preserve the full
history so that a weaker result is not automatically interpreted as poorer
asymptotic performance. Do not extend this run after seeing its dev curve.

### E010 — unweighted BCE

Set `POS_WEIGHT=1.0`, changing both the requested and effective saved weight.
Keep labels, BCE reduction, architecture, LR, and inference identical.
[PyTorch's loss definition](https://docs.pytorch.org/docs/2.11/generated/torch.nn.BCEWithLogitsLoss.html)
makes `pos_weight` a multiplier on the positive term. Its effect on our top-2
ranking is an empirical question; a shift in classification probabilities alone
does not imply a change in sentence order. Weighted and unweighted raw BCE
values are not comparable evidence of improvement; select by dev ROUGE.

### E011 — layer normalization

Add independent `torch.nn.LayerNorm(256, eps=1e-5, elementwise_affine=True,
bias=True)` modules `LN1`, `LN2`, initialized with scale 1 and bias 0:

```text
h1 = D(ReLU(LN1(GCN1(x, A))))
h2 = D(LN2(GCN2(h1, A) + P(x)))
logit = existing_head(concat(h1, h2))
```

Normalize the 256 features of each sentence, as specified by
[LayerNorm](https://docs.pytorch.org/docs/2.11/generated/torch.nn.LayerNorm.html).
Do not normalize across sentences or documents. No additional ReLU after the
second layer. This tests hidden-scale normalization; the current logs do not
demonstrate that poorly scaled activations caused the existing plateau.

### E012 — document-conditioned scoring

Compute E007's `h1`, `h2`, and `z` unchanged. For each document `d`, compute
`c_d = mean(z_i for i in d)`, including every source sentence in that document.
Score sentence `i` with `MLP(concat(z_i, c_d))`, dimensions `1024→128→1`, using
ReLU only between the two linear layers. The mean uses the same dropped `z`
at training time and dropout-free `z` at evaluation time.

Implement pooling using graph membership (`data.batch`); for a single graph,
all nodes belong to document zero. No label/reference enters the pooling.
Never pool across a minibatch as though it were one document. Added parameters:
65,536. This jointly changes document conditioning and head capacity; a positive
result would need a later capacity control before attributing its cause.

### E013 — attention with SMATCH edge features

Use `GATv2Conv(768, 64, heads=4)` then `GATv2Conv(256, 64, heads=4)`, both with:

```text
concat=True, share_weights=True, edge_dim=1,
add_self_loops=True, fill_value=1.0,
dropout=0.0, negative_slope=0.2, bias=True, residual=False
```

Four concatenated heads yield 256 features per layer, not 1,024. Pass the
existing off-diagonal SMATCH values as `edge_attr=edge_weight.reshape(-1, 1)`.
Keep their edge endpoints; do not build cosine edges or threshold the matrices.
Let the operator supply self-loop attributes of 1.0. Preserve E007's first-layer
ReLU, feature dropout 0.3, bias-free outer residual, and `512→128→1` head.
Attention dropout is zero; only the existing feature dropout remains active.

[GATv2](https://arxiv.org/abs/2105.14491) motivates learned attention; the
[PyG API](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GATv2Conv.html)
supports scalar edge features and shared source/target projections. Here SMATCH
affects attention through learned edge features, rather than acting as GCN's
fixed normalized multiplier. This is a change in aggregation semantics.
Attention coefficients must not be presented as ground-truth importance or a
factuality score. Similar parameter count does not imply similar GPU memory use.

## E014–E015: freeze the challenger, then replicate

After E008–E013 complete, choose **C** from E004 and the successfully completed
E008–E013 runs by their highest seed-42 best dev R1. E007 is the fixed reference,
so it is excluded from this challenger pool. Exact ties within `1e-12` favor
fewer trainable parameters, then the lower experiment ID. E008 is eligible;
its inclusion avoids assuming that graph propagation must be beneficial.

Freeze C and its complete configuration before viewing either seed-123 result.
E014 reruns E007 with seed 123. E015 reruns C with seed 123. Both retrain from
scratch on the identical IDs, with the same ten-epoch checkpoint rule. If all
new alternatives lose to E004, C is E004; if C loses to E007 at seed 42, the
replication still tests how stable that ordering is. C does not inherit any
changes from other experiments.

Report the paired differences `C_s42 − E007_s42` and `E015 − E014`, plus each
configuration's two-seed mean and range. Call an advantage promising only when
its R1 direction is positive at both seeds; otherwise report the reversal or
uncertainty. Report R2/RL, time, and parameter costs alongside R1. Two seeds
are a stability check, not enough for a strong statistical superiority claim.
Do not replace C after seeing E014/E015 or call the other one-seed candidates
inferior on the basis of an unmatched two-seed comparison.

## Evaluation artifacts and diagnostics

For each selected checkpoint, save `dev_metrics.json` and
`dev_predictions.jsonl` containing ID, selected indices, predicted summary,
and per-document R1/R2/RL F1. The current notebook discards dev predictions
after evaluation, so add persistence before running this series. Re-evaluate
frozen E007 and, if needed, E004 best checkpoints on dev with their matching
architecture to obtain equivalent artifacts; do not retrain those checkpoints.

Also compute on dev, once: lead-2, lead ranking with the same trigram blocking,
and the capped greedy oracle's ROUGE as a reference-aware diagnostic. The greedy
oracle is not a globally optimal upper bound. Break down dev changes by document
length and selected sentence position to explain gains or regressions.

For a selected comparison, optionally report a paired document bootstrap:
10,000 resamples, seed 2026, the same sampled document indices for both models,
and the 2.5/97.5 percentiles of the mean score difference. Label this interval
as conditional on fitted checkpoints and the dev sample. It does not measure
training-seed uncertainty or correct for repeated dev-driven model selection.

## Implementation and execution sequence

1. Keep one maintained training notebook. Add named presets/model variants
   there, with an explicit experiment ID, parent, architecture ID, and resolved
   configuration. Avoid one notebook or script per experiment. Preserve each
   executed notebook under its own run directory as `train_gcn.source.ipynb`.
2. Check that E007's resolved settings still reproduce its model structure and
   checkpoint logits before adding candidates. Reuse content-keyed oracle caches
   only when source/reference/oracle signatures match. Preserve cohort order.
3. Verify variant behavior on synthetic documents: E008 cannot send messages
   between sentences; E010 honors its weight; E011 normalizes feature axes;
   E012 pooling is isolated per graph; E013 consumes scalar edge features and
   returns 256 channels. Cover single-node/no-off-diagonal-edge graphs,
   batched-versus-single-graph evaluation, finite gradients, and checkpoint
   reloads. Old GCN checkpoints must instantiate their matching architecture.
4. Validate each resolved configuration against its parent with an explicit
   allowlist of differences. Save the comparison, cohort hash, parameter count,
   notebook hash, and input identities before training. E010's saved loss weight
   and E014/E015's seed differences must be included in their allowlists.
5. Run E008–E013 sequentially, followed by the frozen replication pair. Before
   a full E013 run, check forward/backward memory on representative and largest
   training graph batches without consulting dev scores. If batch 16 cannot
   fit, mark it blocked and document a protocol revision; do not quietly drop
   long documents, reduce the cohort, or alter batch size.
6. Save config, source snapshot, manifest, log, ten-epoch history, best/last
   checkpoints, dev artifacts, and a completed/failed summary. A complete run
   needs ten history entries, a finite reloadable best checkpoint, zero omitted
   selected documents, and its completion marker. Preserve partial runs and
   report failures before moving to another experiment. Do not overwrite an
   existing run directory or silently retry with changed settings.
7. Update the experiment record after each run, including negative results.
   Finish E014/E015 with the two-seed comparison. Further combined settings,
   extra seeds, or test evaluation need a subsequent experimental decision.

Eight ten-epoch runs imply **250,000 optimizer updates** at batch size 16 and
50,000 documents, plus 80 full-dev epoch evaluations. This is a workload count,
not an elapsed-time estimate. Measure E008 and the GATv2 preflight before
forecasting runtime; previous wall times included interruptions/sleep.

Deeper/wider GCNs, alternative oracle labels, new graph construction, encoder
fine-tuning, and combinations of winning changes are deferred to keep this
eight-run budget interpretable. The attention and context experiments already
provide architectural alternatives, while E014/E015 address the uncertainty
that remains after the small improvements observed so far.
