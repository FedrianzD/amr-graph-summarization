# E024 architecture on the FLAG pilot bundle

`train_flag_e024.py` adapts the frozen E024 sentence scorer to the retained
no-wiki FLAG graphs. It preserves E024's exact model class and 534,273 parameter
count: residual two-layer GCN, hidden256, concatenated hidden states, LayerNorm,
dropout0.3, and input width784 (BERT768 plus position16).

Every document/AMR/sentence node participates in message passing. Only virtual
sentence nodes have sentence supervision and contribute to BCE or class-weight
counts. Document and AMR nodes are excluded from loss. Sinusoidal position16
is appended only to sentence-node inputs; other positional channels remain
zero. This does not modify the saved BERT matrices.

Labels follow E024's greedy best-improvement ROUGE-1 oracle with a two-sentence
cap and lowest-index tie-breaking. Existing cached labels are accepted only
when the source signature and oracle settings match exactly. Missing labels
are computed from the same canonical article/reference; no document is dropped.

## Preparation and explicit training-only mode

```powershell
# Validate all locked inputs/labels and write preparation records; no training.
conda run --name generate_amr python scripts/liputan6/flag/train_flag_e024.py --prepare-only --output experiments/E024/analyses/flag-pilot/training-preflight

# Start only after explicitly selecting a training-only pilot.
conda run --no-capture-output --name generate_amr python -u scripts/liputan6/flag/train_flag_e024.py --training-only

conda run --name generate_amr python tools/checks/check_flag_e024_training.py
```

The supplied bundle contains 1,000 training graphs and no matching dev/test
graphs. The runner therefore requires an explicit training-only flag rather
than silently evaluating with old SMATCH/SBERT validation inputs. This pilot
has no validation ROUGE, no best-dev checkpoint selection and no test evaluation.
It is not a reproduction of E024's full-cohort result.

Training uses E024's Adam optimizer, constant LR1e-4, batch16, clip1, zero weight
decay, seed42 and ten epochs, initialized from scratch. Positive-class weight
is recomputed from the 1,000-document sentence labels. The run directory is
`runs/e024-flag-no-wiki-hybrid-top1000-s42-training-only/`; existing runs are
never overwritten. `last.pt` records the latest completed epoch during training
and becomes `final.pt` after successful completion of all ten epochs.

Config, ordered manifest, cohort receipt, bundle report, oracle labels, frozen
E024 model/position source, training-runner source, epoch history and execution
summary are saved with the run. The historical E024 run is only a protocol/code
reference; its weights, configuration and outputs are not changed.

To retain E024's validation-based checkpoint selection, first generate matching
graphs/features for every ID of the existing locked dev cohort. Do not replace
dev with a newly selected sample or use training documents for checkpoint
selection. The training-only runner does not implement that full-dev path.
