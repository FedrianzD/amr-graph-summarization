# E037–E055: Colab experiments with shared data

E037 was cancelled at user request and its run directory moved to the Windows
Recycle Bin. E030–E036 remain preserved. E038–E040 will not run automatically.

The updated notebook includes E037–E040 as well as the fifteen new candidates.
E037 tests dropout0.1; E038 tests weight decay0.001; E039 repeats E024 at seed123;
E040 repeats the best E030–E038 candidate at seed123. Selection uses embedded
completed E030–E036 summaries and verified E037/E038 results, and is frozen
before E039 starts. E041–E055 never enter that challenger selection.

All candidates start independently from E024, from scratch: ordered
116,663 train documents, full 10,972 dev, frozen embeddings and SMATCH, sinusoidal
position16, LayerNorm, concatenate both GCN layers, hidden256, dropout0.3,
Adam LR1e-4/weight decay0, batch16, ten epochs, seed42, original automatic
positive weight, greedy ROUGE-1 labels capped2, top2/trigram decoding.
Only the listed factor changes. Best checkpoint is selected by dev ROUGE-1.
Test evaluation is disabled. E024 scored 34.9794/18.1984/28.4215 (R1/R2/RL).

| ID | Change from E024 | Hypothesis |
| --- | --- | --- |
| E041 | Constant LR 0.00005 | Finer optimization steps |
| E042 | Constant LR 0.000075 | Nearby lower learning rate |
| E043 | Constant LR 0.00015 | Faster learning within ten epochs |
| E044 | Constant LR 0.0002 | Intermediate between previously tested rates |
| E045 | Both hidden dropouts 0.2 | Less regularization |
| E046 | Both hidden dropouts 0.4 | More feature regularization |
| E047 | Adam weight decay 0.00001 | Mild parameter regularization |
| E048 | Adam weight decay 0.0001 | Moderate regularization on full cohort |
| E049 | Adam weight decay 0.0005 | Stronger regularization |
| E050 | BCE + 0.05 × document listwise loss | Weak ranking auxiliary |
| E051 | BCE + 0.1 × document listwise loss | Intermediate auxiliary |
| E052 | BCE + 0.5 × document listwise loss | Stronger ranking objective |
| E053 | Top5 positive neighbors, symmetric union | Less aggressive sparsity than E033 |
| E054 | Top8 positive neighbors, symmetric union | Preserve more useful graph connections |
| E055 | Hidden384, head768→192→1 | Intermediate model capacity |

Listwise targets are uniform over oracle-positive sentences, with log-softmax
within each document; mean across documents with positives. No-positive documents
still contribute weighted BCE but no listwise term. BCE stays node-averaged.
Graph ties use lower sentence index. Retained weights stay unchanged and GCN adds
self-loops. Graph transforms run in memory for train and dev.

## Colab Run all

Local alternative: `notebooks/liputan6/local/train_gcn_local_e037_e055.ipynb` uses the
`generate_amr` Conda kernel, existing local bundle/reference and historical runs.
It loads shared data once and saves to `runs/e037-e055-local`; no Drive setup or
package installation is performed. The experiment definitions and selection
rules are identical to the Colab notebook. Creating it does not launch training.

Open `notebooks/liputan6/colab/train_gcn_colab_e037_e055.ipynb`. Select a GPU runtime
with enough host RAM for the full cohort (high-RAM recommended). Set BUNDLE_ON_DRIVE
to the existing colab_full_amr_training bundle and RESULTS_ON_DRIVE to a new study folder.
The notebook embeds its runner, helper and E024 reference evidence; no project
clone/import or separate code upload is needed. It mounts Drive, installs only
missing workflow dependencies without replacing CUDA Torch, stages verified
bundle files locally (supports complete .pt or manifest-listed chunks), then
loads verified train/dev graphs into host RAM once, then presents a Markdown
description and a separate run cell for each experiment from E037 through E055.
Runs share immutable CPU tensors but copy graph containers to isolate edge
transformations; each run resets its seed and constructs a new model/optimizer.

Each run writes directly to Drive: config, exact ordered manifests, frozen source,
best.pt, best dev predictions, history, diagnostics, runtime and peak GPU memory.
Completion additionally requires strict checkpoint reload, ten epochs, matching
metrics/config, and a completion marker. A SHA256 receipt covers every output.
RESULTS.json/RESULTS.md summarize completed runs. A failure stops the sequence.
Run all again skips only verified completed runs. An incomplete folder causes a
clear stop; no automatic retry/overwrite or optimizer resume. To restart intentionally,
preserve the partial folder and choose a new result root or manually move that
one partial folder before rerunning. Closing Colab/disconnection is not a guarantee
that the runtime continues; Drive retains files already saved, not unsaved work.

These are exploratory single-seed candidates. Crossing35 is not guaranteed and
selection over fifteen dev trials is optimistic; confirm promising configurations
with matched second seeds before claiming a reliable improvement. Colab hardware
and package versions may differ from local E024 and are recorded per run.
