# indot5-gcn-abstractive

## What this experiment tests

Does a sentence GCN fused into the IndoT5 encoder improve abstractive summarization on Liputan6?
It is a port of Lina's IndoT5 + GCN pipeline ([README_ABS](https://github.com/linamardiana19/sbert-gcn/blob/main/README_ABS.md)),
originally run on XL-Sum. The ablation is the same run with `USE_GCN = False`.

## Setup

- **Notebook:** [`notebooks/liputan6/kaggle/train_indot5_gcn_abstractive_kaggle.ipynb`](../../notebooks/liputan6/kaggle/train_indot5_gcn_abstractive_kaggle.ipynb);
  the copy that was uploaded is in each run's `source/`. Exact settings are in each run's `config/config.json`.
- **Model:** base `Wikidepia/IndoT5-base` (not the AMR-to-text fine-tune), prefix `ringkas: `, 512 source / 64 target tokens.
- **Training:** Lina's defaults: 5 epochs, batch 8 × 2, LR 3e-4 (GCN 1e-3), fp32, Kaggle Tesla T4.
- **Selection:** best dev ROUGE-1. The `hybrid_tadaptive` run used Lina's fixed seed-42 sample of 1,000 dev documents;
  from 14 November 2026 the notebooks score all 10,972 each epoch (`VAL_GEN_LIMIT = None`). Dev loss always uses all 10,972.
  Runs selected on different dev sets are not directly comparable; `RUN_FULL_DEV = True` re-scores a finished run's best checkpoint on all dev documents.
- **Status:** `hybrid_tadaptive` run complete (dev only). Baseline, `amr_smatch` and test evaluation pending.

## Dev result (macro ROUGE F1 × 100, 1,000-document dev sample)

`indot5_gcn_hybrid_tadaptive_5ep_s42`:

| Epoch | Train loss | Dev loss | R1 | R2 | RL | `gate_mean` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (best) | 1.3934 | 1.8505 | 36.9616 | 19.1021 | 30.5599 | 0.145 |
| 2 | 1.1193 | 1.8099 | 36.7326 | 18.9873 | 30.4146 | 8.4e-5 |
| 3 | 0.9900 | 1.8238 | 35.9321 | 18.2621 | 29.6659 | 2.9e-7 |
| 4 | 0.8936 | 1.8704 | 35.7074 | 17.9694 | 29.2538 | 4.7e-8 |
| 5 | 0.8265 | 1.8997 | 35.5310 | 17.9072 | 29.2601 | 3.2e-7 |

- **The fusion gate collapsed.** `gate_mean` (average over the epoch) starts near 0.5 and is almost zero from epoch 2, so the
  encoder output is effectively plain IndoT5. Whether the graph did not help or the gate closed too fast is not known
  until the baseline is run.
- **Overfitting after epoch 2:** train loss keeps falling while dev loss rises and dev ROUGE drops.
- Not comparable with the extractive experiments: different task and a 1,000-document sample, single seed.

Timing: about 9 minutes of setup and 5.25 hours per epoch (training 4h50m in epoch 5), three Kaggle sessions.

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../datasets/bundles/liputan6_full_116663/):
116,663 train and 10,972 dev documents. Manifest SHA-256 `119ba3ae61cfd1d8f8d4ebb37d71a0899a74ca5482c66cc232b7d9fb02f0bf5d`.
Graph features are Lina's 768-dimensional SBERT MPNet vectors.

## Contents

- `runs/`
  - [`indot5_gcn_hybrid_tadaptive_5ep_s42/`](runs/indot5_gcn_hybrid_tadaptive_5ep_s42/): `config/`, `metrics/history.json`, `source/`.
    Checkpoints and the tokenized cache stay in the Kaggle output (notebook `fedrianzdharma/notebook415f157be6`, saved as a private dataset).

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
