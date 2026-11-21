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
- **Status:** two `hybrid_tadaptive` runs complete (see [results on all dev and test](#results-on-all-dev-and-test-21-november-2026)); the second has a test score. Baseline (`USE_GCN = False`) and `amr_smatch` pending.

## Results on all dev and test (21 November 2026)

Macro ROUGE F1 × 100 on all 10,972 dev documents and all 10,972 test documents.

| Run | Train cohort | Epochs | Best epoch picked on | Dev R1 | Dev R2 | Dev RL | Test R1 | Test R2 | Test RL |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `indot5_gcn_hybrid_tadaptive_5ep_s42`, best checkpoint re-scored on all dev | 116,663 | 5 | 1,000-document dev sample | 37.10 | 19.19 | 30.74 | – | – | – |
| `indot5_gcn_hybrid_tadaptive_3ep_s42` | 193,702 | 3 | all 10,972 dev | 37.1037 | 19.2729 | 31.0777 | 40.6902 | 22.7931 | 34.1263 |

- **First row:** only the rounded values pasted from Kaggle (fraction to four decimals, so ±0.005 here); its full-dev
  scores and predictions were not downloaded.
- **Second row:** config, dev/test scores and predictions are in [`runs/indot5_gcn_hybrid_tadaptive_3ep_s42/`](runs/indot5_gcn_hybrid_tadaptive_3ep_s42/).
  Manifest `datasets/bundles/liputan6_full_193702/split_manifest.json`, SHA-256 `2b63fa6b...f7f8`, the same file as the
  authoritative `datasets/locks/liputan6_train_193702/split_manifest.json`. Both prediction files have 10,972 unique IDs
  in the lock's dev/test order, and their per-document means reproduce the saved scores.
- **Comparison:** dev R1 is the same (37.10); the second run is +0.08 R2 and +0.34 RL. It changes three things at once (cohort,
  epoch count, selection set), so the difference cannot be credited to any one of them. Single seed each.
- The first run scores higher on all dev (37.10 R1) than on its 1,000-document sample (36.96), so that sample was slightly
  harder than the full dev set.
- Test has now been viewed for the second run.
- **History is partial:** only epoch 1 was copied (train loss 1.3692, dev loss 1.7370, dev 37.0142 / 19.3014 / 30.8972,
  `gate_mean` 0.088). The final dev score (37.1037) is above epoch 1, so the best epoch is probably 2 or 3. Epochs 2 and 3, and
  whether the gate collapsed again, are still to record from `metrics/history.jsonl` on Kaggle. No `source/` copy of the uploaded notebook yet.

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

The two runs use different standalone full-cohort bundles. Dev and test (10,972 documents each) are identical in both.

| Run | Bundle | Train documents | Manifest SHA-256 |
| --- | --- | ---: | --- |
| `indot5_gcn_hybrid_tadaptive_5ep_s42` | [`datasets/bundles/liputan6_full_116663/`](../../datasets/bundles/liputan6_full_116663/) | 116,663 | `119ba3ae61cfd1d8f8d4ebb37d71a0899a74ca5482c66cc232b7d9fb02f0bf5d` |
| `indot5_gcn_hybrid_tadaptive_3ep_s42` | [`datasets/bundles/liputan6_full_193702/`](../../datasets/bundles/liputan6_full_193702/) | 193,702 | `2b63fa6b637047387b28fd54640e32dd4351c04e6b506569d3677affd814f7f8` |

New runs use the 193,702 bundle, which is the authoritative lock ([`datasets/locks/liputan6_train_193702/`](../../datasets/locks/liputan6_train_193702/README.md)).
Its first 116,663 train IDs are the older lock in the same order.
Graph features are Lina's 768-dimensional SBERT MPNet vectors.

## Contents

- `runs/`
  - [`indot5_gcn_hybrid_tadaptive_5ep_s42/`](runs/indot5_gcn_hybrid_tadaptive_5ep_s42/): `config/`, `metrics/history.json`, `source/`.
    Checkpoints and the tokenized cache stay in the Kaggle output (notebook `fedrianzdharma/notebook415f157be6`, saved as a private dataset).
  - [`indot5_gcn_hybrid_tadaptive_3ep_s42/`](runs/indot5_gcn_hybrid_tadaptive_3ep_s42/): `config/`, `metrics/` (dev/test scores,
    epoch-1 history), `predictions/` (dev/test per-document outputs, untracked). Checkpoints stay on Kaggle.

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
