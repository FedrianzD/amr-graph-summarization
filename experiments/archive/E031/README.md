# E031

## What this experiment tests

Does a pairwise ranking loss (positive sentences should score above negatives) improve sentence selection over BCE alone?

## Setup

- **Change from parent:** Compared with E024: add a pairwise ranking penalty (weight 0.2) encouraging positive-label sentences to score above negative-label sentences.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.9224 | 18.1281 | 28.3583 |
| Cleaned | 35.9710 | 18.7269 | 29.2362 |

Train + dev time: 01:01:14.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e031).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
