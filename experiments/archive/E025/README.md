# E025

## What this experiment tests

Does learning-rate warmup (4,000 steps) with inverse-square-root decay beat a constant learning rate?

## Setup

- **Change from parent:** Compared with E024: gradually increase the learning rate over 4,000 updates to 0.0001, then decrease it with an inverse-square-root schedule.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.9093 | 18.1325 | 28.3514 |
| Cleaned | 35.9176 | 18.7090 | 29.1947 |

Train + dev time: 00:34:15.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e025).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
