# E027

## What this experiment tests

Do learned position vectors beat fixed sinusoidal ones?

## Setup

- **Change from parent:** Compared with E024: learn the 16-number position vectors during training instead of keeping them fixed; position still enters before the graph layers.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.9588 | 18.1467 | 28.3833 |
| Cleaned | 35.9695 | 18.7257 | 29.2304 |

Train + dev time: 00:37:47.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e027).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
