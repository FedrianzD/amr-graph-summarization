# E036

## What this experiment tests

Is the model capacity-limited? Graph hidden size 512 (from 256) and a larger scoring head.

## Setup

- **Change from parent:** Compared with E024: enlarge graph hidden size from 256 to 512 and use a larger scoring head (1024 → 256 → 1).
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.9229 | 18.1353 | 28.3763 |
| Cleaned | 35.9452 | 18.7212 | 29.2342 |

Train + dev time: 00:25:19.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e036).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
