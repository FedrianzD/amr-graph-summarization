# E028

## What this experiment tests

Is the 16-number position encoding too small? Tests 32.

## Setup

- **Change from parent:** Compared with E024: increase fixed position-vector size from 16 to 32 numbers.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.9681 | 18.1637 | 28.4102 |
| Cleaned | 35.9950 | 18.7514 | 29.2708 |

Train + dev time: 00:45:00.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e028).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
