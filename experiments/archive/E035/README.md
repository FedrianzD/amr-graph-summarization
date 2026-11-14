# E035

## What this experiment tests

Does a skip connection help? The scorer also receives the projected original sentence features.

## Setup

- **Change from parent:** Compared with E024: give the scoring head the projected original sentence features alongside both graph-layer outputs.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.8820 | 18.1122 | 28.3539 |
| Cleaned | 35.9137 | 18.7018 | 29.2174 |

Train + dev time: 00:26:56.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e035).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
