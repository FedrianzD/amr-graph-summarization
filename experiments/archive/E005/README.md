# E005

## What this experiment tests

Does weight-decay regularisation (1e-4) reduce overfitting?

## Setup

- **Change from parent:** Compared with E004: add weight decay of 0.0001 to penalize large model weights.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 30.9148 | 15.1841 | 25.0192 |
| Cleaned | 31.8152 | 15.6757 | 25.7719 |

Train + dev time: ~00:15:17.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e005).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
