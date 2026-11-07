# E021

## What this experiment tests

Which training labels are better: the dataset's provided `extractive_summary` labels or our generated ROUGE oracle?

## Setup

- **Change from parent:** Compared with E019: train on the dataset's original sentence labels instead of our generated ROUGE targets; retain all provided targets.
- **Training labels:** Original dataset (`extractive_summary`)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.5616 | 17.8319 | 28.0981 |
| Cleaned | 35.5222 | 18.3834 | 28.9030 |

Train + dev time: 00:20:45.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e021).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
