# E006

## What this experiment tests

Is 30% dropout too strong? Tests 20%.

## Setup

- **Change from parent:** Compared with E004: reduce hidden-feature dropout from 30% to 20% during training.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 30.9763 | 15.2223 | 25.0631 |
| Cleaned | 31.8717 | 15.7139 | 25.8113 |

Train + dev time: ~00:38:46.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e006).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
