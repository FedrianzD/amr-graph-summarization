# E004

## What this experiment tests

Is the learning rate too high? Constant 3e-4 instead of 1e-3.

## Setup

- **Change from parent:** Compared with E003: reduce the constant learning rate from 0.001 to 0.0003, making smaller parameter updates.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 31.0568 | 15.2610 | 25.1552 |
| Cleaned | 31.9704 | 15.7606 | 25.9203 |

Train + dev time: ~00:14:20.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e004).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
