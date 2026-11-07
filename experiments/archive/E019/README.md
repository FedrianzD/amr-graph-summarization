# E019

## What this experiment tests

Does LayerNorm on hidden features stabilise or improve training?

## Setup

- **Change from parent:** Compared with E016: add LayerNorm to normalize hidden features.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.7891 | 18.0844 | 28.2567 |
| Cleaned | 35.8608 | 18.6976 | 29.1540 |

Train + dev time: 00:10:03.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e019).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
