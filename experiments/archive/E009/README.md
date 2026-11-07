# E009

## What this experiment tests

Does an even lower learning rate (1e-4) help the layer-concatenation model?

## Setup

- **Change from parent:** Compared with E007: reduce the constant learning rate from 0.0003 to 0.0001.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 31.0400 | 15.2042 | 25.0539 |
| Cleaned | 31.9511 | 15.7000 | 25.8152 |

Train + dev time: 00:16:05.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e009).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
