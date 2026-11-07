# E020

## What this experiment tests

Does attention-based message passing (GATv2 using SMATCH edge weights) beat plain graph convolution?

## Setup

- **Change from parent:** Compared with E016: replace graph convolution with GATv2 attention using SMATCH edge weights.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.5907 | 17.8426 | 28.0637 |
| Cleaned | 35.5279 | 18.3810 | 28.8508 |

Train + dev time: 00:13:57.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e020).

## Contents

- `runs/`
  - [`s42-retry1/`](runs/s42-retry1/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
