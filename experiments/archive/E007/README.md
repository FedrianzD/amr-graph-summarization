# E007

## What this experiment tests

Does the scorer gain from seeing both GCN layers' outputs (concatenated) instead of only the last layer?

## Setup

- **Change from parent:** Compared with E004: score sentences using the outputs of both graph layers together, rather than only the final layer.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 31.1000 | 15.2674 | 25.1515 |
| Cleaned | 32.0111 | 15.7670 | 25.9129 |

Train + dev time: ~00:16:27.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e007).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
