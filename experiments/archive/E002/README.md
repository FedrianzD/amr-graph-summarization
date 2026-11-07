# E002

## What this experiment tests

Do training labels that match the prediction budget help? The generated ROUGE oracle is capped at two sentences, the same number the model selects.

## Setup

- **Change from parent:** Compared with E001: generate training targets containing at most two sentences; E001 allowed more than two.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 29.6389 | 14.4274 | 23.9971 |
| Cleaned | 30.5231 | 14.9047 | 24.7310 |

Train + dev time: ~00:10:59.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e002).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
