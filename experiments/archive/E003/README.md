# E003

## What this experiment tests

Does more training data help? 50,000 instead of 10,000 factuality-ranked documents.

## Setup

- **Change from parent:** Compared with E002: increase training data from 10,000 to 50,000 factuality-ranked documents.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 30.8763 | 15.1413 | 24.9831 |
| Cleaned | 31.7808 | 15.6371 | 25.7400 |

Train + dev time: ~00:17:21.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e003).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
