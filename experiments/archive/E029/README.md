# E029

## What this experiment tests

How much of E024's result comes from the full cohort? Same settings retrained on the historical top 50,000 documents.

## Setup

- **Change from parent:** Compared with E024: reduce training to the historical top 50,000 factuality-ranked documents and recompute the positive-label loss weight.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.7178 | 17.9871 | 28.1961 |
| Cleaned | 35.7284 | 18.5634 | 29.0398 |

Train + dev time: 00:15:53.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e029).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
