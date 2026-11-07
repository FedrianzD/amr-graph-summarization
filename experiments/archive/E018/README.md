# E018

## What this experiment tests

Is a sparser graph better? Only SMATCH edges above the document mean + 1 standard deviation are kept.

## Setup

- **Change from parent:** Compared with E016: keep only stronger SMATCH links, above the document's mean similarity plus one population standard deviation.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.6877 | 17.9588 | 28.1637 |
| Cleaned | 35.6840 | 18.5277 | 28.9966 |

Train + dev time: 00:09:53.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e018).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)
- `analyses/`
  - [`validation/`](analyses/validation/) — Colab validation of the training bundle before the full run.

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
