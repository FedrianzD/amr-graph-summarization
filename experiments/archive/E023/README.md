# E023

## What this experiment tests

Is the model under-trained? Allows 20 epochs instead of 10; checkpoint still chosen by dev ROUGE-1.

## Setup

- **Change from parent:** Compared with E022: allow 20 training epochs instead of 10; still choose the checkpoint using validation ROUGE-1.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.9435 | 18.0837 | 28.3837 |
| Cleaned | 35.9383 | 18.6528 | 29.2170 |

Train + dev time: 00:48:41.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e023).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
