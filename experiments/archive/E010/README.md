# E010

## What this experiment tests

Is class-weighted BCE needed, or does plain BCE (no extra weight on positive sentences) work as well?

## Setup

- **Change from parent:** Compared with E007: give positive labels no extra loss weight, testing ordinary binary cross-entropy instead of class-weighted training.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 31.0718 | 15.1936 | 25.0528 |
| Cleaned | 31.9326 | 15.6655 | 25.7723 |

Train + dev time: 00:15:06.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e010).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
