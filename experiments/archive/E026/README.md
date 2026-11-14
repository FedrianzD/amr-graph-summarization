# E026

## What this experiment tests

Is relative position (0–1 within the document) a better position signal than the absolute sentence index?

## Setup

- **Change from parent:** Compared with E024: encode a sentence's relative location within its document (0–1) instead of its absolute sentence number.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.8830 | 18.1053 | 28.3220 |
| Cleaned | 35.9378 | 18.7086 | 29.2041 |

Train + dev time: 00:33:10.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e026).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
