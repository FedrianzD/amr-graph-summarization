# E033

## What this experiment tests

Is a sparser graph better? Each sentence keeps only its three strongest SMATCH neighbours.

## Setup

- **Change from parent:** Compared with E024: retain each sentence's three strongest positive SMATCH neighbors; keep an undirected link if either sentence selects the other.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.8831 | 18.1288 | 28.3400 |
| Cleaned | 35.9184 | 18.7233 | 29.2086 |

Train + dev time: 00:23:40.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e033).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
