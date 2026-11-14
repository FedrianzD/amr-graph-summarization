# E032

## What this experiment tests

Does a document-level listwise loss improve sentence selection over BCE alone?

## Setup

- **Change from parent:** Compared with E024: add a document-level listwise loss (weight 0.2) encouraging score distribution toward the target sentences.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.9621 | 18.1259 | 28.4097 |
| Cleaned | 35.9815 | 18.7096 | 29.2635 |

Train + dev time: 00:46:29.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e032).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
