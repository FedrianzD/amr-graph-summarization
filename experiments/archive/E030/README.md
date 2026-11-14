# E030

## What this experiment tests

Do long documents dominate training? The loss is averaged within each document before averaging across documents.

## Setup

- **Change from parent:** Compared with E024: average the classification loss within each document before averaging documents, so longer documents do not dominate through having more sentences.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.9222 | 18.1339 | 28.3482 |
| Cleaned | 35.9736 | 18.7359 | 29.2293 |

Train + dev time: 00:36:31.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e030).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)
- `history/`
  - [`e030-e040-recovery-1/`](history/e030-e040-recovery-1/) — Recovery restart #1 of the E030–E040 queue.
  - [`e030-e040-recovery-2/`](history/e030-e040-recovery-2/) — Recovery restart #2 of the E030–E040 queue.
  - [`e030-e040-stop-after-e037/`](history/e030-e040-stop-after-e037/) — Queue state when stopped after E037.
  - [`e030-e040-study-controller/`](history/e030-e040-study-controller/) — Controller source for the E030–E040 study queue.
  - [`e030-e040-study-results/`](history/e030-e040-study-results/) — Results summary of the E030–E040 study queue.

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
