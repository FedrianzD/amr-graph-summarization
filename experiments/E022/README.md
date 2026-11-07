# E022

## What this experiment tests

Does training on the full locked cohort (116,663 documents) beat the 50,000 factuality-ranked subset?

## Setup

- **Change from parent:** Compared with E019: expand training from 50,000 factuality-ranked documents to the locked full cohort of 116,663 documents.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.9368 | 18.1331 | 28.3683 |
| Cleaned | 35.9794 | 18.7272 | 29.2399 |

Train + dev time: 00:27:34.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e022).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)
- [`inputs/`](inputs/) — prepared training bundle (sentence features, graph matrices, saved oracle labels, split manifest). Reused by E024 and the later full-cohort runs (see EXPERIMENTS.md for each cohort).

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
