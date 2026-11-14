# E034

## What this experiment tests

Does randomly dropping 20% of graph edges during training regularise the GCN?

## Setup

- **Change from parent:** Compared with E024: randomly remove 20% of undirected graph links during training; use the complete original graph at evaluation.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.9061 | 18.1325 | 28.3505 |
| Cleaned | 35.9525 | 18.7318 | 29.2274 |

Train + dev time: 00:28:20.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e034).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
