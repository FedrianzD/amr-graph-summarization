# E001

## What this experiment tests

Baseline. Can SBERT sentence embeddings, passed through a GCN over a SMATCH-weighted AMR sentence graph, pick good extractive-summary sentences? (top 10,000 factuality-ranked training documents)

## Setup

- **Change from parent:** Baseline: encode sentence content with SBERT, exchange information through a SMATCH-weighted sentence graph, then rank sentences; train on the top 10,000 factuality-ranked documents.
- **Training labels:** Our generated ROUGE oracle (uncapped)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 29.4242 | 14.3966 | 23.9066 |
| Cleaned | 30.3790 | 14.9144 | 24.7030 |

Train + dev time: ~00:11:51.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e001).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
