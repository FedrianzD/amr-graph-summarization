# E017

## What this experiment tests

Does document-level context help? The scorer also receives the document's mean sentence representation.

## Setup

- **Change from parent:** Compared with E016: add the document's average sentence representation to the sentence-scoring head.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.7189 | 17.9551 | 28.1759 |
| Cleaned | 35.7006 | 18.5173 | 28.9988 |

Train + dev time: 00:10:38.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e017).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
