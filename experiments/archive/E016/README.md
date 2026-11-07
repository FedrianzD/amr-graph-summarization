# E016

## What this experiment tests

How much does sentence position matter? A fixed 16-dimensional position encoding is added before the graph layers (tests how much lead/position bias the model can exploit).

## Setup

- **Change from parent:** Compared with E007: append a fixed 16-number encoding of sentence position before the graph layers, allowing the model to use sentence order.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.7141 | 17.9898 | 28.1963 |
| Cleaned | 35.7117 | 18.5608 | 29.0319 |

Train + dev time: 00:09:42.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e016).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)
- [`inputs/`](inputs/) — prepared training bundle (sentence features, graph matrices, saved oracle labels, split manifest).
- `analyses/`
  - [`validation/`](analyses/validation/) — Colab validation of the training bundle before the full run.

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
