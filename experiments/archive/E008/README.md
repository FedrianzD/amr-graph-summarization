# E008

## What this experiment tests

Ablation: does the sentence graph actually help? Cross-sentence edges are removed, so each sentence keeps only its self-loop.

## Setup

- **Change from parent:** Compared with E007: remove links between different sentences; each sentence keeps only its self-link, testing the value of graph information exchange.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 30.5698 | 14.9993 | 24.7111 |
| Cleaned | 31.4607 | 15.4843 | 25.4529 |

Train + dev time: 00:11:46.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e008).

## Contents

- `runs/`
  - [`s42/`](runs/s42/)
- `history/`
  - [`e008-e015-study-controller/`](history/e008-e015-study-controller/) — Controller source for the E008–E015 study queue.

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
