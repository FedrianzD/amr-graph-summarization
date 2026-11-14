# E024

## What this experiment tests

On the full cohort, does a lower learning rate (1e-4) help? E024 became the reference model; its variants test alternative graph similarities (WLK, REMATCH), a FLAG feature pilot, and decoding/threshold changes on the same checkpoint.

## Setup

- **Change from parent:** Compared with E022: reduce the constant learning rate from 0.0003 to 0.0001; keep full-cohort training, SMATCH graph and fixed early position encoding.
- **Training labels:** Our generated ROUGE oracle (max 2)
- **Status:** Completed

## Dev result (macro ROUGE F1 × 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| Raw | 34.9794 | 18.1984 | 28.4215 |
| Cleaned | 36.0319 | 18.8008 | 29.3040 |

Train + dev time: 00:29:20.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e024).

## Cohort

Uses the standalone full-cohort bundle [`datasets/bundles/liputan6_full_116663/`](../../datasets/bundles/liputan6_full_116663/): 116,663 train and 10,972 dev documents.

## Contents

- `runs/`
  - [`flag-pilot-s42/`](runs/flag-pilot-s42/) — FLAG pilot on a 1,000-document training cohort: `original` vs `hybrid` BERT word features.
  - [`rematch-no-verbatlas-s42/`](runs/rematch-no-verbatlas-s42/) — E024 retrained with REMATCH graph similarity (no VerbAtlas mapping).
  - [`smatch-s42/`](runs/smatch-s42/) — Reference E024 checkpoint (SMATCH graph, seed 42); also holds held-out test scores.
  - [`wlk-h2-s42/`](runs/wlk-h2-s42/) — E024 retrained with WLK (h=2) AMR graph similarity instead of SMATCH.
- `analyses/`
  - [`amr2text/`](analyses/amr2text/) — AMR-to-text pilot runs (1 and 10 dev documents) and token audit.
  - [`decoding-selection/`](analyses/decoding-selection/) — Sentence-selection rules on the same E024 checkpoint (no retraining): `tfidf-redundancy-{dev,test}` (the paper-style rule, TF-IDF cosine redundancy), `smatch-redundancy-dev`, `tfidf-threshold` and `tfidf-threshold-cleaned` (sigmoid threshold 0.3).
  - [`flag-pilot/`](analyses/flag-pilot/) — Audits, predictions, error review and validation workbook for the FLAG pilot.
  - [`indot5-dev-generation/`](analyses/indot5-dev-generation/) — IndoT5 AMR-to-text generation of dev summaries from the selected sentences.
  - [`oracle-threshold-study/`](analyses/oracle-threshold-study/) — Decoding with a sigmoid score threshold instead of a fixed top-2.
  - [`smatch-train1000-full-dev/`](analyses/smatch-train1000-full-dev/) — SMATCH model from the 1,000-document pilot cohort evaluated on the full dev set.
  - [`test-decoding-raw-vs-cleaned/`](analyses/test-decoding-raw-vs-cleaned/) — Frozen decoders (TF-IDF / SMATCH redundancy) on the test set, raw and with the publisher prefix removed.
- `history/`
  - [`e024-e025-launch/`](history/e024-e025-launch/) — Launch receipts and code used to start E024 and E025.

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
