# E061

## What this experiment tests

Does training the E024 model on the full 193,702-document cohort, instead of 116,663 documents, improve it? Everything else is E024: SMATCH graph, sentence GCN with LayerNorm, fixed 16-number sinusoidal position encoding, learning rate 1e-4, 10 epochs, seed 42, top-2 with trigram blocking.

## Setup

- **Change from parent:** E024 + training cohort 116,663 -> 193,702 documents (new lock and bundle; first 116,663 IDs are E024's cohort in its original order, dev/test unchanged).
- **Training labels:** Our generated ROUGE oracle (max 2); 352,241 positive / 2,098,749 negative sentences.
- **Excluded:** 181 train documents without a valid SMATCH matrix (150 parser-failed, 31 scores above 1).
- **Status:** Completed (Colab, NVIDIA L4); best epoch 8; train + dev 00:20:40.

## Dev result (macro ROUGE F1 x 100, best dev-R1 checkpoint)

| | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| E061 raw | 34.9912 | 18.1106 | 28.4151 |
| E061 cleaned | 35.9505 | 18.6630 | 29.2196 |
| E024 raw | 34.9794 | 18.1984 | 28.4215 |

The differences from E024 are within single-seed noise.

## Decoding (unchanged checkpoint; threshold chosen on dev, test scored once)

| Split | Decoder | Raw R1 | Raw R2 | Raw RL | Cleaned R1 | Cleaned R2 | Cleaned RL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | Base: top-2 + trigram blocking | 34.9912 | 18.1106 | 28.4151 | 35.9506 | 18.6630 | 29.2195 |
| dev | TF-IDF selection | 34.9981 | 18.1523 | 28.4162 | 35.9613 | 18.7074 | 29.2238 |
| dev | TF-IDF threshold (dev-locked 0.0) | 34.9981 | 18.1523 | 28.4162 | 35.9613 | 18.7074 | 29.2238 |
| test | Base: top-2 + trigram blocking | 37.7123 | 20.7111 | 30.5739 | 38.7157 | 21.3147 | 31.4117 |
| test | TF-IDF selection | 37.7025 | 20.7421 | 30.5850 | 38.7087 | 21.3477 | 31.4272 |
| test | TF-IDF threshold (dev-locked 0.0) | 37.7025 | 20.7421 | 30.5850 | 38.7087 | 21.3477 | 31.4272 |

The dev search chose threshold 0.0, which equals TF-IDF selection.

Full record: [EXPERIMENTS.md](../../EXPERIMENTS.md#e061).

## Seed study (dev only)

The E061 configuration trained again with six more seeds (Colab, 19 November 2026). Only the seed differs.

| Seed | Dev R1 | Dev R2 | Dev RL | Best epoch | Evidence |
| ---: | ---: | ---: | ---: | ---: | --- |
| 42 | 34.9912 | 18.1106 | 28.4151 | 8 | [run](runs/smatch-s42/metrics/training_summary.json) |
| 123 | 35.0282 | 18.1973 | 28.4558 | 8 | [run](runs/smatch-s123/metrics/training_summary.json) |
| 7 | 34.9742 | 18.1310 | 28.4100 | 6 | [run](runs/smatch-s7/metrics/training_summary.json) |
| 2024 | 35.0064 | 18.1711 | 28.4288 | 8 | [run](runs/smatch-s2024/metrics/training_summary.json) |
| 2026 | 34.9858 | 18.1134 | 28.4197 | 7 | [run](runs/smatch-s2026/metrics/training_summary.json) |
| 43 | 34.9585 | 18.1034 | 28.3997 | 8 | [run](runs/smatch-s43/metrics/training_summary.json) |
| 45 | 34.9332 | 18.0888 | 28.3680 | 6 | [run](runs/smatch-s45/metrics/training_summary.json) |
| **Mean** | 34.9825 | 18.1308 | 28.4139 | | |
| **Sample std** | 0.0311 | 0.0393 | 0.0269 | | |
| **Range** | 34.9332 to 35.0282 | 18.0888 to 18.1973 | 28.3680 to 28.4558 | | |
| E024 (seed 42, 116,663 documents) | 34.9794 | 18.1984 | 28.4215 | 8 | [run](../E024/runs/smatch-s42/metrics/training_summary.json) |

Seed noise is about 0.03 R1 (sample standard deviation over seven seeds), so E061 and E024 are not distinguishable on dev. Details: [EXPERIMENTS.md](../../EXPERIMENTS.md#e061-seeds).

Decoding every seed's checkpoint (dev search chose threshold 0.0 for all seven, so TF-IDF threshold = TF-IDF selection):

| Split | Decoder | Raw R1 / R2 / RL (mean ± std over 7 seeds) | Cleaned R1 / R2 / RL |
| --- | --- | --- | --- |
| dev | Base: top-2 + trigram blocking | 34.9825 ± 0.0311 / 18.1308 ± 0.0393 / 28.4139 ± 0.0269 | 35.9640 ± 0.0521 / 18.6940 ± 0.0519 / 29.2373 ± 0.0436 |
| dev | TF-IDF selection (= threshold, dev chose 0.0) | 35.0051 ± 0.0255 / 18.1759 ± 0.0362 / 28.4248 ± 0.0228 | 35.9918 ± 0.0494 / 18.7433 ± 0.0494 / 29.2530 ± 0.0408 |
| test | Base: top-2 + trigram blocking | 37.7491 ± 0.0379 / 20.7692 ± 0.0490 / 30.6137 ± 0.0377 | 38.7706 ± 0.0551 / 21.3840 ± 0.0610 / 31.4685 ± 0.0510 |
| test | TF-IDF selection (= threshold, dev chose 0.0) | 37.7357 ± 0.0427 / 20.7888 ± 0.0502 / 30.6189 ± 0.0330 | 38.7605 ± 0.0612 / 21.4059 ± 0.0623 / 31.4785 ± 0.0470 |

TF-IDF selection gives a small, consistent dev gain and no reliable test gain; details in [EXPERIMENTS.md](../../EXPERIMENTS.md#e061-seeds).

E024 against E061's best seed (123) and the 7-seed mean, same script and cleaner; each model uses its own dev-locked threshold (E024 0.3, seed 123 0.0). Seed 123 is also above the seven-seed mean on test, so this pairing overstates the E061 advantage (see [EXPERIMENTS.md](../../EXPERIMENTS.md#e061-seeds)).

Dev:

| Model / decoder | Raw R1 | Raw R2 | Raw RL | Cleaned R1 | Cleaned R2 | Cleaned RL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E024 base (top-2 + trigram blocking) | 34.9794 | 18.1984 | 28.4215 | 36.0319 | 18.8008 | 29.3040 |
| E024 TF-IDF selection | 35.0128 | 18.2498 | 28.4378 | 36.0722 | 18.8572 | 29.3264 |
| E024 TF-IDF threshold (0.3) | 35.0132 | 18.2504 | 28.4381 | 36.0726 | 18.8578 | 29.3268 |
| E061 seed 123 base (top-2 + trigram blocking) | 35.0282 | 18.1973 | 28.4558 | 36.0539 | 18.7849 | 29.3149 |
| E061 seed 123 TF-IDF selection | 35.0514 | 18.2436 | 28.4687 | 36.0828 | 18.8355 | 29.3329 |
| E061 seed 123 TF-IDF threshold (0.0) | 35.0514 | 18.2436 | 28.4687 | 36.0828 | 18.8355 | 29.3329 |
| E061 7-seed mean base (top-2 + trigram blocking) | 34.9825 | 18.1308 | 28.4139 | 35.9640 | 18.6940 | 29.2373 |
| E061 7-seed mean TF-IDF selection | 35.0051 | 18.1759 | 28.4248 | 35.9918 | 18.7433 | 29.2530 |
| E061 7-seed mean TF-IDF threshold (0.0) | 35.0051 | 18.1759 | 28.4248 | 35.9918 | 18.7433 | 29.2530 |

Test:

| Model / decoder | Raw R1 | Raw R2 | Raw RL | Cleaned R1 | Cleaned R2 | Cleaned RL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E024 base (top-2 + trigram blocking) | 37.7152 | 20.7760 | 30.5320 | 38.7947 | 21.4241 | 31.4335 |
| E024 TF-IDF selection | 37.7352 | 20.8233 | 30.5679 | 38.8177 | 21.4735 | 31.4741 |
| E024 TF-IDF threshold (0.3) | 37.7346 | 20.8232 | 30.5677 | 38.8171 | 21.4734 | 31.4740 |
| E061 seed 123 base (top-2 + trigram blocking) | 37.8197 | 20.8528 | 30.6708 | 38.8756 | 21.4884 | 31.5539 |
| E061 seed 123 TF-IDF selection | 37.8236 | 20.8824 | 30.6771 | 38.8814 | 21.5196 | 31.5632 |
| E061 seed 123 TF-IDF threshold (0.0) | 37.8236 | 20.8824 | 30.6771 | 38.8814 | 21.5196 | 31.5632 |
| E061 7-seed mean base (top-2 + trigram blocking) | 37.7491 | 20.7692 | 30.6137 | 38.7706 | 21.3840 | 31.4685 |
| E061 7-seed mean TF-IDF selection | 37.7357 | 20.7888 | 30.6189 | 38.7605 | 21.4059 | 31.4785 |
| E061 7-seed mean TF-IDF threshold (0.0) | 37.7357 | 20.7888 | 30.6189 | 38.7605 | 21.4059 | 31.4785 |

## Length-only decoding

The TF-IDF selection rule without its TF-IDF check: rank by score, keep sentences of 8-55 whitespace tokens, take the top two, restore source order. Run on every seed's saved logits; nothing tuned, dev and test scored once.

| Split | Decoder | Raw R1 / R2 / RL (mean over 7 seeds) |
| --- | --- | --- |
| dev | Base: top-2 + trigram blocking | 34.9825 / 18.1308 / 28.4139 |
| dev | TF-IDF selection | 35.0051 / 18.1759 / 28.4248 |
| dev | Length-only | 35.0056 / 18.1757 / 28.4253 |
| test | Base: top-2 + trigram blocking | 37.7491 / 20.7692 / 30.6137 |
| test | TF-IDF selection | 37.7357 / 20.7888 / 30.6189 |
| test | Length-only | 37.7335 / 20.7864 / 30.6170 |

The TF-IDF check changes the selection in at most 2 of 10,972 documents per seed, so length-only and TF-IDF selection are practically the same decoder. Details and cleaned scores: [EXPERIMENTS.md](../../EXPERIMENTS.md#e061-length-only).

## Cohort

Uses [`datasets/bundles/liputan6_full_193702/`](../../datasets/bundles/README.md) under the lock [`datasets/locks/liputan6_train_193702/`](../../datasets/locks/liputan6_train_193702/README.md): 193,702 train, 10,972 dev and 10,972 test documents. Manifest SHA-256 `2b63fa6b637047387b28fd54640e32dd4351c04e6b506569d3677affd814f7f8`; bundle manifest `c47d2997972441506c6d22d35c7a4eefdb385511f610cf1a117a17b36701cbf0`.

## Contents

- `runs/smatch-s42/` - the training run (`checkpoint/best.pt`, `config/`, `metrics/`, `logs/`, `predictions/dev_predictions.jsonl`, `source/`).
- `runs/smatch-s{7,43,45,123,2024,2026}/` - the six seed-study runs (same layout).
- `analyses/seed-study/` - seed-study summary and the notebook copy that produced it.
- `analyses/seed-decoding/s{7,43,45,123,2024,2026}/` - base, TF-IDF selection and TF-IDF threshold decodings per seed.
- `analyses/decoding-length-only/` - 8-55-token filter without the TF-IDF check, all seven seeds, dev and test (`summary.json`, per-seed selections, script copy in `source/`).
- `analyses/decoding-selection/` - base, TF-IDF selection and TF-IDF threshold decodings on dev and test (`summary.json`, per-document selections, script copy in `source/`).

Every run folder follows the layout in [experiments/README.md](../README.md#run-folder-layout).
