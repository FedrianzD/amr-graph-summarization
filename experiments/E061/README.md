# E061: extractive summarization with a sentence GCN

**Question:** does an SBERT + SMATCH sentence GCN trained on the full 193,702-document
Liputan6 cohort beat the same model trained on 116,663 documents (E024)?

## Setup

| | |
| --- | --- |
| Data | bundle `liputan6_full_193702`: 193,702 train, 10,972 dev, 10,972 test |
| Graph | one node per sentence; edges weighted by SMATCH similarity of the sentences' AMR graphs |
| Node features | SBERT MPNet sentence embedding (768) + 16-d sinusoidal sentence position |
| Model | 2 GCN layers (256) with LayerNorm and a residual projection, MLP scorer |
| Labels | greedy ROUGE-1 oracle, at most 2 sentences (352,241 positive / 2,098,749 negative) |
| Training | weighted BCE (pos weight 5.96), Adam LR 1e-4, batch 16, 10 epochs, best dev ROUGE-1 kept |
| Summary | top 2 sentences, trigram blocking |
| Notebooks | [`e061_train.ipynb`](../../notebooks/e061_train.ipynb), [`e061_inference.ipynb`](../../notebooks/e061_inference.ipynb) |

## Results (macro ROUGE F1 × 100)

Seed 42, best epoch 8, NVIDIA L4, training + dev 21 minutes:

| Split | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| dev | 34.9912 | 18.1106 | 28.4151 |
| test | 37.7123 | 20.7111 | 30.5739 |

Seven seeds (42, 123, 7, 2024, 2026, 43, 45), mean ± sample standard deviation:

| Split | R1 | R2 | RL |
| --- | ---: | ---: | ---: |
| dev | 34.9825 ± 0.0311 | 18.1308 ± 0.0393 | 28.4139 ± 0.0269 |
| test | 37.7491 ± 0.0379 | 20.7692 ± 0.0490 | 30.6137 ± 0.0377 |

E024 (116,663 training documents, seed 42) scored dev 34.9794 / 18.1984 / 28.4215.
The difference is within seed noise (about 0.03 R1), so the extra 77,039 training
documents do not measurably help this model.
