# IndoT5 + sentence GCN: abstractive summarization

**Question:** does a sentence GCN fused into the IndoT5 encoder improve abstractive
summarization on Liputan6? It is a port of Lina's IndoT5 + GCN pipeline
([README_ABS](https://github.com/linamardiana19/sbert-gcn/blob/main/README_ABS.md)),
originally run on XL-Sum. The ablation is the same run with `USE_GCN = False`.

## Setup

| | |
| --- | --- |
| Model | `Wikidepia/IndoT5-base`, prefix `ringkas: `, 512 source / 64 target tokens |
| Graph (`GRAPH`) | `hybrid_tadaptive`: edge if SBERT cosine > max(mean − std, 0) or shared TF-IDF vocabulary, weight 0.5 × cosine + 0.5 × TF-IDF. `amr_smatch`: the SMATCH similarity of the sentences' AMR graphs |
| Fusion | sentence nodes = mean of their token states → 2-layer GCN → zero-initialised projection, added to every token through a sigmoid gate |
| Training | 3 epochs, batch 8 × 2, AdamW LR 3e-4 (GCN 1e-3), 5% warm-up, fp32 |
| Decoding | beam 4, no repeated trigrams, max 64 new tokens |
| Selection | best dev ROUGE-1 over all 10,972 dev articles |
| Notebooks | [`indot5_train_kaggle.ipynb`](../../notebooks/indot5_train_kaggle.ipynb) (Kaggle), [`indot5_train.ipynb`](../../notebooks/indot5_train.ipynb) and [`indot5_inference.ipynb`](../../notebooks/indot5_inference.ipynb) (Colab, same flow) |

## Results (macro ROUGE F1 × 100)

| Run | Bundle | Dev R1 | Dev R2 | Dev RL | Test R1 | Test R2 | Test RL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `indot5_gcn_hybrid_tadaptive_3ep_s42` | `liputan6_full_193702` | 37.1037 | 19.2729 | 31.0777 | 40.6902 | 22.7931 | 34.1263 |

Single seed, Kaggle Tesla T4. The checkpoint is in that run's Kaggle output.

An earlier 5-epoch run on the 116,663-document cohort showed the fusion gate
collapsing after epoch 1 (`gate_mean` 0.145 → ~0), i.e. the decoder stopped using
the graph, and dev ROUGE fell from epoch 2 on. Whether the graph helps at all needs
the `USE_GCN = False` baseline, which has not been run yet.

## Planned runs

- Baseline: `USE_GCN = False` on `liputan6_full_193702`.
- AMR graph: `GRAPH = "amr_smatch"`.
- Training data without AMR-hallucinated entities: `liputan6_noabsent_51290` and
  `liputan6_absent20_130531` (same dev/test). With `hybrid_tadaptive` the graph does not
  read AMR, so these bundles then test the document selection only.
