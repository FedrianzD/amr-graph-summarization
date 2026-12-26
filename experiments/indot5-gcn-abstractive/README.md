# IndoT5 + sentence GCN: abstractive summarization

**Question:** does a sentence GCN fused into the IndoT5 encoder improve abstractive
summarization on Liputan6? It is a port of Lina's IndoT5 + GCN pipeline
([gcn-summarization](https://github.com/linamardiana19/gcn-summarization/blob/main/docs/05_abstractive_experiments.md)),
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
| `indot5_gcn_amr_smatch_3ep_s42` | `liputan6_full_193702` | 36.9711 | 19.2091 | 30.8825 | 40.7101 | 22.8273 | 34.1350 |
| `indot5_gcn_amr_smatch_absent20_3ep_s42` | `liputan6_absent20_130531` | 36.8990 | 19.0901 | 30.7975 | 40.0475 | 22.2437 | 33.4782 |
| `indot5_gcn_amr_smatch_noabsent_3ep_s42` | `liputan6_noabsent_51290` | 37.0265 | 19.1657 | 30.7330 | 39.9685 | 22.0715 | 33.1359 |

Single seed, Kaggle Tesla T4. The checkpoints are in each run's Kaggle output.

The two graphs score almost the same. In both full-data runs the fusion gate collapses
after epoch 1 (`gate_mean` per epoch: `hybrid_tadaptive` 0.088 → 4e-7 → 3e-9,
`amr_smatch` 0.087 → 2e-6 → 7e-7), so the best (epoch-3) checkpoints barely use the
graph. On the filtered bundles the gate stays higher (`absent20` 0.111 → 4e-4 → 4e-4,
best epoch 2; `noabsent` 0.206 → 0.018 → 0.020, best epoch 1). Filtering costs about
0.7 test ROUGE-1 but leaves fewer entities in the summaries that are absent from the
article.

Named entities in the generated summaries are checked against the articles in
[docs/summary_entity_check.md](../../docs/summary_entity_check.md).

An earlier 5-epoch run on the 116,663-document cohort showed the fusion gate
collapsing after epoch 1 (`gate_mean` 0.145 → ~0), i.e. the decoder stopped using
the graph, and dev ROUGE fell from epoch 2 on. Whether the graph helps at all needs
the `USE_GCN = False` baseline, which has not been run yet.

## Planned runs

- Baseline: `USE_GCN = False` on `liputan6_full_193702`.
- `hybrid_tadaptive` on `liputan6_noabsent_51290` and `liputan6_absent20_130531`: the
  graph does not read AMR, so these runs test the document selection alone.
