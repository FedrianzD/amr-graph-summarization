<div align="center">

# Graph-Based Summarization of Indonesian News with AMR

**Does knowing how the sentences of an article relate to each other help a model summarize it?**

[![Python 3.10](https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyTorch Geometric 2.8](https://img.shields.io/badge/PyTorch%20Geometric-2.8-3C2179)](https://pytorch-geometric.readthedocs.io/)
[![Dataset: Liputan6](https://img.shields.io/badge/dataset-Liputan6-2E7D32)](https://aclanthology.org/2020.aacl-main.60/)
[![License: non-commercial research](https://img.shields.io/badge/license-non--commercial%20research-lightgrey)](LICENSE)

[Overview](#overview) · [Models](#models) · [Results](#results) · [Getting started](#getting-started) · [Data](#data) · [Documentation](#documentation) · [License](#license)

</div>

This repository tests that question on the Indonesian news dataset Liputan6. Each article becomes
a graph with one node per sentence, and a graph convolutional network (GCN) passes information
between similar sentences. Similarity is measured on the sentences' meaning, using Abstract
Meaning Representation (AMR), or on their text.

## Overview

| Approach | Model | Sentence graph | Output |
| --- | --- | --- | --- |
| Extractive | [E061](experiments/E061/README.md): SBERT + GCN | `amr_smatch` | two sentences selected from the article |
| Abstractive | [IndoT5 + GCN](experiments/indot5-gcn-abstractive/README.md) | `amr_smatch` or `hybrid_tadaptive` | a newly written summary |

- **`amr_smatch`** connects sentences by the SMATCH similarity of their AMR graphs.
- **`hybrid_tadaptive`** connects sentences by SBERT cosine similarity and shared TF-IDF vocabulary.

## Models

### Extractive: E061

```mermaid
flowchart LR
    A["Article sentences"] --> B["SBERT embedding and position"]
    A --> C["AMR graphs"] --> D["SMATCH similarity"]
    B --> E["2-layer GCN"]
    D --> E
    E --> F["MLP scorer"] --> G["Top 2 sentences"]
```

### Abstractive: IndoT5 + GCN

```mermaid
flowchart LR
    A["Article sentences"] --> B["IndoT5 encoder"]
    A --> C["Sentence graph"]
    B --> D["Mean per sentence"] --> E["2-layer GCN"]
    C --> E
    E --> F["Gated fusion"]
    B --> F
    F --> G["IndoT5 decoder"] --> H["Summary"]
```

## Results

ROUGE F1 × 100 on the 10,972 Liputan6 test articles. All models were trained on 193,702 articles.

| Approach | Model | Graph | Seeds | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Extractive | E061 | `amr_smatch` | mean of 7 | 37.75 | 20.77 | 30.61 |
| Abstractive | IndoT5 + GCN | `hybrid_tadaptive` | 1 | 40.69 | 22.79 | 34.13 |
| Abstractive | IndoT5 + GCN | `amr_smatch` | 1 | 40.71 | 22.83 | 34.14 |

- **The two graphs perform almost the same**, and IndoT5 nearly stops using the graph after the
  first epoch. IndoT5 without a GCN has not been run yet, so these results do not show that the
  graph helps.
- **Filtering the training data reduces unsupported names.** Training on `noabsent` (see
  [Data](#data)) lowers the share of test summaries that name an entity not found in the article
  from 3.47% to 2.36%, and ROUGE-1 by about 0.7. It also removes three quarters of the training
  articles, so the cause is not settled. Details: [entity check](docs/summary_entity_check.md).

### Comparison with XL-Sum

Lina Mardiana's [gcn-summarization](https://github.com/linamardiana19/gcn-summarization) runs the
same IndoT5 + GCN design on Indonesian XL-Sum. Test ROUGE-1, one seed each:

| IndoT5 variant | XL-Sum ([her results](https://github.com/linamardiana19/gcn-summarization/blob/main/docs/06_experimental_results.md)) | Liputan6 (this repository) |
| --- | ---: | ---: |
| without a GCN | 37.14 | not run yet |
| with GCN, `hybrid_tadaptive` | 37.20 | 40.69 |
| with GCN, SMATCH graph | 37.37 | 40.71 |

Compare scores within a column only: the datasets and the number of epochs differ.

## Getting started

Each notebook needs a GPU and a [data bundle](#data), and nothing else from this repository.

| | Train | Score a trained model |
| --- | --- | --- |
| E061 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FedrianzD/amr-graph-summarization/blob/main/notebooks/e061_train.ipynb) about 20 minutes on an L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FedrianzD/amr-graph-summarization/blob/main/notebooks/e061_inference.ipynb) about 10 minutes |
| IndoT5 + GCN | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FedrianzD/amr-graph-summarization/blob/main/notebooks/indot5_train.ipynb) or [Kaggle](notebooks/README.md#kaggle), about 5 hours per epoch on a T4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FedrianzD/amr-graph-summarization/blob/main/notebooks/indot5_inference.ipynb) 1–2 hours per split on a T4 |

1. Put the bundle in Google Drive.
2. In the notebook, set `DATA` to the folder that contains the bundle.
3. For IndoT5, choose the experiment: `BUNDLE` (training data), `GRAPH` (`amr_smatch` or
   `hybrid_tadaptive`) and `USE_GCN` (`False` for the baseline).
4. Run all cells.

<details>
<summary>Local setup for the data scripts</summary>

```bash
git clone https://github.com/FedrianzD/amr-graph-summarization.git
cd amr-graph-summarization
conda create --name amr-graph-summarization python=3.10 pip
conda run --name amr-graph-summarization python -m pip install -r requirements.txt
```

The scripts are described in [scripts/README.md](scripts/README.md). They need the project's AMR data,
which is not in this repository.

</details>

## Data

The data is the canonical split of Liputan6 (Koto et al., 2020), without 181 training articles
that have an incomplete AMR parse or an invalid SMATCH matrix. All bundles share the same
10,972 dev and 10,972 test articles.

| Bundle | Training articles | Selection |
| --- | ---: | --- |
| `liputan6_full_193702` | 193,702 | all |
| `liputan6_absent20_130531` | 130,531 | at most 20% of sentences have an absent entity |
| `liputan6_noabsent_51290` | 51,290 | no sentence has an absent entity |

An entity is *absent* when the AMR graph names it but the sentence does not, which is usually a
parsing error. Each bundle has a checksum of its article list, and the notebooks stop if the list
has changed.

> [!NOTE]
> The data and checkpoints are not included in this repository.
> [datasets/README.md](datasets/README.md) describes the data format.

## Documentation

| Folder | Contents |
| --- | --- |
| [`notebooks/`](notebooks/README.md) | training and inference notebooks for Colab and Kaggle |
| [`experiments/`](experiments/README.md) | question, settings and full results of each experiment |
| [`datasets/`](datasets/README.md) | bundle format, naming and how the bundles were built |
| [`scripts/`](scripts/README.md) | data preparation and the entity check |
| [`docs/`](docs/summary_entity_check.md) | named entities in the generated summaries |

## References

- Mardiana (2026). [Graph Convolutional Networks for Indonesian Text Summarization](https://github.com/linamardiana19/gcn-summarization). GitHub repository.
- Koto et al. (2020). [Liputan6: A Large-scale Indonesian Dataset for Text Summarization](https://aclanthology.org/2020.aacl-main.60/). AACL-IJCNLP.
- Cai and Knight (2013). [Smatch: an Evaluation Metric for Semantic Feature Structures](https://aclanthology.org/P13-2131/). ACL.
- Pretrained models: [IndoT5-base](https://huggingface.co/Wikidepia/IndoT5-base) and the
  [Indonesian AMR parser](https://huggingface.co/abdiharyadi/mbart-en-id-smaller-indo-amr-parsing-translated-nafkhan).

## License

This repository is intended for non-commercial research purposes only. Commercial use is prohibited without prior written permission.

See the [LICENSE](LICENSE) file for details.
