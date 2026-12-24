# generate_amr

Indonesian news summarization on Liputan6 with sentence graphs built from SBERT
embeddings and AMR (Abstract Meaning Representation) graphs.

Two main experiments:

| Experiment | Task | Notebooks | Run | Test R1 / R2 / RL |
| --- | --- | --- | --- | --- |
| [E061](experiments/E061/README.md) | extractive: sentence GCN over a SMATCH (AMR similarity) graph | `e061_train`, `e061_inference` | seed 42 | 37.71 / 20.71 / 30.57 |
| | | | mean of 7 seeds | 37.75 / 20.77 / 30.61 |
| [IndoT5 + GCN](experiments/indot5-gcn-abstractive/README.md) | abstractive: IndoT5 with a sentence GCN fused into the encoder | `indot5_train`, `indot5_inference` | `hybrid_tadaptive` graph, seed 42 | 40.69 / 22.79 / 34.13 |
| | | | `amr_smatch` graph, seed 42 | 40.71 / 22.83 / 34.14 |

Scores are macro ROUGE F1 × 100 on the 10,972 test articles; all runs trained on the full
193,702 articles. The two IndoT5 graphs differ by too little to rank them from one seed each.

## Layout

```
notebooks/     Colab notebooks: training and inference for each experiment
scripts/data/  cohort locks, AMR entity audit and filter, bundle builder, summary entity check
datasets/      README: bundle naming convention and contents (data files are local / on Drive)
experiments/   one README per experiment: question, setup, results
docs/          named entities in the generated summaries: method and results
```

## Running

1. Get the data folder from the shared Google Drive (see [datasets/README.md](datasets/README.md)).
2. Open a notebook from [notebooks/](notebooks/README.md) in Colab, set `DATA` to the Drive folder, run all cells.

Local commands use the Conda environment `generate_amr`:

```powershell
conda run --name generate_amr python -m pip install -r requirements.txt
```

## Data

Liputan6 (canonical split), 193,702 train / 10,972 dev / 10,972 test articles after
removing documents with incomplete AMR parses. AMR graphs were parsed with
`abdiharyadi/mbart-en-id-smaller-indo-amr-parsing-translated-nafkhan`; sentence
embeddings are SBERT MPNet (768-d); sentence graphs use SMATCH between the
sentences' AMR graphs.
