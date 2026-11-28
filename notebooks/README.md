# Notebooks

Colab notebooks for the two main experiments. Each experiment has a training and
an inference notebook. They read the data from Google Drive (see
[datasets/README.md](../datasets/README.md)) and need nothing else from this repository.

| Notebook | What it does | Runtime |
| --- | --- | --- |
| [`e061_train.ipynb`](e061_train.ipynb) | E061: trains the extractive sentence GCN (SBERT + SMATCH graph), keeps the best dev epoch | Colab GPU, High-RAM; ~20 min on an L4 |
| [`e061_inference.ipynb`](e061_inference.ipynb) | scores an E061 checkpoint on dev and test, writes per-article summaries | any GPU; ~10 min |
| [`indot5_train.ipynb`](indot5_train.ipynb) | IndoT5 + sentence GCN abstractive model (Lina's pipeline); resumes after a disconnect | A100/L4 recommended; T4 ~5 h per epoch |
| [`indot5_train_kaggle.ipynb`](indot5_train_kaggle.ipynb) | the same training on Kaggle: finds the attached bundle, stops before the 12-hour limit, continues from an attached earlier output | Kaggle T4/P100 |
| [`indot5_inference.ipynb`](indot5_inference.ipynb) | generates summaries with an IndoT5 checkpoint and scores dev and test | GPU; 1–2 h per split on a T4 |

## Before running

1. Put the bundles on Drive (the folder `datasets/drive_upload/` of this project).
2. In the first code cell set `DATA` to that Drive folder, and `BUNDLE` to the bundle to use:
   `liputan6_full_193702`, `liputan6_noabsent_51290` or `liputan6_absent20_130531`.
3. Run all cells. Outputs go to `DATA/runs/...`.

On Kaggle, use `indot5_train_kaggle.ipynb` instead: zip one bundle folder (for example
`liputan6_noabsent_51290`), upload it as a dataset and attach it. No path settings are
needed; the run is written to `/kaggle/working/runs/<bundle>/<run name>/`.

Every notebook first checks `split_manifest.json` against `lock.json`, so a run
always uses exactly the locked documents. ROUGE is macro-averaged F1 without
stemming in all four notebooks.
