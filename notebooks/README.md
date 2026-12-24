# Notebooks

Training and inference notebooks for the two main experiments. They read one
bundle folder (see [datasets/README.md](../datasets/README.md)) and need nothing
else from this repository.

| Notebook | What it does | Runtime |
| --- | --- | --- |
| [`e061_train.ipynb`](e061_train.ipynb) | E061: trains the extractive sentence GCN (SBERT + SMATCH graph), keeps the best dev epoch | Colab GPU, High-RAM; ~20 min on an L4 |
| [`e061_inference.ipynb`](e061_inference.ipynb) | scores an E061 checkpoint on dev and test, writes per-article summaries | any GPU; ~10 min |
| [`indot5_train_kaggle.ipynb`](indot5_train_kaggle.ipynb) | IndoT5 + sentence GCN (Lina's pipeline), graph `hybrid_tadaptive` or `amr_smatch`; the original Kaggle notebook, changed only to read the bundles | Kaggle T4/P100; ~5 h per epoch on the full cohort |
| [`indot5_train.ipynb`](indot5_train.ipynb) | the same notebook for Colab: identical flow, data read from Google Drive | Colab GPU |
| [`indot5_inference.ipynb`](indot5_inference.ipynb) | inference only: scores a finished run's `checkpoint/best` on dev and test; same data, model and evaluation code as `indot5_train.ipynb` | Colab GPU; 1–2 h per split on a T4 |

## Colab

1. Put the bundles on Drive (the folder `datasets/drive_upload/` of this project).
2. In the first code cell set `DATA` to that Drive folder and `BUNDLE` to the bundle:
   `liputan6_full_193702`, `liputan6_noabsent_51290` or `liputan6_absent20_130531`.
3. Run all cells. E061 writes to `DATA/runs/...`; IndoT5 writes to `DATA/indot5-gcn-abstractive/runs/<bundle>/<run name>/`
   and continues an unfinished run when started again.

## Kaggle

Zip one bundle folder (for example `liputan6_noabsent_51290`), upload it as a dataset
and attach it to `indot5_train_kaggle.ipynb`. It is found automatically. The run is
written to `/kaggle/working/indot5-gcn-abstractive/runs/<bundle>/<run name>/`. It stops
between epochs before the 12-hour limit; attach that output and run again to continue.
Set `RUN_TRAINING = False` and `RUN_TEST = True` to score a finished run.

Every notebook first checks `split_manifest.json` against `lock.json`, so a run
always uses exactly the locked documents. ROUGE is macro-averaged F1 without stemming.
