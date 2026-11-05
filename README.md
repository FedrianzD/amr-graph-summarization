# generate_amr

Indonesian news summarization with sentence embeddings, AMR graphs, and GCNs.
**Start with this page.** Measured experiment settings/results live in
[EXPERIMENTS.md](EXPERIMENTS.md); project rules live in [AGENTS.md](AGENTS.md).

## Which data and model?

**E024 is the full-cohort SMATCH experiment:** 116,663 training articles,
10,972 validation articles, and 10,972 test articles. Its training targets are
saved greedy ROUGE-1 oracle labels, capped at two sentences. These differ from
the dataset-provided `extractive_summary` labels.

The paired SMATCH/FLAG comparison and the LEAD-bias pilot use **1,000 training
articles**. They are separate experiments; their results do not describe the
full-cohort E024 checkpoint. See the experiment record for each run's cohort.

| What you need | Location |
| --- | --- |
| Original articles, reference summaries, provided labels | `data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical/{train,dev,test}/` |
| Exact full-cohort article IDs | [Dataset lock](datasets/locks/liputan6_train_116663/README.md) |
| Parsed AMR graphs | `data/liputan6/amr_graphs/sqlite/{train,dev,test}.sqlite` |
| Sentence embeddings and graph matrices | [Data layout](data/README.md) |
| Prepared full-cohort inputs consumed by the current loader | `artifacts/E022/inputs/` |
| E024 checkpoint and its original configuration | `runs/E024/smatch-s42/` |

The prepared inputs contain embeddings, matrices, text and saved oracle labels.
They are not a second raw dataset. Current training/evaluation tools read these
files; deleting the directory would require rebuilding inputs or changing the
loader. Upload fragments and temporary previews are disposable; the complete
inputs and their provenance are retained.

## Where to work

| Task | Start here |
| --- | --- |
| Prepare data, graphs, features, labels; run training | [Command guide](scripts/README.md) |
| Use Kaggle, GCP, Colab, or local notebooks | [Notebook guide](notebooks/README.md) |
| Read measured results and historical comparisons | [Experiment record](EXPERIMENTS.md) |
| Run internal checks or fixed-experiment audits | [Codex tools](codex/README.md) |
| Read research notes | [Paper notes](docs/research/Bahan%20Paper%20SBERT-GCN.md), [Lina comparison](docs/research/LINA_COMPARISON_AUDIT.md) |
| Find older plans, handovers, or retired workflows | [Archive](archive/README.md) |
| Find generated reports and training inputs | [Artifact index](docs/artifacts.md) |

## Environment and cohort check

Use the existing Conda environment `generate_amr` for all Python commands.
Do not install into base/global Python or create a venv. Dependencies are in
`requirements.txt`; environment details and cohort rules are in `AGENTS.md`.

Before a new full-cohort run:

```powershell
conda run --name generate_amr python scripts/liputan6/lock_training_dataset.py --manifest artifacts/E022/inputs/split_manifest.json
```

Keep source data in `data/`, exact selections in `datasets/locks/`, model outputs
in `runs/`, generated inputs/reports in `artifacts/`, maintained code in
`scripts/`, and one-off internal tooling in `codex/`. Frozen run/source snapshots
stay with the original experiment. Do not treat an old launch log as current
instructions or silently replace a missing selected document.

Model checkpoints are in `runs/E###/<variant-or-seed>/`; inputs and reports are
in `artifacts/E###/`. The two `INDEX.csv` files list current locations.
Compatibility shortcuts have been removed. Frozen records retain their original
paths for provenance; maintained commands use the current locations.

Reusable parser modules remain in `common/` and `model_interface/` because
the local and cloud parser workflows import these packages. Pretrained model
dependencies are under `data/models/`. Final validation spreadsheets are with
their E024 artifacts in `artifacts/E024/flag-pilot/workbook/final/`; supplied
reference archives are under `artifacts/imports/`.
