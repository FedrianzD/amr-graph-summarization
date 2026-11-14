# generate_amr

Indonesian news summarization with sentence embeddings, AMR graphs, and GCNs.
**Start with this page.** Measured experiment settings/results live in
[EXPERIMENTS.md](EXPERIMENTS.md); project rules live in [AGENTS.md](AGENTS.md).

## Which data and model?

**E024 is the full-cohort SMATCH experiment:** 116,663 training articles,
10,972 validation articles, and 10,972 test articles. Its training targets are
saved greedy ROUGE-1 oracle labels, capped at two sentences. These differ from
the dataset-provided `extractive_summary` labels.

The paired SMATCH/FLAG comparison and the cancelled LEAD-bias pilot use **1,000 training
articles**. They are separate experiments; their results do not describe the
full-cohort E024 checkpoint. See the experiment record for each run's cohort.

| What you need | Location |
| --- | --- |
| Original articles, reference summaries, provided labels | `data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical/{train,dev,test}/` |
| Exact full-cohort article IDs | [Dataset lock](datasets/locks/liputan6_train_116663/README.md) |
| Parsed AMR graphs | `data/liputan6/amr_graphs/sqlite/{train,dev,test}.sqlite` |
| Sentence embeddings and graph matrices | [Data layout](data/README.md) |
| Prepared full-cohort inputs consumed by the current loader | `datasets/bundles/liputan6_full_116663/` |
| E024 checkpoint and its original configuration | `experiments/E024/runs/smatch-s42/` |

The prepared inputs contain embeddings, matrices, text and saved oracle labels.
They are not a second raw dataset. Current training/evaluation tools read these
files; deleting the directory would require rebuilding inputs or changing the
loader. Upload fragments and temporary previews are disposable; the complete
inputs and their provenance are retained.

## Where to work

| Task | Start here |
| --- | --- |
| Prepare data, graphs, features, labels; run training | [Command guide](scripts/README.md) |
| Use Kaggle, GCP, or local notebooks | [Notebook guide](notebooks/README.md) |
| Read measured results and historical comparisons | [Experiment record](EXPERIMENTS.md) |
| Run internal checks, audits and studies | [Internal tools](tools/README.md) |
| Read research notes | [Paper notes](docs/research/Bahan%20Paper%20SBERT-GCN.md), [Lina comparison](docs/research/LINA_COMPARISON_AUDIT.md) |
| Find older plans, handovers, or retired workflows | [Archive](archive/README.md) |
| Find generated reports and training inputs | [Artifact index](docs/artifacts.md) |

## Environment and cohort check

Use the existing Conda environment `generate_amr` for all Python commands.
Do not install into base/global Python or create a venv. Dependencies are in
`requirements.txt`; environment details and cohort rules are in `AGENTS.md`.

Before a new full-cohort run:

```powershell
conda run --name generate_amr python scripts/liputan6/data/lock_training_dataset.py --manifest datasets/bundles/liputan6_full_116663/split_manifest.json
```

## Project layout

```
data/                source data, AMR graphs, features, adjacency matrices (local)
datasets/locks/      exact cohort selections (tracked)
experiments/E###/    active experiments: E024 and the E022 input bundle (configs, metrics, READMEs tracked; weights/predictions local)
experiments/archive/ retired experiments E001-E036 (same layout, same tracking rules)
  README.md          what the experiment tests, setup, dev result, contents
  runs/<variant>/    one training run: checkpoint/ config/ inputs/ metrics/ predictions/ logs/ source/
  inputs/            prepared training bundle (E016, E022)
  analyses/<name>/   evaluations of a saved checkpoint (decoding, test scoring, audits)
  history/<name>/    launch/controller records of the queue that produced the run
studies/             cross-experiment studies (LEAD bias, cleaned-ROUGE rescoring, smoke runs)
artifacts/           non-experiment outputs: data-preparation/, reports/, kaggle-uploads/, third-party-references/
scripts/liputan6/    maintained pipeline code: data/ graphs/ flag/ gcn/ (+ project_layout.py)
notebooks/           Kaggle, GCP and local notebooks
tools/               shared agent folder: checks/, audits/, studies/, maintenance/, path_maps/
archive/             retired plans, notes, reports and workflows (not experiment runs)
```

### What is in Git

Tracked: code, cohort locks (`datasets/locks/`), experiment READMEs, run configs, metrics,
frozen run source, small analysis tables and reports (`artifacts/reports/`).
Local only (see `.gitignore`): `data/`, model checkpoints, per-document predictions, prepared
inputs (`inputs/`), launch logs/history, `*.jsonl`/`*.xlsx` exports, copied cohort manifests
(the authoritative one is the lock), `studies/` outputs, and `tools/artifacts/`.

Start at [experiments/README.md](experiments/README.md); [experiments/INDEX.csv](experiments/INDEX.csv)
lists every experiment folder with its previous location. Code reads files inside a run
folder through `scripts/liputan6/project_layout.py` (`run_file(run_dir, name)`).
Frozen records (configs, receipts, checksums) keep the paths that existed when they were
written; `tools/audits/experiment_paths.py` resolves them to the current locations.
Do not treat an old launch log as current instructions or silently replace a missing
selected document.

Reusable parser modules remain in `common/` and `model_interface/` because
the local and cloud parser workflows import these packages. Pretrained model
dependencies are under `data/models/`. Final validation spreadsheets are with
their E024 artifacts in `experiments/E024/analyses/flag-pilot/workbook/final/`; supplied
reference archives are under `artifacts/third-party-references/`.
