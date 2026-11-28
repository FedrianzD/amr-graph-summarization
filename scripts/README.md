# Scripts

Data preparation for the bundles used by the notebooks. Run from the repository
root with `conda run --name generate_amr python scripts/data/<script>.py --help`.

| Script | Purpose |
| --- | --- |
| [`data/lock_training_dataset.py`](data/lock_training_dataset.py) | create a cohort lock (`--create`) or verify a manifest against one (`--lock-dir`, `--manifest`) |
| [`data/ne_grounding_audit.py`](data/ne_grounding_audit.py) | flag AMR named entities that do not appear in their sentence; writes an Excel sheet, the flagged AMR graphs and a summary |
| [`data/filter_absent_entities.py`](data/filter_absent_entities.py) | make a train split without documents that have absent entities (`--max-share 0` or `0.2`) |
| [`data/make_drive_bundle.py`](data/make_drive_bundle.py) | write a self-contained bundle (train, dev, test, articles, checksums) for one lock |

Order: audit (optional, for inspection) → filter → lock → bundle. The commands are in
[datasets/README.md](../datasets/README.md).
