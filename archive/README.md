# Archive

Historical material is kept here so it is not confused with current instructions.
Use the [project README](../README.md), [command guide](../scripts/README.md), and
[experiment record](../EXPERIMENTS.md) for the current map and measured results.

| Folder | Contents |
| --- | --- |
| `plans/` | Original E008–E015, E030–E040, and E037–E055 experiment protocols; preserved for reproduction |
| `notes/` | August handover, PENMAN warning analysis, and the superseded command reference with dated launch/recovery notes |
| `finetune/` | [Retired AMRBART training/evaluation stack](finetune/README.md) |
| `notebooks/` | Older Liputan6 parsers, exploratory notebooks, and XLSum workflows |
| `scripts/` | Retired dense GCN trainer |

Archived commands and external paths are historical. Do not execute old one-shot
launch/recovery instructions as a new run. Recheck configuration and data first.
The custom parser modules under `common/` and `model_interface/` remain active.

Original model checkpoints, training manifests, and frozen source snapshots stay
with their existing `runs/` or `artifacts/` paths because current reproduction
tools refer to those locations. They were not relocated into this archive.
