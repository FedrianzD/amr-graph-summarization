# experiments/

One folder per numbered experiment. Everything an experiment produced lives under its folder.

**Active** (top level): `E061/` (E024 on the full 193,702-document cohort), `E024/` (full-cohort SMATCH experiment and its analyses) and `E022/`
(which built the full-cohort bundle now in [`datasets/bundles/liputan6_full_116663/`](../datasets/bundles/README.md)),
and the named experiment [`indot5-gcn-abstractive/`](indot5-gcn-abstractive/README.md) (abstractive IndoT5 + sentence GCN, Lina port).
**Archived**: every other experiment is under [`archive/`](archive/) with the same layout
(`experiments/archive/E0xx/`). Archived runs are historical comparisons only; scripts and
`tools/audits/experiment_paths.py` resolve old paths to `archive/` automatically.
Results and the full narrative are in [EXPERIMENTS.md](../EXPERIMENTS.md); [INDEX.csv](INDEX.csv)
lists every folder with its previous location. Cross-experiment studies are in [../studies/](../studies/).

```
E0xx/
  README.md        what the experiment tests, setup, dev result, contents
  runs/<variant>/  one training run (variant = seed or method, e.g. s42, smatch-s42, wlk-h2-s42)
  inputs/          prepared training bundle consumed by the loader (E016 only; shared bundles are in datasets/bundles/)
  analyses/<name>/ evaluations of a saved checkpoint (decoding pilots, test scoring, audits)
  history/<name>/  launch/controller records of the study queue that produced the run
```

## Run folder layout

| Folder | Holds |
| --- | --- |
| `checkpoint/` | model weights (`best.pt` = best dev ROUGE-1 epoch) |
| `config/` | training configuration, data manifests, locks, launch receipts |
| `inputs/` | input checks, label/graph statistics, cached oracle labels |
| `metrics/` | dev/test metrics, per-epoch history, training summary, timing |
| `predictions/` | per-document predictions / logits |
| `logs/` | training and launcher logs |
| `source/` | frozen copies of the exact code that ran (`launch/` = launch bundle) |

Code reads/writes these through `scripts/liputan6/run_layout.py` (`run_file(run_dir, name)`).
Frozen files (configs, receipts, checksums) still mention the paths that existed when they were
written; `tools/audits/experiment_paths.py` resolves those old paths to the current ones.
Experiments E011–E015 and E037–E055 were planned/prepared but have no saved outputs.
