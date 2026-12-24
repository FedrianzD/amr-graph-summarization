# Liputan6 data for E061 and IndoT5

Upload this whole folder to the shared Google Drive (for example as `liputan6/`).
The notebooks in the repository's `notebooks/` folder read it through one setting,
`DATA`, e.g. `/content/drive/Shareddrives/<drive name>/liputan6`.

| Folder | Train | Dev | Test | Contents |
| --- | ---: | ---: | ---: | --- |
| `liputan6_full_193702/` | 193,702 | 10,972 | 10,972 | full cohort (E061 and the recorded IndoT5 run) |
| `liputan6_noabsent_51290/` | 51,290 | 10,972 | 10,972 | train without any document whose AMR names an entity absent from its sentence |
| `liputan6_absent20_130531/` | 130,531 | 10,972 | 10,972 | train without documents where more than 20% of sentences have such an entity |
| `checkpoints/e061_s42/` | | | | E061 seed-42 checkpoint (`best.pt`) for `e061_inference.ipynb` |

Each bundle holds `split_manifest.json`, `lock.json`, the `.pt` shards (SBERT embeddings,
SMATCH adjacency, sentences, reference, oracle labels), `articles/*.jsonl` and
`checksums.json` (SHA-256 of every file). Dev and test are identical in all three.

The IndoT5 run `indot5_gcn_hybrid_tadaptive_3ep_s42` is not included. To score it with
`indot5_inference.ipynb`, copy its Kaggle output folder `indot5-gcn-abstractive/` here and
move `runs/indot5_gcn_hybrid_tadaptive_3ep_s42` to `runs/liputan6_full_193702/indot5_gcn_hybrid_tadaptive_3ep_s42`.
