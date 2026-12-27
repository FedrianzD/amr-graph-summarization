# Datasets

Liputan6 inputs for E061 and the IndoT5 abstractive model. The data files are
local only; this README is the tracked record.

## Naming convention

```
locks:    liputan6_train_<train documents>
bundles:  liputan6_<selection>_<train documents>
```

| Part | Meaning |
| --- | --- |
| `liputan6` | corpus |
| `<selection>` | how the training documents were chosen (lower case, no underscores) |
| `<train documents>` | number of training documents, no separators |

Dev and test are the same 10,972 + 10,972 documents in every bundle, so the name
only describes the training split. A bundle and its lock share the train count.
Never reuse a name for different contents: a new selection gets a new lock and a
new bundle.

| `<selection>` | Training documents |
| --- | --- |
| `full` | every train document with complete AMR graphs and a valid SMATCH matrix |
| `noabsent` | `full` minus every document with at least one sentence whose AMR names an entity that does not appear in the sentence |
| `absent20` | `full` minus documents where more than 20% of sentences have such an entity |

## Bundles

| Bundle | Lock | Train | Dev | Test | Used by |
| --- | --- | ---: | ---: | ---: | --- |
| `liputan6_full_193702` | `liputan6_train_193702` | 193,702 | 10,972 | 10,972 | E061, IndoT5 `hybrid_tadaptive_3ep_s42` |
| `liputan6_noabsent_51290` | `liputan6_train_51290` | 51,290 | 10,972 | 10,972 | IndoT5 (filtered training data) |
| `liputan6_absent20_130531` | `liputan6_train_130531` | 130,531 | 10,972 | 10,972 | IndoT5 (filtered training data) |

The bundles are not included in this repository. Each bundle folder contains everything a
notebook needs for training:

| File | Contents |
| --- | --- |
| `split_manifest.json` | ordered train, dev and test document IDs |
| `lock.json` | checksum of `split_manifest.json`; the notebooks refuse a manifest that does not match |
| `train_NN.pt`, `dev_NN.pt`, `test_NN.pt` | one record per document: `id`, `embeddings` (SBERT MPNet, sentences x 768), `adjacency` (SMATCH, sentences x sentences), `sentences`, `reference`, `gold` (greedy ROUGE-1 oracle, max 2 sentences), `oracle_signature` |
| `articles/{train,dev,test}.jsonl` | canonical articles (`clean_article`, `clean_summary`) in manifest order; read by IndoT5 |
| `checksums.json` | size and SHA-256 of every file |

Shards are not always in manifest order; the notebooks order documents by `split_manifest.json`.

## How the bundles were made

These steps are a record. Their input data is not included in this repository.

1. `datasets/bundles/liputan6_full_193702/` is the original E061 bundle (built from Lina's
   SBERT features, the SMATCH adjacency matrices and the canonical articles).
2. The two filtered training lists come from the AMR named-entity audit:

   ```powershell
   conda run --name amr-graph-summarization python scripts/data/filter_absent_entities.py --max-share 0 --out noabsent.json
   conda run --name amr-graph-summarization python scripts/data/filter_absent_entities.py --max-share 0.2 --out absent20.json
   conda run --name amr-graph-summarization python scripts/data/lock_training_dataset.py --create --lock-dir datasets/locks/liputan6_train_51290 --manifest noabsent.json
   ```

3. Each bundle is written from its lock to `datasets/drive_upload/<bundle>/`, which Git
   ignores. Records are copied, never recomputed; unchanged files are hard links, so the
   copies take no extra disk space:

   ```powershell
   conda run --name amr-graph-summarization python scripts/data/make_drive_bundle.py --lock-dir datasets/locks/liputan6_train_51290 --name liputan6_noabsent_51290
   ```

Verify a manifest against its lock before training:

```powershell
conda run --name amr-graph-summarization python scripts/data/lock_training_dataset.py --lock-dir datasets/locks/liputan6_train_193702 --manifest datasets/drive_upload/liputan6_full_193702/split_manifest.json
```

## Absent-entity filter

The audit (`scripts/data/ne_grounding_audit.py`) checks every `:name` in each
sentence's AMR graph against the sentence text. An entity is *absent* when none of
its name tokens (nor its initials) appear in the sentence, usually a parser
hallucination. On the 193,702 training documents, 414,681 of 2,450,990 sentences
(16.9%) have an absent entity, spread over 142,412 documents. Translations and
spelling variants (for example "Africa" for "Afrika") also count as absent.
