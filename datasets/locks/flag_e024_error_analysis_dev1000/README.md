# E024 validation error analysis: 1,000 documents

This separate evaluation lock preserves the existing factuality-top-1,000
training IDs and takes the first 1,000 development IDs, in order, from
`liputan6_train_116663/split_manifest.json`. It does not change the full cohort.

The first 500 development IDs are exactly those used to select the saved best
checkpoints in `e024-flag-comparison-train1000-dev500-s42`. The next 500 are
additional evaluation documents. There is no retraining or checkpoint
reselection. Test membership is retained in the manifest but is not evaluated.

`lock.json` fingerprints the canonical article and stored sentence AMRs for
each selected development document. Preparation stops on missing or changed
inputs. The first 500 no-wiki AMR graphs and BERT feature matrices are reused
byte-for-byte from the earlier paired comparison. Additional documents use the
same preprocessing, BERT model, graph construction and feature policy.

Maintained prediction command:

```powershell
conda run --name generate_amr python experiments/E024/analyses/flag-pilot/dev1000-predictions/source/export_flag_validation_predictions.py
```

The export preserves existing results instead of overwriting them. Prediction
JSON records checkpoint hashes, cohort hash, package version, decoding settings
and scores. The spreadsheet displays per-document ROUGE F1 multiplied by 100,
uses one-based sentence numbers, and labels checkpoint-selection versus
additional validation documents separately.
