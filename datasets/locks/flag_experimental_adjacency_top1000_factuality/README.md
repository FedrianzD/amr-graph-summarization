# FLAG experimental adjacency: top 1,000 factuality

This is a separate experimental cohort, explicitly requested by the user.
It does not replace `../liputan6_train_116663/`.

Training selection: top 1,000 IDs within the verified 116,663-document training
cohort, sorted by `prob_yes_factuality` descending and numeric document ID
ascending. Availability is checked after selection; no document is substituted.
The dev/test lists are copied unchanged from the authoritative lock.

`split_manifest.json` fixes IDs and order. `lock.json` records scores, input
fingerprints, selection provenance, and the graph construction policy. Preserve
both files together. The lock records held-out membership but the pilot builds
only training graphs.

Build using the maintained command from the repository root:

```powershell
conda run --name generate_amr python scripts/liputan6/flag/build_flag_adjacency.py
```

See [the command documentation](../../../scripts/liputan6/flag/build_flag_adjacency.md)
for output format, validation, and node/literal conventions.
