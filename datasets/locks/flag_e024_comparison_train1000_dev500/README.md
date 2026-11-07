# E024 paired comparison lock: train1000/dev500

User-authorized experimental comparison cohort. The train list is exactly the
existing top-1,000 factuality pilot list. The dev list contains the first 500
entries, in order, from the authoritative 116,663-document cohort's dev list.
Selection is fixed before checking graph/feature availability. No missing
document is substituted. Test membership is retained but not evaluated.

The original full-cohort and pilot locks remain unchanged. This is a separate
cohort for a development pilot, not the default full-cohort training lock.

Keep `split_manifest.json` and `lock.json` together. The receipt records parent
manifest checksums, selection rules and per-document dev article/AMR hashes.
Both representations must use the exact same train/dev lists and sentence
oracle labels.

See [comparison commands](../../../scripts/liputan6/flag/flag_e024_comparison.md).
