# REMATCH without VerbAtlas adjacency

This is the explicitly requested **no-VerbAtlas variant**, not the full
published REMATCH configuration. Original AMR concept labels are passed to
the authors' motif extractor with an empty PropBank-to-VerbAtlas mapping.
The mapping JSON is not loaded by preparation or training. No embedding
model or package installation is needed beyond the existing environment.

References: [paper, Section 3](https://aclanthology.org/2024.findings-naacl.64/)
and [official implementation](https://github.com/Zoher15/Rematch-RARE).
Pinned revision: `843a09b49e97c3cdd29fac0d66dd02d691cee4e2`.
Only the pinned `methods/rematch/amr.py` and `rematch.py` are required at
`artifacts/third-party-references/rematch-843a09b/`; their exact hashes are enforced by
`rematch_metric.py`. The repository's resource mapping is deliberately unused.

```powershell
conda run --name generate_amr python tools/checks/check_rematch_adjacency.py
conda run --name generate_amr --no-capture-output python scripts/liputan6/graphs/build_rematch_adjacency.py
conda run --name generate_amr python tools/checks/verify_wlk_bundle.py --bundle data/liputan6/adjacency_matrices_rematch_no_verbatlas
```

Default output: `data/liputan6/adjacency_matrices_rematch_no_verbatlas/`.
This reuses the maintained locked-cohort matrix pipeline, preserving exactly
116,663 ordered train IDs and 10,972 dev/test IDs each. It publishes the
directory only after every requested document and serialized matrix passes
verification. Changed/missing source articles or AMRs stop the build;
training source fingerprints must match the authoritative cohort lock.
Existing outputs cannot be overwritten. `--workers`, `--splits`,
`--source-root`, `--database-root`, `--rematch-source`, and `--output` are
supported. Source and upstream snapshots, hashes, input receipts, settings,
package versions, lock and manifest are saved with the matrices.

Each sentence is parsed and its motif set extracted once. Pairwise weights
are `|motifs_i intersect motifs_j| / |motifs_i union motifs_j|`. Repeated
motifs collapse to set membership. The official lowercase, literal handling,
inverse-role and mod/domain handling are preserved. Attribute/instance/
relation motifs and their Cartesian combinations use the pinned code.
The upstream filter discarding attribute values exactly equal to `top` is
retained, including its synthetic root attribute behavior. Wiki, polarity,
names and other source attributes are otherwise retained. The matrices are
symmetric dense float32 in [0,1], with zero diagonals for GCN use, keyed by
document ID in split NPZ archives. This method makes no claim to improve
summarization; that is what the controlled E024 comparison tests.

For a fresh E024 run, choose a new output path:

```powershell
conda run --name generate_amr --no-capture-output python scripts/liputan6/gcn/train_gcn.py --bundle datasets/bundles/liputan6_full_116663 --output runs/NEW_E024_REMATCH_NO_VERBATLAS_RUN --experiment E024 --platform local --reference-run experiments/E022/runs/s42 --adjacency-bundle data/liputan6/adjacency_matrices_rematch_no_verbatlas --adjacency-metric rematch-no-verbatlas --adjacency-reference-run experiments/E024/runs/smatch-s42
```

The loader checks the declared no-VerbAtlas policy, archive and upstream
hashes, exact cohort/order, each canonical article and AMR fingerprint, and
feature sentence text/order. Only adjacency is replaced: features, labels,
model, positions, seed 42, ten epochs, constant LR 1e-4, batch size 16,
decoding, and dev-based checkpoint selection remain E024's. Training starts
from scratch. Test evaluation is disabled. The run records
`rematch_consumption.json` and preserves the original E024 comparison config.
