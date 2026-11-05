# E024 threshold AMR-to-text pilot

Implemented in `codex/audits/e024_amr2text_pilot.py`.
No GCN training or changes to the threshold, source artifacts, or cohort.
Selections are reproduced from saved logits and checked against threshold-0.5
policy selections. The first N documents follow the authoritative dev order.

## Results

- Prepared the first 10 dev documents with original sentence AMRs, selected
  text, references, variable-renamed merged PENMAN and input checksums.
- Five unit checks pass: threshold/fallback/order/trigram blocking, variable
  collisions/reentrancies/literals, single-graph behavior, invalid graph count,
  and missing/mismatched AMR rejection.
- Token audit: 454, 449, 419, 489, 376, 428, 466, 492, 643, 379 tokens.
  Document `10005` exceeds the pilot's 512-token limit. The ten-document run
  stopped, with no graph truncation or document substitution.
- A separate first-document smoke test completed on CUDA using model commit
  `720b18326f15b74dfa735bb8758e557c646d82b3`.
- Source: two weeks, conglomerates, and legal action after the deadline.
  Output: one week, banks, and incomplete expression of the legal consequence.
  This demonstrates execution, not faithful summarization. The original stored
  AMR already lacks an explicit numeral for two weeks; errors cannot all be
  attributed to graph merging or generation alone.

## Artifacts

- `artifacts/E024/amr2text-dev10-token-audit/`: ten-document graph/token audit.
- `artifacts/E024/amr2text-dev1-smoke/`: initial successful generation.
- `artifacts/E024/amr2text-dev1-verified/`: final-script pinned-revision rerun.

Each directory contains predictions.json and provenance.json. Earlier failed
attempts are retained separately. sentencepiece 0.2.2 and protobuf 7.36.2 were
installed only in generate_amr with approval; no environment file was created.

## Reproduce

```powershell
conda run --name generate_amr python codex/checks/check_e024_amr2text.py
conda run --name generate_amr python codex/audits/e024_amr2text_pilot.py --generate --limit 1 --revision 720b18326f15b74dfa735bb8758e557c646d82b3 --output artifacts/E024/amr2text-dev1-repeat
```

Outputs must be new directories. Add `--allow-download` only if model files are
not cached. The 512-token limit follows the model-card usage example; it is a
pilot policy, not a demonstrated architectural maximum. A longer-input run
would be a separate experiment requiring validation. No aggregate quality
conclusion can be drawn from this one-document smoke test.
