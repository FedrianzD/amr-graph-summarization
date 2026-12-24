# Named entities in generated summaries

**Question:** do the IndoT5 + GCN abstractive summaries name entities that are not in the
source article, and do the AMR SMATCH graph or removing training documents with
hallucinated AMR entities change that?

## Method

Script: [`scripts/data/summary_entity_check.py`](../scripts/data/summary_entity_check.py),
following the entity-level factual consistency metrics of Nan et al. (2021).

- **NER:** [`cahya/bert-base-indonesian-NER`](https://huggingface.co/cahya/bert-base-indonesian-NER)
  on the generated and reference summaries, word-level aggregation. Name-like types only:
  PER, ORG, GPE, LOC, FAC, EVT, NOR, WOA, LAW, PRD, LAN, REG (numbers, dates, money,
  quantities and times are ignored). Entities are deduplicated per summary.
- **Matching** against the article, after lowercasing and replacing punctuation by spaces,
  whole-word match. Each generated entity gets one label, in this order:
  - `exact`: the full entity appears in the article.
  - `abbreviation`: every entity word is in the article or is built from the starts of
    consecutive article words ("Sulsel" ← Sulawesi Selatan, "KSAL" ← Kepala Staf Angkatan
    Laut; "dan" may be skipped).
  - `partial`: some entity words appear, but not all.
  - `acronym`: the entity's initials are an article word ("AS" ← Amerika Serikat).
  - `absent`: none of the above.
- **Metrics** (micro-averaged over entities):
  - precision vs source: share of generated entities that are `exact`;
  - absent rate: share of generated entities that are `absent`;
  - precision vs reference: share of generated entities found in the reference summary;
  - recall vs reference: share of reference entities found in the generated summary.

Runs: `indot5_gcn_hybrid_tadaptive_3ep_s42` and `indot5_gcn_amr_smatch_3ep_s42` on
`liputan6_full_193702`, and `amr_smatch` trained on the filtered bundles
`liputan6_absent20_130531` and `liputan6_noabsent_51290` (training documents whose AMR
graphs name entities absent from the sentence removed; see
[datasets/README.md](../datasets/README.md)). All runs share the same 10,972 dev and
10,972 test documents.
Runtime: about 2 minutes of tagging per split on an RTX 3050 Laptop GPU.

## Results

| Run | Train docs | Split | Summaries with ≥1 absent entity | Exact | Abbreviation | Partial | Absent | Precision vs ref. | Recall vs ref. |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_tadaptive` | 193,702 | dev | 414 / 10,563 (3.92%) | 89.71 | 8.08 | 1.08 | 1.12 | 40.45 | 52.30 |
| `amr_smatch` | 193,702 | dev | 422 / 10,521 (4.01%) | 89.47 | 8.19 | 1.18 | 1.15 | 40.65 | 52.30 |
| `amr_smatch`, `absent20` | 130,531 | dev | 339 / 10,601 (3.20%) | 90.13 | 7.95 | 1.03 | 0.89 | 39.59 | 52.24 |
| `amr_smatch`, `noabsent` | 51,290 | dev | 270 / 10,693 (2.53%) | 90.28 | 8.15 | 0.90 | 0.67 | 38.86 | 52.80 |
| `hybrid_tadaptive` | 193,702 | test | 362 / 10,617 (3.41%) | 89.38 | 8.49 | 1.21 | 0.91 | 45.74 | 53.67 |
| `amr_smatch` | 193,702 | test | 369 / 10,637 (3.47%) | 88.92 | 8.89 | 1.26 | 0.93 | 45.40 | 53.48 |
| `amr_smatch`, `absent20` | 130,531 | test | 297 / 10,674 (2.78%) | 89.79 | 8.36 | 1.13 | 0.72 | 44.22 | 53.53 |
| `amr_smatch`, `noabsent` | 51,290 | test | 254 / 10,758 (2.36%) | 89.72 | 8.60 | 1.08 | 0.60 | 43.04 | 54.37 |

Entity columns are percentages of generated entities (dev 38,248–40,685, test
41,131–44,187). The denominator of the first column is the number of summaries with
at least one entity. `acronym` occurs at most once per run and split.

Paired against `amr_smatch` on the full data (same documents, McNemar exact test on
"summary has an absent entity"):

| Run | Split | Absent only in full-data run | Absent only in filtered run | p |
| --- | --- | ---: | ---: | ---: |
| `absent20` | dev | 240 | 157 | < 0.001 |
| `noabsent` | dev | 315 | 163 | < 0.001 |
| `absent20` | test | 202 | 130 | < 0.001 |
| `noabsent` | test | 277 | 162 | < 0.001 |

For comparison, `hybrid_tadaptive` vs `amr_smatch` on the same data: 134 vs 126 (dev,
p = 0.66) and 107 vs 100 (test, p = 0.68).

## Findings

- Both models rarely name an entity that is not in the article (about 1% of entities,
  3.4–4.0% of summaries).
- On the same training data the AMR graph makes no measurable difference: the runs
  differ by at most 0.5 points. This matches the collapsed fusion gate in both runs
  (`gate_mean` below 1e-5 after epoch 1), i.e. the decoder hardly uses either graph.
- Removing training documents with absent AMR entities does reduce absent entities in
  the summaries: summaries with an absent entity fall from 4.01% to 3.20% (`absent20`)
  and 2.53% (`noabsent`) on dev, 3.47% to 2.78% and 2.36% on test, and the absent rate
  roughly halves with `noabsent`. The drop grows with the strength of the filter and is
  significant on both splits.
- The cost: test ROUGE-1 falls by 0.7 points (40.71 → 40.05 and 39.97), dev ROUGE is
  unchanged, and precision against the reference falls by 1–2 points (the filtered models
  name more entities, 44,187 vs 41,337 on test, but fewer of them are in the reference).
- The cause is not settled. The filter changes the training documents as well as the
  AMR graphs the model sees, and `noabsent` keeps only a quarter of the data. A
  `hybrid_tadaptive` run on the filtered bundles (graph without AMR) would show whether
  the document selection alone gives the same drop.
- The remaining absent entities are the same kind as before (Kapolri, Menhan,
  Menko Polkam, NTB): mostly abbreviations the rule cannot rebuild.
- The summaries are far cleaner than the AMR graphs: in the AMR parses, 10–16% of
  `:name` entities do not occur in their sentence. Those parser errors (e.g. "Ron Paul",
  "Prancis") do not appear in the summaries.
- `absent` overstates real errors. The most frequent absent entities are abbreviations the
  rule cannot rebuild (Kapolri, Menhan, Menko Polkam, Menperindag, KSAD, NTB, NAD), provinces
  added from world knowledge (Jawa Barat for Bandung, Jatim for Surabaya), and NER noise
  ("Polisi" tagged as an organization). None of 8 hand-checked dev cases was factually wrong.
- Without the abbreviation rule the absent rate would be about 9%: Liputan6 summaries
  abbreviate names that the articles write out.

## Outputs (local, per run)

`experiments/indot5-gcn-abstractive/runs/<run>/analyses/entities/`:

- `{split}_summary.json`: counts, metrics, most frequent absent entities and types.
- `{split}_flagged.xlsx`: one row per generated entity that is not `exact`.
- `{split}_flagged_documents.{jsonl,csv}`: documents with an `absent` or `partial` entity
  (about 800 per run and split), with article, reference summary, the article's sentence
  AMR graphs, generated summary, the generated summary with entities marked as
  `[[entity|status]]`, and the entity list. The CSV is UTF-8 with BOM for Excel; for 6–9
  documents per file the AMR or article exceeds Excel's 32,767-character cell limit, so
  read those in the JSONL.
