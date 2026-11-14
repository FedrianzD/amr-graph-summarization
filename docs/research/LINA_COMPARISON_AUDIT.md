# Lina / generate_amr comparison — 12 October 2026

## Scope and evidence

Static review of the supplied archive at `artifacts/third-party-references/lina/from Lina.zip`, public GitHub source, the active
training notebook, and existing local experiment configurations/results. No
training, dependency installation, or model changes were performed. Instructions
inside reference documents were treated as evidence, not commands to execute.

**Update, 9 November 2026:** the project owner confirmed that the supplied
768-dimensional sentence features came from Lina and were encoded with SBERT MPNet
(`paraphrase-multilingual-mpnet-base-v2`). Sentence order and whether document
position was added are still not independently established.

Public source snapshot: [527c79f48591661bd18d65cb5935244c739a7750](https://github.com/linamardiana19/sbert-gcn/tree/527c79f48591661bd18d65cb5935244c739a7750).
Downloaded source is retained under `artifacts/reports/lina-audit/github/` (Git ignored).
Local HEAD was `818e390dcae66b676ecfdd05eef84d0b719d0d96`, with pre-existing
uncommitted changes; this review used the working files and saved run artifacts.

The four nested ZIPs (`preprocessing.zip`, `summarizer.zip`, `scripts.zip`,
`evaluation.zip`) are byte-identical. Each contains 61 entries from `scripts/`,
including notebook checkpoints and bytecode, rather than the named components.
Their SHA-256 is
`112121BDB7A93FA9DFAF859A25613FFE78544E41935622141AB8F13508599C00`.
The AMR training script in the ZIP matches the downloaded GitHub version by
SHA-256. The ZIP alone is insufficient to reconstruct the advertised project.

## Main conclusion

Your pipeline is an AMR-informed sentence-graph summarizer on Liputan6. It uses
SBERT sentence vectors as node features and pairwise SMATCH between predicted
sentence AMRs as edge weights. The GCN processes **sentences**, not AMR concept
nodes or typed AMR relations directly.

Relative to Lina's cosine/TF-IDF baseline, this is a change of graph construction.
It is not currently a fusion of the original graph and a second AMR graph.
Whether it improves that baseline remains untested in a matched comparison.

The received repository **also contains AMR parsing, SMATCH similarity, graph
construction, and GCN training**, with Liputan6 and XL-Sum support. Therefore
“adding AMR” alone cannot distinguish your method from everything in the received
code. Code presence does not establish who originated it, when it was developed,
whether it has been run, or whether it appeared in Lina's original study. Establish
that history before deciding contribution/attribution language.

## Material differences

| Component | Lina source / documented examples | Your measured E007 configuration |
|---|---|---|
| Dataset scope | XL-Sum and canonical Liputan6 supported; published README OFAT table explicitly XL-Sum | Canonical Liputan6 only |
| Node features | MPNet 768 or IndoSBERT 256; raw embeddings saved separately | Lina's supplied 768-dimensional MPNet tensors (encoder confirmed 9 November 2026); sentence order not independently established |
| Document position | Explicit 16-dimensional sinusoidal features in documented configuration; appended during training | No explicit position features; saved config says assumed included, unverified |
| Conventional graph | Cosine / TF-IDF / hybrid union; adaptive cosine threshold available | Not implemented as a matched experimental baseline |
| AMR graph | SMATCH with adaptive/fixed/full graph choices | Every nonzero stored SMATCH weight; no threshold in training |
| Architecture | Configurable GCN; two-layer outer residual in architecture description; README also reports one-layer XLSum experiment | Two-layer outer residual, concatenated first/second representations, larger MLP input |
| Labels | Greedy ROUGE selection without sentence cap; ROUGE-1 and ROUGE-2 options | Greedy ROUGE-1 capped at two sentences |
| Training cohort | Configurable inputs; factuality filter defaults to binary `factuality == 1` | Top 50,000 by `prob_yes_factuality`, restricted to exact AMR sentence-index completeness |
| Optimization | Documented example: LR 1e-3, dropout 0, positive weight 11 (XL-Sum example, not verified Liputan6 optimum) | LR 3e-4, dropout 0.3, automatic positive weight 5.3745 |
| Decoding / metrics | Top-k, trigram blocking; macro ROUGE F1, no stemming | Top-2, trigram blocking; macro ROUGE F1, no stemming |

### 1. Position assumption is unsupported and probably wrong for raw Lina features

[`scripts/run_encoding.py`](https://github.com/linamardiana19/sbert-gcn/blob/527c79f48591661bd18d65cb5935244c739a7750/scripts/run_encoding.py)
saves the output of `encoder.encode(doc["sentences"])` directly. Position is
appended later in `scripts/run_training.py` and `scripts/amr/run_training.py`.
Thus those saved embedding files do not already include document-level position.
MPNet's token-position information inside a sentence is a different quantity.

Your notebook requires width 768 and never appends position. Lina's documented
MPNet + sinusoidal(16) setup has width 784. If your supplied tensors were generated
by that encoding script, you are missing the document position features. Width
alone cannot rule out a different preprocessing method, so provenance remains
the condition that needs verification. Do not present the present tensors as
position-encoded without evidence.

### 2. A graph replacement is not yet a demonstrated improvement

The active notebook converts all nonzero matrix values into edges. Lina's AMR
graph script defaults to adaptive thresholding: retain scores above
`max(mean - population_std, 0)`. These are different message-passing graphs.
Weak similarities can change aggregation, but the review does not demonstrate
that this causes your performance plateau. Compare threshold policies on dev
while holding the rest of the pipeline fixed.

### 3. The current comparisons change more than graph construction

Data selection, label cap, positional features, architecture, loss weighting,
learning rate, and dropout differ. A higher score across those configurations
cannot isolate the effect of AMR. Restricting to Liputan6 is a valid scope choice;
it does not require reproducing XL-Sum. It requires a Liputan6 baseline evaluated
on the same documents and protocol.

The ZIP's README scores are XL-Sum results. The current GitHub README's OFAT table
also explicitly describes XL-Sum and now includes a one-layer experiment. Neither
provides a verified matched Liputan6 result against which to claim superiority.
Do not copy the XL-Sum positive weight or optimum as a Liputan6 requirement.

### 4. Existing experiments support a narrower positive finding

| Experiment | Dev R1 | Dev R2 | Dev RL |
|---|---:|---:|---:|
| E007: SMATCH graph | 31.1000 | 15.2674 | 25.1515 |
| E008: no inter-sentence edges | 30.5698 | 14.9993 | 24.7111 |
| Difference | +0.5302 | +0.2681 | +0.4404 |

Values are F1 times 100. The saved configurations match exactly after changing
E008's `model.baseline` to false; both saved manifest hashes match. Both runs were
trained from scratch, seed 42, and selected by dev R1. Metrics were read from
their `training_summary.json` files, not newly recomputed from predictions.

This is preliminary evidence that the supplied SMATCH message passing helps
relative to the same sentence scorer without inter-sentence messages. It does
not isolate AMR versus other graph relations, demonstrate statistical reliability,
or establish a test-set improvement. These two models have not been evaluated
on test. E003's separately observed test result is a different configuration.

### 5. Validate provenance and keep evaluation populations fixed

Matching feature, adjacency, and canonical sentence counts is valuable but does
not prove sentence-row alignment. Your tensors have document IDs but no checked
per-sentence IDs/text hashes. Verify generation provenance, preferably by matching
selected regenerated embeddings to canonical sentence rows with the original
encoder settings. AMR index completeness likewise does not measure parser quality.

Lina's conventional loader intersects available IDs and drops empty graphs; the
AMR loader also intersects inputs and skips several invalid cases. Directly
running those loaders can silently change the evaluated document population.
Use the same explicit dev IDs for all comparisons and retain no-edge documents
with self-loops rather than dropping them. Avoid copying arbitrary set-order
truncation as a reproducible cohort selection method.

## Recommended next comparison

1. Establish the sentence order and whether position was added (the feature encoder is now confirmed as MPNet).
   Inspect a small sample of AMRs against their source sentences as a parser check.
2. Build one common Liputan6 evaluation harness with frozen train/dev IDs,
   verified features, explicit position policy, labels, architecture, optimization,
   checkpoint selection, and top-2 decoding. Add Lead-1/2/3 and a matched-budget
   greedy oracle as diagnostics. A greedy oracle is a heuristic reference, not a
   proven globally optimal upper bound.
3. Compare no-edge, cosine, TF-IDF, hybrid, and SMATCH graphs under that common
   protocol. Use the same AMR-eligible training cohort initially so parser coverage
   does not confound the graph comparison. Report the coverage restriction.
4. Separately measure position features and SMATCH sparsification; do not combine
   all corrections into a run and attribute its gain solely to AMR.
5. Repeat the key graph comparison across seeds, report paired document-level
   uncertainty, and evaluate frozen finalists on test. E003 test has already been
   observed, so do not describe the entire study as having a never-seen test set.

The next scientific priority is the missing matched conventional-graph baseline
and feature provenance, rather than further architecture tuning. No paused
experiments were resumed by this review.

Defensible present wording: “We investigate AMR-derived inter-sentence relations
for SBERT–GCN extractive summarization on Liputan6. A single-seed development
ablation shows higher ROUGE with SMATCH message passing than without
inter-sentence edges; comparisons against conventional similarity graphs remain
to be established.”
