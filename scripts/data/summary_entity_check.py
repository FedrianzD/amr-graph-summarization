"""Entity-level factual consistency of generated summaries (Nan et al., 2021).

Named entities are tagged in the generated and reference summaries with an
Indonesian BERT NER model. Each generated entity is then looked up in the
source article with the same rules as ``ne_grounding_audit.py`` (lowercase,
punctuation removed, whole-token match): exact / partial / acronym / absent,
plus "abbreviation" when every entity word is in the article or abbreviates
consecutive article words ("Sulsel" <- "Sulawesi Selatan").

Metrics per run and split (entities deduplicated per summary, micro-averaged):
  prec_source  share of generated entities found exactly in the article
  absent_rate  share of generated entities with no token in the article
  prec_target  share of generated entities found in the reference summary
  recall_target share of reference entities found in the generated summary

Outputs go to ``<run>/analyses/entities/``: ``{split}_summary.json`` and
``{split}_flagged.xlsx`` (generated entities not found exactly in the article).

Usage:
  conda run --name amr-graph-summarization python scripts/data/summary_entity_check.py \
      --runs experiments/indot5-gcn-abstractive/runs/indot5_gcn_amr_smatch_3ep_s42 \
      --articles datasets/drive_upload/liputan6_full_193702/articles
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from ne_grounding_audit import classify, norm

MODEL = "cahya/bert-base-indonesian-NER"
# Name-like types; numbers, dates, money, quantities and times are ignored.
NAMED_TYPES = {"PER", "ORG", "GPE", "LOC", "FAC", "EVT", "NOR", "WOA", "LAW", "PRD", "LAN", "REG"}


def is_abbreviation(token: str, article_tokens: list[str]) -> bool:
    """True if ``token`` is built from prefixes of 2+ consecutive article tokens,
    e.g. "sulsel" <- "sulawesi selatan", "ksal" <- "kepala staf angkatan laut".
    "dan" between the words may be skipped ("polkam" <- "politik dan keamanan")."""
    n = len(article_tokens)

    def match(pos: int, i: int, pieces: int) -> bool:
        if pos == len(token):
            return pieces >= 2
        while i < n and article_tokens[i] == "dan" and pieces:
            i += 1
        if i >= n:
            return False
        word = article_tokens[i]
        for length in range(min(len(word), len(token) - pos), 0, -1):
            if token[pos:pos + length] == word[:length] and match(pos + length, i + 1, pieces + 1):
                return True
        return False

    return len(token) >= 2 and any(match(0, i, 0) for i in range(n) if article_tokens[i][0] == token[0])


def source_status(entity: str, article_norm: str, article_tokens: list[str], token_set: set[str]) -> str:
    """exact / partial / acronym / absent as in ne_grounding_audit, plus "abbreviation":
    every entity word is in the article or abbreviates consecutive article words."""
    st = classify(entity, article_norm)
    if st in ("partial", "absent") and all(
            t in token_set or is_abbreviation(t, article_tokens) for t in norm(entity).split()):
        return "abbreviation"
    return st


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def tag(texts: list[str], batch_size: int) -> dict[str, list[tuple[str, str]]]:
    """Return {text: [(entity, type), ...]} with unique normalized entities."""
    import torch
    from transformers import pipeline

    # "first" labels whole words, so no sub-word fragments such as "Kej" from "Kejagung".
    ner = pipeline("ner", model=MODEL, aggregation_strategy="first",
                   device=0 if torch.cuda.is_available() else -1)
    ner.tokenizer.model_max_length = 512
    unique = list(dict.fromkeys(texts))
    out = {}
    start = time.monotonic()
    for text, ents in zip(unique, ner(unique, batch_size=batch_size)):
        seen, keep = set(), []
        for e in ents:
            s, t = e["start"], e["end"]
            while s > 0 and not text[s - 1].isspace():  # widen to whole words
                s -= 1
            while t < len(text) and not text[t].isspace():
                t += 1
            surface = text[s:t].strip().strip(".,;:()\"'")
            key = norm(surface).strip()
            if e["entity_group"] in NAMED_TYPES and key and key not in seen:
                seen.add(key)
                keep.append((surface, e["entity_group"]))
        out[text] = keep
    print(f"tagged {len(unique):,} texts in {time.monotonic() - start:.0f}s", flush=True)
    return out


def write_xlsx(path: Path, rows: list[tuple]) -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "flagged"
    ws.append(["id", "status", "entity_type", "entity", "in_reference", "generated", "reference"])
    for row in rows:
        ws.append(row)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for col, width in zip("ABCDEFG", (8, 9, 12, 28, 12, 90, 90)):
        ws.column_dimensions[col].width = width
    wb.save(path)


def evaluate(preds: list[dict], articles: dict[str, str], ents: dict, top: int):
    status = Counter()
    absent_types, absent_names = Counter(), Counter()
    n_gen = n_ref = gen_in_ref = ref_in_gen = 0
    with_ents = with_absent = 0
    flagged = []
    for p in preds:
        art = norm(articles[p["id"]])
        art_tokens = art.split()
        token_set = set(art_tokens)
        gen_norm, ref_norm = norm(p["generated"]), norm(p["reference"])
        gen_ents, ref_ents = ents[p["generated"]], ents[p["reference"]]
        n_gen += len(gen_ents)
        n_ref += len(ref_ents)
        ref_in_gen += sum(norm(e) in gen_norm for e, _ in ref_ents)
        statuses = []
        for e, t in gen_ents:
            st = source_status(e, art, art_tokens, token_set)
            in_ref = norm(e) in ref_norm
            gen_in_ref += in_ref
            status[st] += 1
            statuses.append(st)
            if st == "absent":
                absent_types[t] += 1
                absent_names[e] += 1
            if st != "exact":
                flagged.append((p["id"], st, t, e, in_ref, p["generated"], p["reference"]))
        with_ents += bool(gen_ents)
        with_absent += "absent" in statuses

    def pct(a, b):
        return round(100 * a / b, 2) if b else None

    summary = {
        "summaries": len(preds),
        "summaries_with_entities": with_ents,
        "summaries_with_absent_entity": with_absent,
        "summaries_with_absent_entity_pct": pct(with_absent, with_ents),
        "generated_entities": n_gen,
        "reference_entities": n_ref,
        "source_status": dict(status),
        "prec_source": pct(status["exact"], n_gen),
        "absent_rate": pct(status["absent"], n_gen),
        "prec_target": pct(gen_in_ref, n_gen),
        "recall_target": pct(ref_in_gen, n_ref),
        "top_absent_entities": absent_names.most_common(top),
        "absent_by_type": absent_types.most_common(),
    }
    return summary, flagged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="run folders with predictions/{split}.jsonl")
    ap.add_argument("--articles", required=True, help="bundle articles/ folder with {split}.jsonl")
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--limit", type=int, help="first N documents per split (for a quick test)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args()

    for split in args.splits:
        articles = {str(a["id"]): " ".join(" ".join(s) for s in a["clean_article"])
                    for a in load_jsonl(Path(args.articles) / f"{split}.jsonl")}
        runs = {Path(r): load_jsonl(Path(r) / "predictions" / f"{split}.jsonl")[: args.limit] for r in args.runs}
        missing = {p["id"] for preds in runs.values() for p in preds} - articles.keys()
        if missing:
            raise SystemExit(f"{split}: {len(missing)} prediction IDs have no article, e.g. {sorted(missing)[:5]}")
        texts = [t for preds in runs.values() for p in preds for t in (p["generated"], p["reference"])]
        ents = tag(texts, args.batch_size)
        for run, preds in runs.items():
            summary, flagged = evaluate(preds, articles, ents, args.top)
            summary = {"run": run.name, "split": split, "model": MODEL, "limit": args.limit, **summary}
            out = run / "analyses" / "entities"
            out.mkdir(parents=True, exist_ok=True)
            suffix = f"_limit{args.limit}" if args.limit else ""
            (out / f"{split}{suffix}_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
            write_xlsx(out / f"{split}{suffix}_flagged.xlsx", flagged)
            keys = ("summaries_with_absent_entity_pct", "prec_source", "absent_rate", "prec_target", "recall_target")
            print(run.name, split, {k: summary[k] for k in keys}, flush=True)


if __name__ == "__main__":
    main()
