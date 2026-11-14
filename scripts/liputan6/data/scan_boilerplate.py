"""Count sentences (and sentence parts) in Liputan6 articles that are not article text.

Reads the canonical article JSON (`clean_article`, the exact sentences used for features, AMR and
the GCN) and applies the regex patterns defined in PATTERNS below. Nothing is labelled by hand here:
every count is a regex match, so each pattern also gets a random review sample to check by reading.

Output folder (default artifacts/data-preparation/boilerplate-scan/):
  report.json           patterns used (name, regex, flags, description), counts per split, data fingerprint
  counts.csv            the same counts as a table. `sentences` = matching sentences, `documents` = distinct
                        documents with at least one match (one document can hold several matches);
                        split_sentences / split_documents are the split totals; examples = the most common
                        matched text of the 3 largest matches.json groups, separated by " | "
  matches.json          per pattern and split: matched texts grouped by similar form (largest groups first,
                        the rest folded into "(other)"), with sentence and document counts, the most common
                        exact variants and one example sentence
  samples/<pattern>.jsonl   random matches per pattern and split, for manual review
  discovery.json        most frequent sentence openings and verbatim-repeated short sentences (<= 12
                        tokens), to spot
                        boilerplate that no pattern covers yet

Usage:
  conda run --name generate_amr python scripts/liputan6/data/scan_boilerplate.py
  conda run --name generate_amr python scripts/liputan6/data/scan_boilerplate.py --splits dev --samples 50
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CANONICAL = ROOT / "data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical"
OUTPUT = ROOT / "artifacts/data-preparation/boilerplate-scan"

# Every rule used for counting. Sentences are matched as their tokens joined by single spaces, so
# punctuation is space-separated ("Liputan6 . com , Jakarta :"). Descriptions say only what each regex
# matches; whether a match is really non-article text is decided by reading samples/<name>.jsonl.
PATTERNS = [
    {"name": "baca_juga", "flags": "IGNORECASE",
     "regex": r"^\s*baca\s+juga\b",
     "description": "Sentence starting with 'Baca juga'."},
    {"name": "lihat_juga", "flags": "IGNORECASE",
     "regex": r"^\s*lihat\s+(juga|pula)\b",
     "description": "Sentence starting with 'Lihat juga' or 'Lihat pula'."},
    {"name": "simak_saksikan", "flags": "IGNORECASE",
     "regex": r"^\s*(simak|saksikan)\b",
     "description": "Sentence starting with 'Simak' or 'Saksikan'."},
    {"name": "klik", "flags": "IGNORECASE",
     "regex": r"\bklik\b",
     "description": "Sentence containing the word 'klik'."},
    {"name": "credit_only", "flags": "",
     "regex": r"^\s*\(\s*[A-Z]{2,5}\s*/[^()]*\)\s*\.?\s*$",
     "description": "Sentence consisting only of a parenthesised credit such as '( RAN/Tim Liputan6 SCTV ) .'."},
    {"name": "credit_at_end", "flags": "",
     "regex": r"\S.*(?P<hit>\(\s*[A-Z]{2,5}\s*/[^()]*\)\s*\.?\s*)$",
     "description": "Sentence with other text before a final parenthesised credit, e.g. '... pribadinya . ( TNA/Merdi Sofansyah ) .'."},
    {"name": "dateline_prefix", "flags": "IGNORECASE",
     "regex": r"^\s*liputan6\s*\.\s*com\s*,\s*[^:]{1,40}:",
     "description": "Sentence starting with 'Liputan6 . com , <place> :'."},
    {"name": "short_fragment", "flags": "",
     "regex": r"^\s*\S{1,3}\s*\.?\s*$",
     "description": "Sentence that is a single token of 1-3 characters, optionally followed by '.', e.g. 'S .'."},
]
FLAG_VALUES = {"": 0, "IGNORECASE": re.IGNORECASE}


def compile_patterns():
    return {p["name"]: re.compile(p["regex"], FLAG_VALUES[p["flags"]]) for p in PATTERNS}


VERBATIM_MAX_TOKENS = 12  # only short sentences are tracked for verbatim repeats (keeps memory small)


def scan_chunk(split, paths):
    """Worker: read a chunk of article files and return partial counts (runs in a separate process)."""
    compiled = compile_patterns()
    counts = {name: collections.Counter() for name in compiled}
    docs = {name: set() for name in compiled}
    matches = {name: [] for name in compiled}
    starts, verbatim = collections.Counter(), collections.Counter()
    total = 0
    for path in paths:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        doc_id, article = str(doc["id"]), doc["clean_article"]
        for index, tokens in enumerate(article):
            text = " ".join(tokens)
            total += 1
            starts[" ".join(tokens[:3]).lower()] += 1
            if len(tokens) <= VERBATIM_MAX_TOKENS:
                verbatim[text] += 1
            for name, rx in compiled.items():
                m = rx.search(text)
                if m:
                    position = "first" if index == 0 else "last" if index == len(article) - 1 else "middle"
                    counts[name]["sentences"] += 1
                    counts[name][f"position_{position}"] += 1
                    docs[name].add(doc_id)
                    hit = m.group("hit") if "hit" in rx.groupindex else m.group(0)
                    matches[name].append((split, doc_id, index, text, hit.strip()))
    return len(paths), total, counts, docs, matches, starts, verbatim


def scan(split, sample_size, rng, workers, chunk_size=2000):
    paths = [str(p) for p in sorted((CANONICAL / split).glob("*.json"),
                                    key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)]
    chunks = [paths[i:i + chunk_size] for i in range(0, len(paths), chunk_size)]
    names = [p["name"] for p in PATTERNS]
    counts = {name: collections.Counter() for name in names}
    docs = {name: set() for name in names}
    matches = {name: [] for name in names}
    starts, verbatim = collections.Counter(), collections.Counter()
    n_docs = total = done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(scan_chunk, split, chunk) for chunk in chunks]
        for future in as_completed(futures):
            d, t, c, ds, m, s, v = future.result()
            n_docs, total, done = n_docs + d, total + t, done + 1
            for name in names:
                counts[name].update(c[name])
                docs[name].update(ds[name])
                matches[name].extend(m[name])
            starts.update(s)
            verbatim.update(v)
            if done % 10 == 0 or done == len(chunks):
                print(f"  {split}: {n_docs:,}/{len(paths):,} files", flush=True)
    summary = {name: {"sentences": counts[name]["sentences"], "documents": len(docs[name]),
                      "position_first": counts[name]["position_first"], "position_middle": counts[name]["position_middle"],
                      "position_last": counts[name]["position_last"]} for name in names}
    samples, matched = {}, {}
    for name in names:  # sort first so the sample is reproducible regardless of worker completion order
        rows = sorted(matches[name], key=lambda r: (int(r[1]) if r[1].isdigit() else r[1], r[2]))
        picked = rng.sample(rows, min(sample_size, len(rows)))
        samples[name] = [{"split": r[0], "id": r[1], "sentence_index": r[2], "text": r[3]} for r in picked]
        matched[name] = matched_texts(rows)
    discovery = {"top_sentence_starts": starts.most_common(40),
                 "repeated_verbatim_short_sentences": [[t, n] for t, n in verbatim.most_common(60) if n >= 5]}
    return {"documents": n_docs, "sentences": total, "patterns": summary}, samples, discovery, matched


TOP_GROUPS = 25    # matched-text groups listed per pattern and split; the rest are folded into one "other" entry
TOP_VARIANTS = 3   # exact matched texts shown per group
CSV_EXAMPLES = 3   # largest groups shown (as their most common exact text) in the counts.csv examples column


def group_key(hit):
    """Similar matches share a key: lowercased, single-spaced, credit initials ("( TNA/") masked as "( */"."""
    key = re.sub(r"\s+", " ", hit.lower())
    return re.sub(r"^\(\s*[a-z]{2,5}\s*/", "( */", key)


def matched_texts(rows):
    """Group sorted match rows by group_key: counts, top exact variants and the first example in document order."""
    groups = {}
    for _, doc_id, index, sentence, hit in rows:
        g = groups.setdefault(group_key(hit), {"group": group_key(hit), "sentences": 0, "documents": set(),
                                               "variants": collections.Counter(),
                                               "example": {"id": doc_id, "sentence_index": index, "sentence": sentence}})
        g["sentences"] += 1
        g["documents"].add(doc_id)
        g["variants"][hit] += 1
    ranked = sorted(groups.values(), key=lambda g: (-g["sentences"], g["group"]))
    top, rest = ranked[:TOP_GROUPS], ranked[TOP_GROUPS:]
    out = [{"group": g["group"], "sentences": g["sentences"], "documents": len(g["documents"]),
            "distinct_variants": len(g["variants"]), "top_variants": g["variants"].most_common(TOP_VARIANTS),
            "example": g["example"]} for g in top]
    if rest:
        out.append({"group": "(other)", "groups": len(rest), "sentences": sum(g["sentences"] for g in rest),
                    "documents": len(set().union(*(g["documents"] for g in rest))),
                    "distinct_variants": sum(len(g["variants"]) for g in rest),
                    "sample_groups": [g["group"] for g in rest[:10]]})
    return {"distinct_groups": len(groups), "groups": out}


def fingerprint(splits):
    h = hashlib.sha256()
    for split in splits:
        for path in sorted((CANONICAL / split).glob("*.json")):
            h.update(f"{split}/{path.name}:{path.stat().st_size}\n".encode())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"], choices=["train", "dev", "test"])
    parser.add_argument("--samples", type=int, default=50, help="random matches kept per pattern and split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="parallel reader processes")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    compile_patterns()  # fail fast on a bad regex
    rng = random.Random(args.seed)
    results, discovery, all_samples, matched = {}, {}, collections.defaultdict(list), {}
    for split in args.splits:
        results[split], samples, discovery[split], matched[split] = scan(split, args.samples, rng, args.workers)
        for name, rows in samples.items():
            all_samples[name].extend(rows)
        print(f"{split}: {results[split]['documents']:,} docs, {results[split]['sentences']:,} sentences", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "samples").mkdir(exist_ok=True)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "script": "scripts/liputan6/data/scan_boilerplate.py",
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source": str(CANONICAL.relative_to(ROOT)).replace("\\", "/"), "field": "clean_article",
              "sentence_text": "tokens joined by single spaces", "method": "regex match only; not manually verified",
              "count_units": "'sentences' = matching sentences; 'documents' = distinct documents with at least one match. "
                             "A document with several matching sentences adds several to sentences but one to documents.",
              "patterns": PATTERNS, "splits": results, "sample_seed": args.seed, "samples_per_pattern_split": args.samples,
              "source_listing_sha256": fingerprint(args.splits)}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    matches_report = {key: report[key] for key in ("created_utc", "script", "script_sha256", "source", "field",
                                                   "sentence_text", "method", "count_units", "source_listing_sha256")}
    matches_report["matched_text_rule"] = ("the regex's named group 'hit' when it has one (the credit in credit_at_end), "
                                           "otherwise the whole regex match; surrounding whitespace stripped")
    matches_report["grouping"] = (f"matched texts are grouped by lowercase, single-spaced text with credit initials "
                                  f"masked ('( TNA/' -> '( */'); the {TOP_GROUPS} largest groups per pattern and split "
                                  f"are listed with their {TOP_VARIANTS} most common exact variants and the first "
                                  f"example in document order; the rest are summed in '(other)'")
    matches_report["patterns"] = [
        {**p, "splits": {split: {"sentences": results[split]["patterns"][p["name"]]["sentences"],
                                 "documents": results[split]["patterns"][p["name"]]["documents"],
                                 **matched[split][p["name"]]} for split in results}}
        for p in PATTERNS]
    (args.output / "matches.json").write_text(json.dumps(matches_report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output / "discovery.json").write_text(json.dumps(discovery, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, rows in all_samples.items():
        with (args.output / "samples" / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output / "counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "pattern", "sentences", "documents", "first", "middle", "last", "split_sentences",
                         "split_documents", "examples"])
        for split, res in results.items():
            for name, c in res["patterns"].items():
                examples = " | ".join(g["top_variants"][0][0] for g in matched[split][name]["groups"][:CSV_EXAMPLES]
                                      if g["group"] != "(other)")
                writer.writerow([split, name, c["sentences"], c["documents"], c["position_first"],
                                 c["position_middle"], c["position_last"], res["sentences"], res["documents"], examples])
    width = max(len(p["name"]) for p in PATTERNS)
    print("\nCounts are sentences and documents: a document is counted once however many of its sentences match.")
    print(f"{'pattern':<{width}}" + "".join(f"  {s + ' sentences':>14}{s + ' docs':>11}" for s in results))
    for p in PATTERNS:
        print(f"{p['name']:<{width}}" + "".join(
            f"  {results[s]['patterns'][p['name']]['sentences']:>14,}{results[s]['patterns'][p['name']]['documents']:>11,}"
            for s in results))
    print(f"{'(all in split)':<{width}}" + "".join(f"  {results[s]['sentences']:>14,}{results[s]['documents']:>11,}" for s in results))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
