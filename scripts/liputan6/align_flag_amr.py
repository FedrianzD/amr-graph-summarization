"""Create conservative, auditable Indonesian AMR-to-canonical-word alignments.

Unmatched or ambiguous nodes remain unresolved. No nearest-word guess or
node-label embedding is substituted for a missing sentence alignment.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
import re
import tempfile
import unicodedata
from pathlib import Path

import penman.constant
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

import build_flag_adjacency as graph_builder

ROOT = graph_builder.ROOT
DEFAULT_OUTPUT = ROOT / "data/liputan6/flag_experimental_bert_alignments_top1000_factuality"
ALIGNMENT_SCHEMA = "flag-canonical-word-alignment-v1"


def normalize(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", str(text)).casefold()))


@lru_cache(maxsize=100000)
def stem(text):
    return STEMMER.stem(text)


STEMMER = StemmerFactory().create_stemmer()


def label_text(node):
    label = str(node["label"])
    if node["type"] == "amr_concept":
        return re.sub(r"-\d\d$", "", label)
    if label.startswith('"'):
        return str(penman.constant.evaluate(label))
    return label


@lru_cache(maxsize=64)
def surface_index(words):
    normalized = [normalize(word) for word in words]
    index, compact_index = {}, {}
    for start in range(len(words)):
        if not normalized[start]:
            continue
        for end in range(start + 1, min(len(words), start + 12) + 1):
            if not normalized[end - 1]:
                continue
            span = " ".join(normalized[start:end]).strip()
            indices = list(range(start, end))
            index.setdefault(span, []).append(indices)
            compact_index.setdefault(span.replace(" ", ""), []).append(indices)
    return normalized, index, compact_index


def candidate_spans(text, words, morphological=False):
    query = normalize(text)
    if not query:
        return []
    normalized, index, compact_index = surface_index(tuple(words))
    if morphological:
        # Stem only single-word concepts; stemming arbitrary phrases is unsafe.
        if len(query.split()) != 1 or not query.isalpha() or len(query) < 3:
            return []
        # Cheap suffix screen before expensive morphology. This deliberately
        # sacrifices recall rather than claiming arbitrary paraphrase matches.
        key = query[1:] if len(query) >= 4 else query
        candidates = [(i, word) for i, word in enumerate(normalized)
                      if len(word.split()) == 1 and word.isalpha()
                      and (key in word or (len(word) >= 4 and word[1:] in query))]
        if not candidates:
            return []
        root = stem(query)
        return [[i] for i, word in candidates if stem(word) == root]
    # Compare complete token spans, never substrings (e.g. 'ram' vs 'program').
    matches = list(index.get(query, []))
    if text != text.casefold():
        matches.extend(compact_index.get(query.replace(" ", ""), []))
    return matches


def align_sentence(nodes, amr_edges, sentence_index, words):
    records = {}
    for node in nodes:
        candidates = candidate_spans(label_text(node), words)
        method = "unique_normalized_surface_span"
        if not candidates and node["type"] == "amr_concept":
            candidates = candidate_spans(label_text(node), words, morphological=True)
            method = "unique_sastrawi_stem"
        unique = sorted({tuple(c) for c in candidates})
        accepted = len(unique) == 1
        records[node["index"]] = {
            "node_index": node["index"], "node_id": node["id"],
            "sentence_index": sentence_index, "label": node["label"],
            "word_indices": list(unique[0]) if accepted else [],
            "status": "automatic" if accepted else "unresolved",
            "method": method if accepted else ("ambiguous_surface_matches" if unique else "no_lexical_match"),
            "candidate_word_indices": [list(c) for c in unique],
        }
    # AMR :name nodes and their entity parents can share the anchored name span.
    outgoing = {}
    for edge in amr_edges:
        outgoing.setdefault(edge["source"], []).append(edge)
    for node in nodes:
        ops = [e for e in outgoing.get(node["index"], []) if re.fullmatch(r":op\d+", e["role"])]
        if not ops or node["label"] not in {"nama", "name"}:
            continue
        ops.sort(key=lambda e: int(e["role"][3:]))
        parts = [records[e["target"]]["word_indices"] for e in ops]
        if not all(parts):
            continue
        ordered_words = [index for part in parts for index in part]
        if ordered_words != list(range(min(ordered_words), max(ordered_words) + 1)):
            continue
        name_indices = sorted(set(ordered_words))
        targets = [node["index"]] + [e["source"] for e in amr_edges
                                      if e["target"] == node["index"] and e["role"] == ":name"]
        for target in targets:
            if records[target]["status"] == "unresolved":
                records[target].update(word_indices=name_indices, status="automatic",
                                       method="structural_named_entity_from_unique_name_literals")
    for record in records.values():
        record["aligned_words"] = [words[i] for i in record["word_indices"]]
    return list(records.values())


def load_document(graph_root, report_record, source_root, locked):
    doc = report_record["doc_id"]
    map_path = graph_root / "train" / f"{doc}.nodes.json"
    matrix_path = graph_root / "train" / f"{doc}.npz"
    source_path = source_root / "train" / f"{doc}.json"
    if (graph_builder.sha256(map_path) != report_record["node_map_sha256"]
            or graph_builder.sha256(matrix_path) != report_record["matrix_sha256"]
            or graph_builder.sha256(source_path) != locked["source_json_sha256"]):
        raise ValueError(f"Changed locked graph/map/article: {doc}")
    mapping = graph_builder.read_json(map_path)
    words = graph_builder.read_json(source_path)["clean_article"]
    if len(words) != mapping["sentence_count"]:
        raise ValueError(f"Sentence count mismatch: {doc}")
    if any(not isinstance(row, list) or not row or any(not isinstance(w, str) or not w for w in row) for row in words):
        raise ValueError(f"Invalid canonical tokens: {doc}")
    return mapping, words


def validate_document(alignment, mapping, words, require_complete=False):
    expected = {n["index"]: n for n in mapping["nodes"] if n["type"].startswith("amr_")}
    records = alignment["alignments"]
    if [r["node_index"] for r in records] != list(expected):
        raise ValueError("Alignment rows do not match ordered AMR node indices")
    if alignment["words"] != words or alignment["doc_id"] != mapping["doc_id"]:
        raise ValueError("Alignment source tokens/document mismatch")
    unresolved = []
    for record in records:
        node = expected[record["node_index"]]
        if record["node_id"] != node["id"] or record["sentence_index"] != node["sentence_index"]:
            raise ValueError("Alignment node identity/sentence mismatch")
        indices = record["word_indices"]
        sentence_words = words[node["sentence_index"]]
        if indices != sorted(set(indices)) or any(type(i) is not int or i < 0 or i >= len(sentence_words) for i in indices):
            raise ValueError("Invalid aligned word indices")
        if record["aligned_words"] != [sentence_words[i] for i in indices]:
            raise ValueError("Alignment text does not match indexed source words")
        if record["status"] not in {"automatic", "reviewed", "unresolved"}:
            raise ValueError("Unknown alignment status")
        if record["status"] == "unresolved":
            if indices:
                raise ValueError("Unresolved node cannot carry accepted word indices")
            unresolved.append(record["node_index"])
        elif not indices:
            raise ValueError("Accepted alignment must contain source words")
    if require_complete and unresolved:
        raise ValueError(f"{mapping['doc_id']}: {len(unresolved)} unresolved AMR nodes; features cannot be published")
    return unresolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-root", type=Path, default=graph_builder.OUTPUT)
    parser.add_argument("--source-root", type=Path, default=graph_builder.SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite alignments: {args.output}")
    report = graph_builder.read_json(args.graph_root / "build_report.json")
    manifest = graph_builder.read_json(args.graph_root / "split_manifest.json")
    lock = graph_builder.read_json(args.graph_root / "lock.json")
    if (graph_builder.sha256(args.graph_root / "split_manifest.json") != report["manifest_sha256"]
            or graph_builder.sha256(args.graph_root / "lock.json") != report["lock_sha256"]
            or [r["doc_id"] for r in report["documents"]] != manifest["train"]
            or [r["doc_id"] for r in lock["documents"]] != manifest["train"]):
        raise ValueError("Graph build report and locked manifest differ")
    totals, methods = Counter(), Counter()
    summaries, examples = [], []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flag-align-", dir=args.output.parent) as temp:
        stage = Path(temp) / "alignments"
        (stage / "train").mkdir(parents=True)
        for ordinal, (record, locked) in enumerate(zip(report["documents"], lock["documents"]), 1):
            mapping, words = load_document(args.graph_root, record, args.source_root, locked)
            aligned = []
            for j, sentence_words in enumerate(words):
                nodes = [n for n in mapping["nodes"] if n.get("sentence_index") == j and n["type"].startswith("amr_")]
                edges = [e for e in mapping["amr_edges"] if e["sentence_index"] == j]
                aligned.extend(align_sentence(nodes, edges, j, sentence_words))
            alignment = {"schema_version": ALIGNMENT_SCHEMA, "doc_id": record["doc_id"],
                         "words": words, "node_map_sha256": record["node_map_sha256"],
                         "source_json_sha256": locked["source_json_sha256"], "alignments": aligned}
            unresolved = validate_document(alignment, mapping, words)
            path = stage / "train" / f"{record['doc_id']}.alignments.json"
            graph_builder.write_json(path, alignment)
            summaries.append({"doc_id": record["doc_id"], "sha256": graph_builder.sha256(path),
                              "amr_nodes": len(aligned), "unresolved_nodes": len(unresolved)})
            totals.update(documents=1, amr_nodes=len(aligned), unresolved_nodes=len(unresolved),
                          complete_documents=int(not unresolved))
            methods.update(r["method"] for r in aligned)
            for r in aligned:
                if r["status"] == "unresolved" and len(examples) < 100:
                    examples.append(dict(r, doc_id=record["doc_id"], sentence=" ".join(words[r["sentence_index"]])))
            if ordinal % 100 == 0:
                print(f"Aligned/audited {ordinal:,}/{len(report['documents']):,}", flush=True)
        graph_builder.write_json(stage / "alignment_report.json", {
            "schema_version": ALIGNMENT_SCHEMA, "graph_manifest_sha256": report["manifest_sha256"],
            "graph_build_report_sha256": graph_builder.sha256(args.graph_root / "build_report.json"),
            "script_sha256": graph_builder.sha256(__file__),
            "method": "conservative Indonesian lexical/stem and named-entity structure rules",
            "validation": "Source identity, coverage, token bounds and text checked; automatic links are not gold semantic annotations",
            "unresolved_policy": "No fabricated span; block feature publication until resolved",
            "totals": dict(totals), "methods": dict(methods), "documents": summaries,
            "unresolved_examples": examples,
        })
        stage.rename(args.output)
    print(json.dumps(dict(totals), indent=2), flush=True)
    print(f"Alignment candidates and audit: {args.output}")


if __name__ == "__main__":
    main()
