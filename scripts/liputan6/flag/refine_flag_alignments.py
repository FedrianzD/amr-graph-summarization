"""Create a new alignment snapshot with explicit translation and review evidence.

This preserves unresolved nodes and never modifies the frozen adjacency.
"""
import argparse
from collections import Counter
import copy
from pathlib import Path
import tempfile

import align_flag_amr as aligner
import build_flag_adjacency as graphs

# Narrow country-name translations; no nearest-neighbor or arbitrary-word rule.
COUNTRY_ALIASES = {
    "England": ["Inggris"], "Netherlands": ["Belanda"], "Germany": ["Jerman"],
    "France": ["Prancis", "Perancis"], "Japan": ["Jepang"], "China": ["Tiongkok", "Cina"],
    "UnitedStates": ["Amerika Serikat"], "SouthKorea": ["Korea Selatan"],
    "NorthKorea": ["Korea Utara"], "Russia": ["Rusia"], "Spain": ["Spanyol"], "Italy": ["Italia"],
}

# These individual cases were inspected against the actual sentence and graph.
REVIEWED = {
    ("249015", 39): {"label": "sebab-01", "words": ["akibat"], "indices": [9],
                    "reason": "Causal predicate is explicitly expressed by akibat in this sentence."},
    ("249015", 47): {"label": "entitas-tanggal", "words": ["2008"], "indices": [17],
                    "reason": "The date entity attached to the final-round phrase denotes its explicit year 2008."},
}


def refine_document(data, mapping):
    changes = []
    by_index = {r["node_index"]: r for r in data["alignments"]}
    for r in data["alignments"]:
        if r["status"] != "unresolved":
            continue
        node = mapping["nodes"][r["node_index"]]
        words = data["words"][r["sentence_index"]]
        value = aligner.label_text(node)
        if node["type"] == "amr_literal" and value in COUNTRY_ALIASES:
            spans = {tuple(span) for alias in COUNTRY_ALIASES[value] for span in aligner.candidate_spans(alias, words)}
            if len(spans) == 1:
                r.update(word_indices=list(next(iter(spans))), status="automatic",
                         method="explicit_country_translation_alias")
                changes.append({"node_index": r["node_index"], "method": r["method"]})
        reviewed = REVIEWED.get((data["doc_id"], r["node_index"]))
        if reviewed:
            if r["label"] != reviewed["label"] or [words[i] for i in reviewed["indices"]] != reviewed["words"]:
                raise ValueError("Reviewed example no longer matches its evidence")
            r.update(word_indices=reviewed["indices"], status="reviewed", method="individual_source_and_graph_review",
                     review_reason=reviewed["reason"])
            changes.append({"node_index": r["node_index"], "method": r["method"], "reason": reviewed["reason"]})
        r["aligned_words"] = [words[i] for i in r["word_indices"]]
    # Propagate newly anchored names using the same strict, contiguous-name rule.
    for j, words in enumerate(data["words"]):
        edges = [e for e in mapping["amr_edges"] if e["sentence_index"] == j]
        name_nodes = [n for n in mapping["nodes"] if n.get("sentence_index") == j
                      and n.get("label") in {"nama", "name"}]
        for node in name_nodes:
            ops = [e for e in edges if e["source"] == node["index"] and e["role"].startswith(":op")
                   and e["role"][3:].isdigit()]
            ops.sort(key=lambda e: int(e["role"][3:]))
            parts = [by_index[e["target"]]["word_indices"] for e in ops]
            if not parts or not all(parts):
                continue
            indices = [i for part in parts for i in part]
            if indices != list(range(min(indices), max(indices) + 1)):
                continue
            targets = [node["index"]] + [e["source"] for e in edges if e["target"] == node["index"] and e["role"] == ":name"]
            for target in targets:
                r = by_index[target]
                if r["status"] == "unresolved":
                    r.update(word_indices=indices, aligned_words=[words[i] for i in indices], status="automatic",
                             method="structural_name_from_translation_anchored_literals")
                    changes.append({"node_index": target, "method": r["method"]})
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=aligner.DEFAULT_OUTPUT)
    parser.add_argument("--graph-root", type=Path, default=graphs.OUTPUT)
    parser.add_argument("--output", type=Path, default=Path(str(aligner.DEFAULT_OUTPUT) + "_refined_v1"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite a reviewed alignment snapshot")
    report = graphs.read_json(args.input / "alignment_report.json")
    graph_report = graphs.read_json(args.graph_root / "build_report.json")
    if graphs.sha256(args.graph_root / "build_report.json") != report["graph_build_report_sha256"]:
        raise ValueError("Graph build provenance mismatch")
    if [r["doc_id"] for r in report["documents"]] != [r["doc_id"] for r in graph_report["documents"]]:
        raise ValueError("Alignment/graph cohort mismatch")
    totals, methods, summaries, all_changes, examples = Counter(), Counter(), [], [], []
    with tempfile.TemporaryDirectory(prefix=".flag-align-review-", dir=args.output.parent) as temp:
        stage = Path(temp) / "alignments"
        (stage / "train").mkdir(parents=True)
        for record, graph_record in zip(report["documents"], graph_report["documents"]):
            doc = record["doc_id"]
            input_path = args.input / "train" / f"{doc}.alignments.json"
            map_path = args.graph_root / "train" / f"{doc}.nodes.json"
            if graphs.sha256(input_path) != record["sha256"] or graphs.sha256(map_path) != graph_record["node_map_sha256"]:
                raise ValueError(f"Changed alignment or node map: {doc}")
            data = graphs.read_json(input_path)
            mapping = graphs.read_json(map_path)
            changes = refine_document(data, mapping)
            unresolved = aligner.validate_document(data, mapping, data["words"])
            path = stage / "train" / input_path.name
            graphs.write_json(path, data)
            summaries.append({"doc_id": doc, "sha256": graphs.sha256(path),
                              "amr_nodes": len(data["alignments"]), "unresolved_nodes": len(unresolved)})
            totals.update(documents=1, amr_nodes=len(data["alignments"]), unresolved_nodes=len(unresolved),
                          complete_documents=int(not unresolved), newly_aligned_nodes=len(changes))
            methods.update(r["method"] for r in data["alignments"])
            if changes:
                all_changes.append({"doc_id": doc, "changes": changes})
            for r in data["alignments"]:
                if r["status"] == "unresolved" and len(examples) < 100:
                    examples.append(dict(r, doc_id=doc, sentence=" ".join(data["words"][r["sentence_index"]])))
        revised = copy.deepcopy(report)
        revised.update(script_sha256=graphs.sha256(__file__), parent_alignment_report_sha256=graphs.sha256(args.input / "alignment_report.json"),
                       method=report["method"] + "; narrow country translations and individual source/graph review",
                       totals=dict(totals), methods=dict(methods), documents=summaries, unresolved_examples=examples)
        graphs.write_json(stage / "alignment_report.json", revised)
        graphs.write_json(stage / "review_changes.json", {"country_aliases": COUNTRY_ALIASES,
                                                          "individual_reviews": list(REVIEWED.values()), "documents": all_changes})
        stage.rename(args.output)
    print(dict(totals))
    print(f"Refined alignment snapshot: {args.output}")


if __name__ == "__main__":
    main()
