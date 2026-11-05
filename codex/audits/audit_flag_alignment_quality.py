"""Summarize unresolved FLAG alignments and prepare deterministic review examples."""
from collections import Counter, defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALIGNMENTS = ROOT / "data/liputan6/flag_experimental_bert_alignments_top1000_factuality"
GRAPHS = ROOT / "data/liputan6/flag_experimental_adjacency_top1000_factuality"


def main():
    report = json.loads((ALIGNMENTS / "alignment_report.json").read_text(encoding="utf-8"))
    labels, types, methods, examples = Counter(), Counter(), Counter(), defaultdict(list)
    for row in report["documents"]:
        doc = row["doc_id"]
        alignment = json.loads((ALIGNMENTS / "train" / f"{doc}.alignments.json").read_text(encoding="utf-8"))
        mapping = json.loads((GRAPHS / "train" / f"{doc}.nodes.json").read_text(encoding="utf-8"))
        for r in alignment["alignments"]:
            if r["status"] != "unresolved":
                continue
            node = mapping["nodes"][r["node_index"]]
            labels[r["label"]] += 1
            types[node["type"]] += 1
            methods[r["method"]] += 1
            if len(examples[r["label"]]) < 3:
                examples[r["label"]].append({"doc_id": doc, "node_index": r["node_index"],
                    "sentence_index": r["sentence_index"], "type": node["type"],
                    "role": node.get("role"), "label": r["label"],
                    "words": alignment["words"][r["sentence_index"]],
                    "candidate_word_indices": r["candidate_word_indices"]})
    result = {"unresolved_types": dict(types), "unresolved_reasons": dict(methods),
              "top_unresolved_labels": labels.most_common(50),
              "review_examples": {label: examples[label] for label, _ in labels.most_common(30)}}
    out = ROOT / "artifacts/flag_alignment_quality_audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "review_examples"}, indent=2, ensure_ascii=False))
    print(json.dumps({label: examples[label][:1] for label, _ in labels.most_common(15)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
