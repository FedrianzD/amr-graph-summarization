"""Build a separate no-wiki FLAG graph + hybrid BERT node-feature bundle.

Aligned nodes use cached sentence-context word vectors. Unresolved nodes use
cleaned node-label BERT vectors. Virtual nodes remain exactly zero.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
from importlib.metadata import version
import os
from pathlib import Path
import platform
import re
import tempfile
import unicodedata

import numpy as np
from scipy import sparse

import align_flag_amr as aligner
import build_flag_adjacency as graphs
import build_flag_bert_features as bert

ROOT = graphs.ROOT
OUTPUT = ROOT / "data/liputan6/flag_experimental_no_wiki_hybrid_bert_top1000_factuality"
ALIGNMENTS = Path(str(aligner.DEFAULT_OUTPUT) + "_refined_v1")
FEATURE_POLICY = {
    "aligned_nodes": "mean cached original-sentence BERT vectors at accepted alignment word indices",
    "unresolved_nodes": "BERT of processed node label alone; no original sentence used",
    "virtual_nodes": "exact zero vectors",
    "label_processing": "NFKC, remove concept sense suffix, decode literal quotes, underscores/hyphens between letters to spaces; polarity '-' becomes 'tidak'; other standalone '-' becomes 'minus'; numeric signs preserved",
    "bert_pooling": "sum last four hidden layers; mean WordPieces per word; mean words per node label or aligned span",
    "dimension": 768, "dtype": "float32", "alignment_quality": "automatic lexical/structural matches plus documented individual reviews; not gold alignments",
}


def processed_label(node):
    text = unicodedata.normalize("NFKC", aligner.label_text(node)).strip()
    if text == "-":
        return "tidak" if node.get("role") == ":polarity" else "minus"
    if text == "+":
        return "positif" if node.get("role") == ":polarity" else "plus"
    text = text.replace("_", " ")
    text = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", " ", text)
    text = " ".join(text.split())
    if not text:
        raise ValueError(f"Empty processed node label: {node['id']}")
    return text


def remove_wiki(mapping):
    """Drop wiki literal occurrences, remove wiki edges, and remap all indices."""
    removed = {n["index"] for n in mapping["nodes"]
               if n["type"] == "amr_literal" and n.get("role") == ":wiki"}
    # Wiki values are attribute-occurrence nodes in the parent graph. A concept
    # that is also used by a non-wiki relation remains a concept in this variant.
    kept = [n for n in mapping["nodes"] if n["index"] not in removed]
    old_to_new = {n["index"]: i for i, n in enumerate(kept)}
    nodes = [dict(copy.deepcopy(n), index=i, source_node_index=n["index"])
             for i, n in enumerate(kept)]
    amr_edges = []
    for edge in mapping["amr_edges"]:
        if edge["role"] == ":wiki":
            continue
        if edge["source"] not in old_to_new or edge["target"] not in old_to_new:
            raise ValueError("Wiki literal unexpectedly participates in a non-wiki edge")
        amr_edges.append(dict(edge, source=old_to_new[edge["source"]], target=old_to_new[edge["target"]]))
    pairs = set()

    def add(u, v):
        pairs.add((u, v))
        pairs.add((v, u))

    count = mapping["sentence_count"]
    for j in range(count):
        add(0, j + 1)
        if j:
            add(j, j + 1)
    for node in nodes:
        if node["type"].startswith("amr_"):
            add(node["sentence_index"] + 1, node["index"])
    for edge in amr_edges:
        add(edge["source"], edge["target"])
    row, col = zip(*sorted(pairs))
    adjacency = sparse.csr_matrix((np.ones(len(row), dtype=np.uint8), (row, col)),
                                  shape=(len(nodes), len(nodes)))
    if (adjacency != adjacency.T).nnz or not np.all(adjacency.data == 1):
        raise ValueError("Invalid no-wiki adjacency")
    if sparse.csgraph.connected_components(adjacency, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected no-wiki graph")
    policy = dict(mapping["graph_policy"], wiki="removed wiki edges and wiki literal occurrence nodes")
    return adjacency, {"doc_id": mapping["doc_id"], "sentence_count": count,
                       "nodes": nodes, "amr_edges": amr_edges, "graph_policy": policy,
                       "removed_source_node_indices": sorted(removed)}


def assemble(mapping, alignment, word_vectors, label_vectors):
    records = {r["node_index"]: r for r in alignment["alignments"]}
    matrix = np.zeros((len(mapping["nodes"]), 768), dtype=np.float32)
    sources = []
    for node in mapping["nodes"]:
        row = {"node_index": node["index"], "node_id": node["id"],
               "source_node_index": node["source_node_index"]}
        if node["type"] in {"document", "sentence"}:
            row["feature_source"] = "virtual_zero"
        else:
            record = records[node["source_node_index"]]
            if record["node_id"] != node["id"]:
                raise ValueError("Node identity changed during index remapping")
            if record["status"] == "unresolved":
                text = processed_label(node)
                matrix[node["index"]] = label_vectors[text]
                row.update(feature_source="processed_node_label", processed_label=text,
                           original_alignment_status=record["status"])
            else:
                if not record["word_indices"]:
                    raise ValueError("Accepted alignment has no words")
                matrix[node["index"]] = word_vectors[node["sentence_index"]][record["word_indices"]].mean(axis=0)
                row.update(feature_source="sentence_context", sentence_index=node["sentence_index"],
                           word_indices=record["word_indices"], aligned_words=record["aligned_words"],
                           alignment_status=record["status"], alignment_method=record["method"])
        sources.append(row)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite hybrid feature matrix")
    real = [n["index"] for n in mapping["nodes"] if n["type"].startswith("amr_")]
    if np.any(np.linalg.norm(matrix[real], axis=1) == 0):
        raise ValueError("A real AMR node has an empty feature vector")
    return matrix, sources


def inputs(args):
    parent = graphs.read_json(args.graph_root / "build_report.json")
    lock = graphs.read_json(args.graph_root / "lock.json")
    manifest = graphs.read_json(args.graph_root / "split_manifest.json")
    aligned = graphs.read_json(args.alignment_root / "alignment_report.json")
    words = graphs.read_json(args.word_feature_root / "word_feature_report.json")
    if (graphs.sha256(args.graph_root / "split_manifest.json") != parent["manifest_sha256"]
            or graphs.sha256(args.graph_root / "lock.json") != parent["lock_sha256"]
            or aligned["graph_manifest_sha256"] != parent["manifest_sha256"]
            or aligned["graph_build_report_sha256"] != graphs.sha256(args.graph_root / "build_report.json")
            or words["manifest_sha256"] != parent["manifest_sha256"]
            or graphs.sha256(args.word_feature_root / "split_manifest.json") != parent["manifest_sha256"]):
        raise ValueError("Cohort or input report provenance mismatch")
    for report in (parent, lock, aligned, words):
        if [r["doc_id"] for r in report["documents"]] != manifest["train"]:
            raise ValueError("Input document membership/order mismatch")
    receipt = graphs.read_json(args.model_dir / "model_receipt.json")
    if receipt != words["model"]:
        raise ValueError("Label BERT differs from the cached sentence BERT")
    return parent, lock, manifest, aligned, words


def load_document(args, parent, locked, aligned, cached):
    doc = parent["doc_id"]
    mapping, words = aligner.load_document(args.graph_root, parent, args.source_root, locked)
    alignment_path = args.alignment_root / "train" / f"{doc}.alignments.json"
    cache_path = args.word_feature_root / "train" / f"{doc}.npz"
    word_map_path = args.word_feature_root / "train" / f"{doc}.words.json"
    if (graphs.sha256(alignment_path) != aligned["sha256"]
            or graphs.sha256(cache_path) != cached["sha256"]
            or graphs.sha256(word_map_path) != cached["word_map_sha256"]
            or cached["source_json_sha256"] != locked["source_json_sha256"]):
        raise ValueError(f"Changed alignment or cached word features: {doc}")
    alignment = graphs.read_json(alignment_path)
    if (alignment["node_map_sha256"] != parent["node_map_sha256"]
            or alignment["source_json_sha256"] != locked["source_json_sha256"]
            or graphs.read_json(word_map_path)["words"] != words):
        raise ValueError(f"Word/node provenance mismatch: {doc}")
    aligner.validate_document(alignment, mapping, words)
    with np.load(cache_path, allow_pickle=False) as data:
        if data.files != [f"sentence_{j:06d}" for j in range(len(words))]:
            raise ValueError(f"Cached sentence keys mismatch: {doc}")
        vectors = [data[f"sentence_{j:06d}"] for j in range(len(words))]
    if any(v.shape != (len(w), 768) or v.dtype != np.float32 or not np.isfinite(v).all()
           for v, w in zip(vectors, words)):
        raise ValueError(f"Invalid source word features: {doc}")
    return mapping, alignment, vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-root", type=Path, default=graphs.OUTPUT)
    parser.add_argument("--alignment-root", type=Path, default=ALIGNMENTS)
    parser.add_argument("--word-feature-root", type=Path, default=bert.WORD_OUTPUT)
    parser.add_argument("--source-root", type=Path, default=graphs.SOURCE)
    parser.add_argument("--model-dir", type=Path, default=bert.MODEL_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--stride", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 <= args.stride < 510:
        parser.error("Require positive batch size and 0 <= stride < 510")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite a versioned bundle: {args.output}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parent, lock, manifest, aligned, words = inputs(args)
    rows = list(zip(parent["documents"], lock["documents"], aligned["documents"], words["documents"]))
    labels = set()
    for ordinal, row in enumerate(rows, 1):
        mapping, alignment, _ = load_document(args, *row)
        _, filtered = remove_wiki(mapping)
        by_index = {r["node_index"]: r for r in alignment["alignments"]}
        labels.update(processed_label(n) for n in filtered["nodes"] if n["type"].startswith("amr_")
                      and by_index[n["source_node_index"]]["status"] == "unresolved")
        if ordinal % 100 == 0:
            print(f"Preflight verified {ordinal:,}/{len(rows):,}", flush=True)
    model, tokenizer, device, receipt = bert.load_bert(args)
    label_list = sorted(labels)
    label_vectors = {}
    for start in range(0, len(label_list), 128):
        chunk = label_list[start:start + 128]
        vectors, _ = bert.encode_words([label.split() for label in chunk], tokenizer, model,
                                       device, args.batch_size, args.stride)
        label_vectors.update({label: value.mean(axis=0).astype(np.float32) for label, value in zip(chunk, vectors)})
        if start % 1024 == 0:
            print(f"Embedded fallback labels {min(start + 128, len(label_list)):,}/{len(label_list):,}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    totals, summaries = Counter(), []
    with tempfile.TemporaryDirectory(prefix=".flag-hybrid-", dir=args.output.parent) as temp:
        stage = Path(temp) / "bundle"
        (stage / "train").mkdir(parents=True)
        for ordinal, row in enumerate(rows, 1):
            mapping, alignment, word_vectors = load_document(args, *row)
            adjacency, filtered = remove_wiki(mapping)
            features, sources = assemble(filtered, alignment, word_vectors, label_vectors)
            doc = mapping["doc_id"]
            paths = {"adjacency": stage / "train" / f"{doc}.adjacency.npz",
                     "features": stage / "train" / f"{doc}.features.npy",
                     "nodes": stage / "train" / f"{doc}.nodes.json",
                     "feature_sources": stage / "train" / f"{doc}.feature_sources.json"}
            sparse.save_npz(paths["adjacency"], adjacency)
            np.save(paths["features"], features, allow_pickle=False)
            graphs.write_json(paths["nodes"], filtered)
            graphs.write_json(paths["feature_sources"], {"doc_id": doc, "feature_policy": FEATURE_POLICY,
                                                        "nodes": sources})
            if (sparse.load_npz(paths["adjacency"]) != adjacency).nnz or not np.array_equal(np.load(paths["features"], allow_pickle=False), features):
                raise ValueError(f"Serialized graph/features mismatch: {doc}")
            counts = Counter(r["feature_source"] for r in sources)
            totals.update(counts)
            totals.update(documents=1, sentences=mapping["sentence_count"], nodes=len(filtered["nodes"]),
                          removed_wiki_nodes=len(filtered["removed_source_node_indices"]), directed_edges=adjacency.nnz)
            summaries.append({"doc_id": doc, "nodes": len(filtered["nodes"]), "feature_shape": list(features.shape),
                              "feature_sources": dict(counts), "removed_wiki_nodes": len(filtered["removed_source_node_indices"]),
                              "files_sha256": {key: graphs.sha256(path) for key, path in paths.items()}})
            if ordinal % 100 == 0:
                print(f"Built and verified hybrid graph/features {ordinal:,}/{len(rows):,}", flush=True)
        graphs.write_json(stage / "split_manifest.json", manifest)
        graphs.write_json(stage / "cohort_lock.json", lock)
        np.savez_compressed(stage / "fallback_label_embeddings.npz", labels=np.array(label_list, dtype=str),
                            embeddings=np.stack([label_vectors[label] for label in label_list]) if label_list else np.empty((0, 768), dtype=np.float32))
        graphs.write_json(stage / "bundle_manifest.json", {
            "schema_version": "flag-no-wiki-hybrid-bert-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "totals": dict(totals), "unique_fallback_labels": len(label_list), "model": receipt,
            "feature_policy": FEATURE_POLICY, "graph_policy": filtered["graph_policy"],
            "scope": "Same locked pilot cohort; new no-wiki graph snapshot and hybrid BERT node features. Not an exact FLAG feature reproduction.",
            "source_graph_report_sha256": graphs.sha256(args.graph_root / "build_report.json"),
            "source_alignment_report_sha256": graphs.sha256(args.alignment_root / "alignment_report.json"),
            "source_word_feature_report_sha256": graphs.sha256(args.word_feature_root / "word_feature_report.json"),
            "consumed_manifest_sha256": parent["manifest_sha256"], "consumed_lock_sha256": parent["lock_sha256"],
            "files_sha256": {filename: graphs.sha256(stage / filename) for filename in
                             ("split_manifest.json", "cohort_lock.json", "fallback_label_embeddings.npz")},
            "script_sha256": graphs.sha256(__file__), "encoder_script_sha256": graphs.sha256(bert.__file__),
            "python": platform.python_version(), "device": device, "seed": 0, "deterministic_algorithms": True,
            "packages": {name: version(name) for name in ("torch", "transformers", "numpy", "scipy", "tokenizers")},
            "documents": summaries,
        })
        stage.rename(args.output)
    print(dict(totals), flush=True)
    print(f"BUILT complete adjacency + node features: {args.output}", flush=True)


if __name__ == "__main__":
    main()
