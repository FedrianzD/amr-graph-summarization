"""Freeze a factuality-ranked pilot cohort and build FLAG Plan-C adjacency.

Run with --create-lock once, then run without it to build training graphs.
This builds graph structure only; it does not generate node embeddings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sqlite3
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import penman
from penman.models.noop import NoOpModel
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK = ROOT / "datasets/locks/flag_experimental_adjacency_top1000_factuality"
PARENT_LOCK = ROOT / "datasets/locks/liputan6_train_116663"
SOURCE = ROOT / "data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical"
DATABASE = ROOT / "data/liputan6/amr_graphs/sqlite/train.sqlite"
FACTUALITY = ROOT / "data/liputan6/faktualitas_lip6_v2.csv"
OUTPUT = ROOT / "data/liputan6/flag_experimental_adjacency_top1000_factuality"
SCHEMA = "flag-experimental-adjacency-lock-v1"
GRAPH_POLICY = {
    "method": "FLAG Plan C / paper Figure 3",
    "document_to_sentences": True,
    "sentence_to_all_own_amr_nodes": True,
    "consecutive_sentence_edges": True,
    "preserve_amr_edges": True,
    "bidirectional": True,
    "binary": True,
    "self_loops": "preserve original AMR self-loops; add no synthetic self-loops",
    "literals": "one node per attribute triple occurrence, including wiki and polarity",
    "node_order": "document, ordered sentences, sentence AMR variables then literal occurrences",
    "relation_labels": "retained in node-map AMR edge metadata, not encoded in adjacency",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def connect(database):
    return sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)


def document_inputs(db, source, doc_id, split="train"):
    if split not in {"train", "dev", "test"}:
        raise ValueError("Unknown source split")
    path = Path(source) / split / f"{doc_id}.json"
    raw = path.read_bytes()
    article = json.loads(raw.decode("utf-8-sig"))["clean_article"]
    if not isinstance(article, list) or not article:
        raise ValueError(f"Empty/invalid canonical article: {doc_id}")
    rows = db.execute(
        "SELECT sent_idx,sentence_id,amr_penman FROM graphs "
        "WHERE split=? AND doc_id=? ORDER BY sent_idx", (split, doc_id)
    ).fetchall()
    if [r[0] for r in rows] != list(range(len(article))):
        raise ValueError(f"Incomplete AMR sentence coverage: {doc_id}; expected {len(article)}, got {len(rows)}")
    graphs = []
    h = hashlib.sha256()
    for idx, sid, text in rows:
        if sid != f"{doc_id}_{idx}" or not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid AMR row: {doc_id}/{idx}")
        parsed = penman.loads(text, model=NoOpModel())
        if len(parsed) != 1 or not parsed[0].instances() or parsed[0].top is None:
            raise ValueError(f"Expected one nonempty AMR: {sid}")
        if parsed[0].metadata.get("id") != sid:
            raise ValueError(f"AMR metadata ID mismatch: {sid}")
        graphs.append(parsed[0])
        h.update(json.dumps([idx, sid, text], ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    return graphs, {
        "doc_id": doc_id, "sentence_count": len(article),
        "source_json_sha256": hashlib.sha256(raw).hexdigest(),
        "amr_rows_sha256": h.hexdigest(),
    }


def build_graph(graphs, doc_id):
    """Construct symmetric binary CSR adjacency and its exact node inventory."""
    if not graphs:
        raise ValueError("A document must contain at least one sentence")
    nodes = [{"index": 0, "type": "document", "id": f"{doc_id}:document"}]
    nodes.extend({"index": j + 1, "type": "sentence", "sentence_index": j,
                  "id": f"{doc_id}:sentence:{j}"} for j in range(len(graphs)))
    edges = set()
    amr_edges = []

    def link(u, v):
        edges.add((u, v))
        edges.add((v, u))

    for j, graph in enumerate(graphs):
        sentence = j + 1
        link(0, sentence)
        if j:
            link(sentence - 1, sentence)
        variable_nodes = {}
        for source, _, concept in graph.instances():
            if source in variable_nodes:
                raise ValueError(f"Duplicate AMR variable: {doc_id}/{j}/{source}")
            index = len(nodes)
            variable_nodes[source] = index
            nodes.append({"index": index, "type": "amr_concept", "sentence_index": j,
                          "id": f"{doc_id}:sentence:{j}:variable:{source}",
                          "variable": source, "label": concept})
            link(sentence, index)
        if graph.top not in variable_nodes:
            raise ValueError(f"Unknown AMR root: {doc_id}/{j}")
        for triple_index, (source, role, target) in enumerate(graph.triples):
            if role == ":instance":
                continue
            if source not in variable_nodes:
                raise ValueError(f"Unknown AMR edge source: {doc_id}/{j}/{source}")
            u = variable_nodes[source]
            if target in variable_nodes:
                v = variable_nodes[target]
            else:
                v = len(nodes)
                nodes.append({"index": v, "type": "amr_literal", "sentence_index": j,
                              "id": f"{doc_id}:sentence:{j}:literal:{triple_index}",
                              "label": target, "role": role, "source_variable": source})
                link(sentence, v)
            link(u, v)
            amr_edges.append({"source": u, "target": v, "role": role,
                              "sentence_index": j})
    ordered = sorted(edges)
    row, col = zip(*ordered)
    adjacency = sparse.csr_matrix((np.ones(len(ordered), dtype=np.uint8), (row, col)),
                                  shape=(len(nodes), len(nodes)))
    if (adjacency != adjacency.T).nnz or not np.all(adjacency.data == 1):
        raise ValueError(f"Invalid binary undirected adjacency: {doc_id}")
    if sparse.csgraph.connected_components(adjacency, directed=False, return_labels=False) != 1:
        raise ValueError(f"Disconnected document graph: {doc_id}")
    if adjacency[0].nnz != len(graphs):
        raise ValueError(f"Invalid document degree: {doc_id}")
    return adjacency, {"doc_id": doc_id, "sentence_count": len(graphs), "nodes": nodes,
                       "amr_edges": amr_edges, "graph_policy": GRAPH_POLICY}


def create_lock(args):
    if args.lock_dir.exists():
        raise FileExistsError(f"Refusing to overwrite experimental lock: {args.lock_dir}")
    parent = read_json(PARENT_LOCK / "split_manifest.json")
    receipt = read_json(PARENT_LOCK / "lock.json")
    if sha256(PARENT_LOCK / "split_manifest.json") != receipt["files_sha256"]["split_manifest.json"]:
        raise ValueError("Authoritative full-cohort manifest checksum mismatch")
    eligible = set(parent["train"])
    ranked = []
    seen = set()
    with args.factuality_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "train":
                continue
            doc_id = row["id"]
            score = float(row["prob_yes_factuality"])
            if not doc_id.isdigit() or doc_id in seen or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Invalid/duplicate factuality row: {doc_id}")
            seen.add(doc_id)
            if doc_id in eligible:
                ranked.append((doc_id, score))
    if eligible - seen:
        raise ValueError(f"Missing factuality scores for {len(eligible - seen)} full-cohort IDs")
    ranked.sort(key=lambda row: (-row[1], int(row[0])))
    if len(ranked) < args.documents:
        raise ValueError("Not enough ranked training documents")
    selected = ranked[:args.documents]
    ids = [doc for doc, _ in selected]
    if set(ids) & (set(parent["dev"]) | set(parent["test"])):
        raise ValueError("Experimental training IDs overlap held-out splits")
    records = []
    db = connect(args.database)
    try:
        for rank, (doc_id, score) in enumerate(selected, 1):
            graphs, record = document_inputs(db, args.source_root, doc_id)
            build_graph(graphs, doc_id)  # Preflight topology before publishing the lock.
            records.append(dict(record, rank=rank, factuality_score=score))
    finally:
        db.close()
    manifest = {"train": ids, "dev": parent["dev"], "test": parent["test"]}
    args.lock_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flag-lock-", dir=args.lock_dir.parent) as temp:
        stage = Path(temp) / "lock"
        stage.mkdir()
        write_json(stage / "split_manifest.json", manifest)
        write_json(stage / "lock.json", {
            "schema_version": SCHEMA, "name": args.lock_dir.name,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "selection": "Top factuality training rows within the verified 116,663-document cohort; no further availability filtering",
            "selection_pool": "datasets/locks/liputan6_train_116663/split_manifest.json:train",
            "score_column": "prob_yes_factuality", "sort": "score descending, numeric document ID ascending",
            "train_documents": len(ids), "dev_documents": len(parent["dev"]),
            "test_documents": len(parent["test"]), "build_splits": ["train"],
            "ordered_train_ids_sha256": json_hash(ids),
            "files_sha256": {"split_manifest.json": sha256(stage / "split_manifest.json")},
            "factuality_csv_sha256": sha256(args.factuality_csv),
            "parent_manifest_sha256": sha256(PARENT_LOCK / "split_manifest.json"),
            "graph_policy": GRAPH_POLICY, "documents": records,
            "scope": "Experimental cohort and canonical/AMR input fingerprints; held-out membership preserved, held-out adjacency not built.",
        })
        stage.rename(args.lock_dir)
    print(f"LOCKED {len(ids):,} training documents: {args.lock_dir}", flush=True)


def build(args):
    lock = read_json(args.lock_dir / "lock.json")
    manifest_path = args.lock_dir / "split_manifest.json"
    manifest = read_json(manifest_path)
    ids = manifest["train"]
    if (lock["schema_version"] != SCHEMA or lock["graph_policy"] != GRAPH_POLICY
            or sha256(manifest_path) != lock["files_sha256"]["split_manifest.json"]
            or json_hash(ids) != lock["ordered_train_ids_sha256"]
            or len(ids) != lock["train_documents"] or len(set(ids)) != len(ids)
            or [r["doc_id"] for r in lock["documents"]] != ids):
        raise ValueError("Experimental lock/manifest mismatch")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    with tempfile.TemporaryDirectory(prefix=".flag-build-", dir=args.output.parent) as temp:
        stage = Path(temp) / "graphs"
        (stage / "train").mkdir(parents=True)
        db = connect(args.database)
        try:
            for ordinal, expected in enumerate(lock["documents"], 1):
                doc_id = expected["doc_id"]
                graphs, actual = document_inputs(db, args.source_root, doc_id)
                if any(expected[k] != value for k, value in actual.items()):
                    raise ValueError(f"Input changed since lock creation: {doc_id}")
                adjacency, mapping = build_graph(graphs, doc_id)
                matrix_path = stage / "train" / f"{doc_id}.npz"
                map_path = stage / "train" / f"{doc_id}.nodes.json"
                sparse.save_npz(matrix_path, adjacency)
                write_json(map_path, mapping)
                loaded = sparse.load_npz(matrix_path)
                if (loaded != adjacency).nnz or loaded.shape != adjacency.shape:
                    raise ValueError(f"Matrix serialization mismatch: {doc_id}")
                summaries.append({"doc_id": doc_id, "sentences": len(graphs),
                                  "nodes": adjacency.shape[0], "directed_edges": adjacency.nnz,
                                  "source_self_loops": int(adjacency.diagonal().sum()),
                                  "matrix_sha256": sha256(matrix_path), "node_map_sha256": sha256(map_path)})
                if ordinal % 100 == 0:
                    print(f"Built and verified {ordinal:,}/{len(ids):,}", flush=True)
        finally:
            db.close()
        write_json(stage / "split_manifest.json", manifest)
        write_json(stage / "lock.json", lock)
        write_json(stage / "build_report.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "documents_built": len(summaries), "split": "train",
            "manifest_sha256": sha256(manifest_path), "lock_sha256": sha256(args.lock_dir / "lock.json"),
            "script_sha256": sha256(__file__), "graph_policy": GRAPH_POLICY,
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {p: version(p) for p in ("numpy", "scipy", "penman")},
            "input_database": str(args.database.resolve()), "source_root": str(args.source_root.resolve()),
            "documents": summaries,
        })
        stage.rename(args.output)
    print(f"BUILT {len(summaries):,} FLAG adjacency matrices: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create-lock", action="store_true", help="Freeze selection and preflight all inputs; do not build outputs")
    parser.add_argument("--documents", type=int, default=1000, help="Cohort size when creating a separate lock")
    parser.add_argument("--lock-dir", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--factuality-csv", type=Path, default=FACTUALITY)
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.documents < 1:
        parser.error("--documents must be positive")
    if args.create_lock:
        create_lock(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
