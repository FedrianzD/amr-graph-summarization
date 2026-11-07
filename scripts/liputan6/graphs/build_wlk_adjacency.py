"""Build locked-cohort sentence adjacency using a normalized WL subtree kernel."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import tempfile
import time
import zipfile

import numpy as np
import penman
from penman.models.amr import model as AMR_MODEL

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402
project_layout.add_script_dirs()

from lock_training_dataset import DEFAULT_LOCK, digest, load_locked_train_ids, ordered_hash

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/liputan6"
POLICY = {
    "kernel": "cosine-normalized WL subtree histogram, levels 0 through h inclusive",
    "refinement": "directed, role-labeled incoming and outgoing neighbor multisets",
    "nodes": "AMR concepts and one typed literal node per attribute occurrence",
    "roles": "PENMAN AMR-model inverse roles canonicalized",
    "literals": "all attributes retained, including wiki, polarity, names and numbers",
    "root": "not specially marked",
    "diagonal": "zero after normalization, for existing GCN adjacency convention",
    "storage": "split NPZ, numeric document-ID keys, dense float32 sentence matrices",
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def graph_parts(graph):
    """Variable names are identities only; never features. Keep edge multiplicity."""
    labels, variables = [], {}
    for variable, _, concept in graph.instances():
        if variable in variables:
            raise ValueError(f"Duplicate AMR variable: {variable}")
        variables[variable] = len(labels)
        labels.append(("concept", concept))
    if not labels or graph.top not in variables:
        raise ValueError("Expected a nonempty AMR with a valid root")
    edges = []
    for source, role, target in graph.triples:
        if role == ":instance":
            continue
        if source not in variables:
            raise ValueError(f"Unknown AMR source: {source}")
        u = variables[source]
        if target in variables:
            v = variables[target]
        else:
            v = len(labels)
            labels.append(("literal", target))
        edges.append((u, role, v))
    return labels, edges


def wl_features(graphs, iterations=2):
    """Exact shared label compression within a document; no hash collisions.

    A fresh common vocabulary at each depth is sufficient because comparisons
    are only between sentences of the same document. Depth is part of every
    histogram key. No fitting, corpus vocabulary, or held-out statistics needed.
    """
    if iterations < 0 or not graphs:
        raise ValueError("Need nonnegative iterations and at least one graph")
    parts = [graph_parts(g) for g in graphs]
    vocabulary = {}

    def intern(value):
        if value not in vocabulary:
            vocabulary[value] = len(vocabulary)
        return vocabulary[value]

    colors = [[intern(label) for label in labels] for labels, _ in parts]
    neighbors = []
    for labels, edges in parts:
        incident = [[] for _ in labels]
        for u, role, v in edges:
            incident[u].append(("out", role, v))
            incident[v].append(("in", role, u))
        neighbors.append(incident)
    features = [Counter((0, c) for c in row) for row in colors]
    for depth in range(1, iterations + 1):
        vocabulary = {}
        colors = [[intern((old[u], tuple(sorted((direction, role, old[v])
                    for direction, role, v in incident[u]))))
                   for u in range(len(old))]
                  for old, incident in zip(colors, neighbors)]
        for feature, row in zip(features, colors):
            feature.update((depth, c) for c in row)
    return features


def compute_wlk_adjacency(graphs, iterations=2):
    features = wl_features(graphs, iterations)
    # Inverted feature postings avoid a dense sentence-by-vocabulary array.
    postings = {}
    for sentence, feature in enumerate(features):
        for key, count in feature.items():
            postings.setdefault(key, []).append((sentence, count))
    kernel = np.zeros((len(graphs), len(graphs)), dtype=np.float64)
    for entries in postings.values():
        indices, counts = zip(*entries)
        kernel[np.ix_(indices, indices)] += np.outer(counts, counts)
    norms = np.sqrt(np.diag(kernel))
    if not np.all(norms > 0):
        raise ValueError("Empty WL feature vector")
    kernel /= np.outer(norms, norms)
    np.fill_diagonal(kernel, 0)
    adjacency = np.clip(kernel, 0, 1).astype(np.float32)
    validate_matrix(adjacency, len(graphs))
    return adjacency


def validate_matrix(matrix, sentences):
    if (matrix.shape != (sentences, sentences) or matrix.dtype != np.float32
            or not np.isfinite(matrix).all() or np.any(matrix < 0)
            or np.any(matrix > 1) or np.any(matrix.diagonal())
            or not np.array_equal(matrix, matrix.T)):
        raise ValueError("Invalid WLK adjacency")


def verify_archive(path, ids, records):
    """Read members directly, avoiding quadratic NpzFile key-list searches."""
    if [r["doc_id"] for r in records] != ids:
        raise ValueError("Input receipt IDs/order differ from manifest")
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != [f"{doc}.npy" for doc in ids]:
            raise ValueError("Serialized IDs/order differ from manifest")
        for record in records:
            with archive.open(f"{record['doc_id']}.npy") as member:
                matrix = np.lib.format.read_array(member, allow_pickle=False)
                if member.read(1):
                    raise ValueError("Trailing bytes after serialized matrix")
            validate_matrix(matrix, record["sentence_count"])
            if hashlib.sha256(matrix.tobytes()).hexdigest() != record["matrix_sha256"]:
                raise ValueError(f"Serialized matrix checksum mismatch: {record['doc_id']}")


def init_worker(database_root, source_root, iterations, metric='wlk', rematch_source=None):
    global DATABASE_ROOT, SOURCE_ROOT, ITERATIONS, CONNECTIONS, METRIC, REMATCH
    DATABASE_ROOT, SOURCE_ROOT, ITERATIONS = Path(database_root), Path(source_root), iterations
    CONNECTIONS = {}
    METRIC, REMATCH = metric, None
    if metric == 'rematch-no-verbatlas':
        from rematch_metric import Rematch
        REMATCH = Rematch(rematch_source)


def build_document(task):
    split, doc_id = task
    if split not in CONNECTIONS:
        db = sqlite3.connect((DATABASE_ROOT / f"{split}.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        if db.execute("SELECT value FROM storage_metadata WHERE key='schema_version'").fetchone() != ("amr-documents-v1",):
            raise ValueError("Unsupported AMR SQLite schema")
        CONNECTIONS[split] = db
    raw = (SOURCE_ROOT / split / f"{doc_id}.json").read_bytes()
    article = json.loads(raw.decode("utf-8-sig"))["clean_article"]
    if (not isinstance(article, list) or not article
            or any(not isinstance(s, list) or not s or any(not isinstance(t, str) for t in s)
                   for s in article)):
        raise ValueError(f"Invalid canonical article: {split}/{doc_id}")
    rows = CONNECTIONS[split].execute(
        "SELECT sent_idx,sentence_id,amr_penman FROM graphs WHERE split=? AND doc_id=? ORDER BY sent_idx",
        (split, doc_id)).fetchall()
    if [r[0] for r in rows] != list(range(len(article))):
        raise ValueError(f"Incomplete sentence coverage: {split}/{doc_id}")
    graphs, h = [], hashlib.sha256()
    for idx, sid, text in rows:
        if sid != f"{doc_id}_{idx}" or not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid AMR row: {split}/{doc_id}/{idx}")
        from penman.models.noop import NoOpModel
        parsed = penman.loads(text, model=NoOpModel() if REMATCH is not None else AMR_MODEL)
        if len(parsed) != 1 or parsed[0].metadata.get("id") != sid:
            raise ValueError(f"Expected one AMR with matching metadata ID: {sid}")
        if not parsed[0].instances() or parsed[0].top is None:
            raise ValueError(f'Empty/invalid AMR: {sid}')
        graphs.append(parsed[0])
        h.update(json.dumps([idx, sid, text], ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    matrix = REMATCH.adjacency(graphs) if REMATCH is not None else compute_wlk_adjacency(graphs, ITERATIONS)
    validate_matrix(matrix, len(graphs))
    return doc_id, matrix, {
        "doc_id": doc_id, "sentence_count": len(article),
        "source_json_sha256": hashlib.sha256(raw).hexdigest(), "amr_rows_sha256": h.hexdigest(),
    }


def build(args, metric='wlk'):
    if args.iterations < 0 or args.workers < 1:
        raise ValueError("iterations must be nonnegative; workers must be positive")
    load_locked_train_ids(args.lock_dir)
    manifest_path = args.lock_dir / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    lock = json.loads((args.lock_dir / "lock.json").read_text())
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    policy, reference = POLICY, 'https://www.jmlr.org/papers/v12/shervashidze11a.html'
    sources = [Path(__file__), ROOT / 'scripts/liputan6/data/lock_training_dataset.py']
    if metric == 'rematch-no-verbatlas':
        from rematch_metric import Rematch, POLICY as rematch_policy
        Rematch(args.rematch_source)  # Pin verification and dependency preflight.
        policy, reference = rematch_policy, 'https://aclanthology.org/2024.findings-naacl.64/'
        sources += [ROOT / 'scripts/liputan6/graphs/rematch_metric.py', ROOT / 'scripts/liputan6/graphs/build_rematch_adjacency.py']
    with tempfile.TemporaryDirectory(prefix=".wlk-", dir=args.output.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        shutil.copy2(manifest_path, stage / "split_manifest.json")
        shutil.copy2(args.lock_dir / "lock.json", stage / "lock.json")
        (stage / "source_snapshot").mkdir()
        for source in sources:
            shutil.copy2(source, stage / "source_snapshot" / source.name)
        report = {
            "created_utc": datetime.now(timezone.utc).isoformat(), "policy": policy, 'metric': metric,
            "iterations": args.iterations if metric == 'wlk' else None, "workers": args.workers,
            "manifest_sha256": digest(manifest_path), "lock_sha256": digest(args.lock_dir / "lock.json"),
            "database_root": str(args.database_root.resolve()), "source_root": str(args.source_root.resolve()),
            "code_sha256": {p.name: digest(p) for p in sources},
            "versions": {p: version(p) for p in ("numpy", "penman")},
            "python": platform.python_version(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "randomness": "none; exact deterministic label compression",
            "reference": reference,
            "splits": {},
        }
        if metric == 'rematch-no-verbatlas':
            from rematch_metric import EXPECTED, REVISION
            upstream = stage / 'source_snapshot/upstream'
            upstream.mkdir()
            for name in EXPECTED:
                shutil.copy2(args.rematch_source / name, upstream / name)
            report['upstream'] = {'repository': 'https://github.com/Zoher15/Rematch-RARE',
                                  'revision': REVISION, 'files': EXPECTED, 'verbatlas': False,
                                  'mapping_file_loaded': False}
            report['versions'].update({p: version(p) for p in ('pandas', 'networkx')})
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                initargs=(args.database_root, args.source_root, args.iterations, metric, getattr(args, 'rematch_source', None))) as pool:
            for split in args.splits:
                records = []
                path = stage / f"{split}.npz"
                with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive, \
                        (stage / f"{split}_inputs.jsonl").open("w", encoding="utf-8") as receipt:
                    tasks = ((split, doc) for doc in manifest[split])
                    for doc_id, matrix, record in pool.map(build_document, tasks, chunksize=32):
                        with archive.open(f"{doc_id}.npy", "w", force_zip64=True) as member:
                            np.lib.format.write_array(member, matrix, allow_pickle=False)
                        record["matrix_sha256"] = hashlib.sha256(matrix.tobytes()).hexdigest()
                        receipt.write(json.dumps(record, separators=(",", ":")) + "\n")
                        records.append(record)
                        if len(records) % 1000 == 0 or len(records) == len(manifest[split]):
                            print(f"{split}: {len(records):,}/{len(manifest[split]):,}; elapsed {time.monotonic()-started:.1f}s", flush=True)
                if split == "train":
                    for field in ("source_json", "amr_rows"):
                        if ordered_hash([r[f"{field}_sha256"] for r in records]) != lock[f"{field}_ordered_sha256"]:
                            raise ValueError(f"Training {field} content differs from authoritative lock")
                # Read every serialized member; check order, content checksum, and contract.
                verify_archive(path, manifest[split], records)
                report["splits"][split] = {
                    "documents": len(records), "sentences": sum(r["sentence_count"] for r in records),
                    "npz_sha256": digest(path), "inputs_sha256": digest(stage / f"{split}_inputs.jsonl"),
                    "source_json_ordered_sha256": ordered_hash([r["source_json_sha256"] for r in records]),
                    "amr_rows_ordered_sha256": ordered_hash([r["amr_rows_sha256"] for r in records]),
                }
        # Detect any lock/manifest changes during a long build before publication.
        load_locked_train_ids(args.lock_dir, stage / "split_manifest.json")
        if digest(args.lock_dir / "lock.json") != report["lock_sha256"]:
            raise ValueError("Lock receipt changed during build")
        report["elapsed_seconds"] = time.monotonic() - started
        write_json(stage / "build_report.json", report)
        stage.rename(args.output)
    print(f"Published verified {metric} adjacency: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-dir", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--database-root", type=Path, default=DATA / "amr_graphs/sqlite")
    parser.add_argument("--source-root", type=Path, default=DATA / "source/Liputan6/liputan6/liputan6_data/canonical")
    parser.add_argument("--output", type=Path, default=DATA / "adjacency_matrices_wlk_h2")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"), default=["train", "dev", "test"])
    args = parser.parse_args()
    if len(args.splits) != len(set(args.splits)):
        parser.error("Duplicate splits")
    build(args)


if __name__ == "__main__":
    main()
